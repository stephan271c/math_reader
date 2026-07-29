from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.context.page_context import resolve_current_page_context
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.service import ChatRunService
from app.documents.alignment.service import AlignmentIndexService
from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.enums import DocumentStatus
from app.documents.models import DocumentAlignmentPage
from app.documents.repositories.documents import DocumentsRepository
from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot
from doc_processing.selection.alignment import (
    ALIGNMENT_VERSION,
)
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_submit_command,
    checkpoint_history_dependency,
    workspace_command_fields,
)
from tests.app.chat_run_service_helpers import (
    _page_alignment_json,
)


async def test_prepare_new_run_uses_initial_page_as_baseline_not_context_event(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain this page",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 7},
                ),
            ),
        )
        await session.commit()

    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<reading_position>" not in prepared.agent_input["messages"][0].content
    baseline_page = prepared.context.baseline.to_metadata()["initialCurrentPdf"]["page"]
    assert baseline_page == {
        "page_index": 6,
        "markdown_window": None,
    }

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
    assert [message.role for message in messages] == [ChatMessageRole.human]


async def test_prepare_new_run_reuses_project_documents_for_page_and_baseline(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    list_document_calls = 0
    membership_calls = 0
    initial_thread_loads: list[UUID] = []
    thread_reloads: list[UUID] = []
    original_list_document_snapshots = ProjectsRepository.list_document_snapshots
    original_list_project_document_ids = ProjectsRepository.list_project_document_ids
    original_get_thread_basic = ChatRepository.get_thread_basic
    original_reload_thread = ChatRepository.reload_thread_for_metadata_mutation

    async def counted_list_document_snapshots(
        self: ProjectsRepository,
        project_id: UUID,
    ) -> list[ProjectDocumentSnapshot]:
        nonlocal list_document_calls
        list_document_calls += 1
        return await original_list_document_snapshots(self, project_id)

    async def counted_list_project_document_ids(
        self: ProjectsRepository,
        project_id: UUID,
    ) -> list[UUID]:
        nonlocal membership_calls
        membership_calls += 1
        return await original_list_project_document_ids(self, project_id)

    async def counted_get_thread_basic(
        self: ChatRepository,
        loaded_thread_id: UUID,
    ) -> ChatThread | None:
        initial_thread_loads.append(loaded_thread_id)
        return await original_get_thread_basic(self, loaded_thread_id)

    async def counted_reload_thread(
        self: ChatRepository,
        loaded_thread_id: UUID,
        *,
        project_id: UUID | None = None,
    ) -> ChatThread:
        thread_reloads.append(loaded_thread_id)
        return await original_reload_thread(
            self,
            loaded_thread_id,
            project_id=project_id,
        )

    monkeypatch.setattr(
        ProjectsRepository,
        "list_document_snapshots",
        counted_list_document_snapshots,
    )
    monkeypatch.setattr(
        ProjectsRepository,
        "list_project_document_ids",
        counted_list_project_document_ids,
    )
    monkeypatch.setattr(
        ChatRepository,
        "get_thread_basic",
        counted_get_thread_basic,
    )
    monkeypatch.setattr(
        ChatRepository,
        "reload_thread_for_metadata_mutation",
        counted_reload_thread,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain this page",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 7},
                ),
            ),
        )

    assert list_document_calls == 1
    assert membership_calls == 0
    assert initial_thread_loads == [thread_id]
    assert thread_reloads == []
    baseline_metadata = prepared.context.baseline.to_metadata()
    assert "projectDocumentIds" not in baseline_metadata
    snapshots = baseline_metadata["projectDocumentSnapshots"]
    assert len(snapshots) == 1
    assert snapshots[0]["id"] == str(document_id)
    assert snapshots[0]["title"] == "Scoped document"
    assert snapshots[0]["status"] == "uploaded"
    assert "has_ocr" not in snapshots[0]
    assert isinstance(snapshots[0]["checksum_sha256"], str)
    assert snapshots[0]["source_pdf_sha256"] is None
    assert snapshots[0]["ocr_markdown_sha256"] is None
    assert snapshots[0]["ocr_blocks_sha256"] is None
    assert prepared.context.baseline.to_metadata()["initialCurrentPdf"]["page"] == {
        "page_index": 6,
        "markdown_window": None,
    }


async def test_current_page_context_skips_alignment_source_loading_without_ocr(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()

    async def fail_load(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("page read sources should not load without OCR")

    monkeypatch.setattr(
        DocumentsRepository,
        "get_page_alignment_summary_read_source",
        fail_load,
    )

    async with session_factory() as session:
        document = (
            await ProjectsRepository(session).list_document_snapshots(project_id)
        )[0]
        context = await resolve_current_page_context(
            session=session,
            document=document,
            page_index=2,
        )

    assert context.page_index == 2
    assert context.markdown_window is None


async def test_current_page_context_fails_fast_when_ocr_snapshot_has_no_artifact(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        status=DocumentStatus.ocr_ready
    )

    async with session_factory() as session:
        document = (
            await ProjectsRepository(session).list_document_snapshots(project_id)
        )[0]
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await resolve_current_page_context(
                session=session,
                document=document,
                page_index=2,
            )


async def test_prepare_new_run_returns_unavailable_when_alignment_summary_missing(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_alignment_build_or_replace(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        raise AssertionError("page summary reads should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain this page",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 3},
                ),
            ),
        )

    baseline_page = prepared.context.baseline.to_metadata()["initialCurrentPdf"]["page"]
    assert baseline_page == {
        "page_index": 2,
        "markdown_window": None,
    }
    async with session_factory() as session:
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 2},
        )
    assert alignment_page is None


async def test_prepare_new_run_uses_alignment_page_summary_without_alignment_build_or_replace(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_alignment_build_or_replace(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        raise AssertionError("page summary should avoid alignment build-or-replace")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )
    markdown_text = "line 1\nline 2\nline 3\nline 4\n"
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document(
        markdown_text=markdown_text
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        source = await DocumentsRepository(
            session
        ).get_page_alignment_summary_read_source(document_id)
        assert source is not None
        source_hashes = source.source_hashes.as_alignment_json()
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=2,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256=source_hashes["ocr_markdown_sha256"],
                source_ocr_blocks_sha256=source_hashes["ocr_blocks_sha256"],
                source_pdf_sha256=source_hashes["source_pdf_sha256"],
                pdf_line_count=2,
                mapped_line_count=2,
                markdown_start_offset=7,
                markdown_end_offset=20,
                markdown_start_line=2,
                markdown_end_line=3,
                confidence="high",
                alignment_json=_page_alignment_json(
                    document_id=document_id,
                    page_index=2,
                    source_hashes=source_hashes,
                    lines=[
                        {
                            "page_index": 2,
                            "global_line_index": 20,
                            "block_index": 0,
                            "line_index": 0,
                            "bbox_2d": [0, 0, 100, 20],
                            "text": "line 2",
                            "markdown_fragments": [
                                {"markdown_offsets": {"start": 7, "end": 13}}
                            ],
                        },
                        {
                            "page_index": 2,
                            "global_line_index": 21,
                            "block_index": 0,
                            "line_index": 1,
                            "bbox_2d": [0, 20, 100, 40],
                            "text": "line 3",
                            "markdown_fragments": [
                                {"markdown_offsets": {"start": 14, "end": 20}}
                            ],
                        },
                    ],
                ),
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain this page",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 3},
                ),
            ),
        )

    assert prepared.context.baseline.to_metadata()["initialCurrentPdf"]["page"] == {
        "page_index": 2,
        "markdown_window": {
            "start_line": 2,
            "end_line": 3,
            "confidence": "high",
        },
    }


async def test_prepare_new_run_ignores_stale_alignment_page_summary(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_alignment_build_or_replace(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        raise AssertionError("page summary reads should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=2,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256="stale",
                source_ocr_blocks_sha256="stale",
                source_pdf_sha256="stale",
                pdf_line_count=2,
                mapped_line_count=2,
                markdown_start_offset=0,
                markdown_end_offset=6,
                markdown_start_line=99,
                markdown_end_line=100,
                confidence="high",
                alignment_json=_page_alignment_json(
                    document_id=document_id,
                    page_index=2,
                    source_hashes={
                        "ocr_markdown_sha256": "stale",
                        "ocr_blocks_sha256": "stale",
                        "source_pdf_sha256": "stale",
                    },
                    lines=[],
                ),
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain this page",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 3},
                ),
            ),
        )

    assert prepared.context.baseline.to_metadata()["initialCurrentPdf"]["page"] == {
        "page_index": 2,
        "markdown_window": None,
    }
