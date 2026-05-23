from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.run_service as chat_run_service_module
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.run_service import ChatRunService
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.documents.alignment import AlignmentIndexService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.repository import set_artifact_source_hashes
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
    _build_source_hashes,
)


class _FakeCheckpointHistory:
    def __init__(
        self,
        *,
        after_human_checkpoint_id: str | None = "cp-after-human",
        before_human_checkpoint_id: str | None = "cp-before-human",
    ) -> None:
        self.after_human_checkpoint_id = after_human_checkpoint_id
        self.before_human_checkpoint_id = before_human_checkpoint_id
        self.after_turn_calls: list[tuple[UUID, UUID]] = []
        self.before_turn_calls: list[tuple[UUID, UUID]] = []

    async def checkpoint_after_human_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
    ) -> str | None:
        self.after_turn_calls.append((thread_id, turn_id))
        return self.after_human_checkpoint_id

    async def checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
    ) -> str | None:
        self.before_turn_calls.append((thread_id, turn_id))
        return self.before_human_checkpoint_id


async def _seed_thread(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    project_id: UUID | None = None,
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        if project_id is None:
            project = Project(name=f"Project {uuid4()}")
            session.add(project)
            await session.flush()
            project_id = UUID(str(project.id))
        thread = await ChatRepository(session).create_thread(
            project_id=project_id,
            title=None,
        )
        await session.commit()
        return project_id, UUID(str(thread.id))


async def _seed_project_with_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Scoped document",
            original_filename="scoped.pdf",
            content_type="application/pdf",
            file_size=1,
            checksum_sha256=uuid4().hex,
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, document])
        await session.flush()
        session.add(
            ProjectDocument(
                project_id=project.id,
                document_id=document.id,
            )
        )
        await session.commit()
        return UUID(str(project.id)), UUID(str(document.id))


async def _seed_project_with_ocr_document(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    selection_alignment_json: dict[str, Any] | None = None,
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="OCR document",
            original_filename="ocr.pdf",
            content_type="application/pdf",
            file_size=1,
            checksum_sha256=uuid4().hex,
            status=DocumentStatus.ocr_ready,
        )
        session.add_all([project, document])
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            ocr_markdown="line 1\nline 2\nline 3\nline 4\n",
            ocr_blocks_json={"pages": []},
            selection_alignment_json=selection_alignment_json,
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        session.add(
            ProjectDocument(
                project_id=project.id,
                document_id=document.id,
            )
        )
        await session.commit()
        return UUID(str(project.id)), UUID(str(document.id))


async def _seed_project_document(
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    *,
    title: str = "Added document",
) -> UUID:
    async with session_factory() as session:
        document = Document(
            title=title,
            original_filename=f"{title}.pdf",
            content_type="application/pdf",
            file_size=1,
            checksum_sha256=uuid4().hex,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                ocr_markdown="OCR text",
            )
        )
        session.add(ProjectDocument(project_id=project_id, document_id=document.id))
        await session.commit()
        return UUID(str(document.id))


async def _seed_messages(
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
    messages: list[tuple[ChatMessageRole, str]],
    *,
    metadata_by_index: dict[int, dict[str, Any] | None] | None = None,
    with_turn_ids: bool = True,
) -> list[UUID]:
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    message_ids: list[UUID] = []
    current_turn_id: UUID | None = None
    async with session_factory() as session:
        for index, (role, content) in enumerate(messages):
            message_id = uuid4()
            message_ids.append(message_id)
            if with_turn_ids:
                if role == ChatMessageRole.human or current_turn_id is None:
                    current_turn_id = uuid4()
                turn_id = current_turn_id
            else:
                turn_id = None
            session.add(
                ChatMessage(
                    id=message_id,
                    thread_id=thread_id,
                    role=role,
                    content=content,
                    metadata_json=(metadata_by_index or {}).get(index),
                    turn_id=turn_id,
                    created_at=base_time + timedelta(seconds=index),
                    updated_at=base_time + timedelta(seconds=index),
                )
            )
        await session.commit()
    return message_ids


def _service_request(
    checkpoint_history: _FakeCheckpointHistory | None = None,
) -> Any:
    app = FastAPI()
    if checkpoint_history is not None:
        app.state.pdf_chat_checkpoint_history = checkpoint_history
    return type("Request", (), {"app": app})()


def _rebuilt_page_alignment() -> dict[str, Any]:
    return {
        "version": 999,
        "lines": [
            {
                "page_index": 2,
                "markdown_fragments": [
                    {"markdown_offsets": {"start": 7, "end": 13}},
                    {"markdown_offsets": {"start": 14, "end": 20}},
                ],
            }
        ],
    }


async def _fake_rebuild_alignment_pages(
    self: AlignmentIndexService,
    *,
    document: Document,
    session: AsyncSession,
    commit_on_rebuild: bool = True,
) -> bool:
    del self, commit_on_rebuild
    source_hashes = _build_source_hashes(
        "line 1\nline 2\nline 3\nline 4\n",
        {"pages": []},
        None,
    )
    await session.execute(
        DocumentAlignmentPage.__table__.delete().where(
            DocumentAlignmentPage.document_id == document.id
        )
    )
    session.add(
        DocumentAlignmentPage(
            document_id=document.id,
            page_index=2,
            alignment_version=SELECTION_ALIGNMENT_VERSION,
            source_ocr_markdown_sha256=source_hashes["ocr_markdown_sha256"],
            source_ocr_blocks_sha256=source_hashes["ocr_blocks_sha256"],
            source_pdf_sha256=source_hashes["source_pdf_sha256"],
            pdf_line_count=1,
            mapped_line_count=1,
            markdown_start_offset=7,
            markdown_end_offset=20,
            markdown_start_line=2,
            markdown_end_line=3,
            confidence="high",
            alignment_json=_rebuilt_page_alignment(),
        )
    )
    await session.flush()
    return True


async def test_prepare_new_run_creates_human_message_and_prepared_run(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(
        session_factory,
        project_id=project_id,
    )
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain the proof",
                message_id=message_id,
                selection=selection,
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    assert prepared.thread_id == thread_id
    assert prepared.human_message_id == message_id
    assert prepared.turn_id is not None
    assert prepared.title_text == "Explain the proof"
    assert prepared.context["project_id"] == str(project_id)
    assert prepared.context["selection"] == selection
    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(document_id)
    assert prepared.replacement_plan is None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" in prepared.agent_input["messages"][0].content
    agent_message = prepared.agent_input["messages"][1]
    assert isinstance(agent_message, HumanMessage)
    assert agent_message.id == str(message_id)
    assert agent_message.content == "Explain the proof"

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)

    assert thread is not None
    assert thread.title == "Explain the proof"
    assert thread.metadata_json is not None
    baseline = thread.metadata_json["context_baseline"]
    assert baseline["initialCurrentPdfName"] == "paper.pdf"
    assert baseline["projectDocuments"]["items"][0]["is_current"] is True
    assert [(message.role, message.content) for message in messages] == [
        (
            ChatMessageRole.context,
            f"<active_selection>\nDocument id: {document_id}\nPages: 1\nText:\n  selected text\n</active_selection>",
        ),
        (ChatMessageRole.human, "Explain the proof"),
    ]
    assert [(message.id, message.role) for message in messages] == [
        (messages[0].id, ChatMessageRole.context),
        (message_id, ChatMessageRole.human),
    ]
    assert messages[0].metadata_json == {
        "generated_context": True,
        "context_event": "active_selection",
        "human_message_id": str(message_id),
        "selection": selection,
    }
    assert messages[1].metadata_json == {"selection": selection}
    assert messages[1].turn_id == prepared.turn_id


async def test_prepare_new_run_uses_initial_page_as_baseline_not_context_event(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain this page",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 6,
                    "page_number": 7,
                },
            ),
        )

    assert len(prepared.agent_input["messages"]) == 1
    baseline_page = prepared.context["contextBaseline"]["initialCurrentPdfPage"]
    assert baseline_page == {
        "document_id": str(document_id),
        "page_index": 6,
        "page_number": 7,
        "markdown_start_line": None,
        "markdown_end_line": None,
        "mapping_method": None,
        "confidence": "unavailable",
    }

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [message.role for message in messages] == [ChatMessageRole.human]


async def test_prepare_new_run_reuses_project_documents_for_page_and_baseline(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    list_document_calls = 0
    original_list_documents = ProjectsRepository.list_documents

    async def counted_list_documents(
        self: ProjectsRepository,
        project_id: UUID,
    ) -> list[Document]:
        nonlocal list_document_calls
        list_document_calls += 1
        return await original_list_documents(self, project_id)

    monkeypatch.setattr(
        ProjectsRepository,
        "list_documents",
        counted_list_documents,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain this page",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 6,
                    "page_number": 7,
                },
            ),
        )

    assert list_document_calls == 1
    assert prepared.context["contextBaseline"]["projectDocumentIds"] == [
        str(document_id)
    ]
    assert prepared.context["contextBaseline"]["initialCurrentPdfPage"] == {
        "document_id": str(document_id),
        "page_index": 6,
        "page_number": 7,
        "markdown_start_line": None,
        "markdown_end_line": None,
        "mapping_method": None,
        "confidence": "unavailable",
    }


async def test_prepare_new_run_uses_rebuilt_alignment_for_initial_page(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_alignment_pages",
        _fake_rebuild_alignment_pages,
    )
    stale_alignment = {"version": -1}
    project_id, document_id = await _seed_project_with_ocr_document(
        session_factory,
        selection_alignment_json=stale_alignment,
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain this page",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 2,
                    "page_number": 3,
                },
            ),
        )

    baseline_page = prepared.context["contextBaseline"]["initialCurrentPdfPage"]
    assert baseline_page == {
        "document_id": str(document_id),
        "page_index": 2,
        "page_number": 3,
        "markdown_start_line": 2,
        "markdown_end_line": 3,
        "mapping_method": "selection_alignment",
        "confidence": "high",
    }
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 2},
        )
    assert artifact is not None
    assert artifact.selection_alignment_json == stale_alignment
    assert alignment_page is not None
    assert alignment_page.markdown_start_line == 2
    assert alignment_page.markdown_end_line == 3


async def test_prepare_new_run_uses_alignment_page_summary_without_rebuild(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_rebuild(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        raise AssertionError("page summary should avoid alignment rebuild")

    monkeypatch.setattr(AlignmentIndexService, "rebuild_alignment_pages", fail_rebuild)
    project_id, document_id = await _seed_project_with_ocr_document(
        session_factory,
        selection_alignment_json={"version": -1},
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    source_hashes = _build_source_hashes(
        "line 1\nline 2\nline 3\nline 4\n",
        {"pages": []},
        None,
    )
    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=2,
                alignment_version=SELECTION_ALIGNMENT_VERSION,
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
                alignment_json={"lines": []},
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain this page",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 2,
                    "page_number": 3,
                },
            ),
        )

    assert prepared.context["contextBaseline"]["initialCurrentPdfPage"] == {
        "document_id": str(document_id),
        "page_index": 2,
        "page_number": 3,
        "markdown_start_line": 2,
        "markdown_end_line": 3,
        "mapping_method": "selection_alignment",
        "confidence": "high",
    }


async def test_prepare_new_run_ignores_stale_alignment_page_summary(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_alignment_pages",
        _fake_rebuild_alignment_pages,
    )
    project_id, document_id = await _seed_project_with_ocr_document(
        session_factory,
        selection_alignment_json={"version": -1},
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=2,
                alignment_version=SELECTION_ALIGNMENT_VERSION,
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
                alignment_json={"lines": []},
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain this page",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 2,
                    "page_number": 3,
                },
            ),
        )

    assert prepared.context["contextBaseline"]["initialCurrentPdfPage"] == {
        "document_id": str(document_id),
        "page_index": 2,
        "page_number": 3,
        "markdown_start_line": 2,
        "markdown_end_line": 3,
        "mapping_method": "selection_alignment",
        "confidence": "high",
    }


async def test_prepare_new_run_rolls_back_page_alignment_rebuild_with_chat_run(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_project_documents_added(**kwargs: Any) -> None:
        del kwargs
        raise RuntimeError("forced failure after page context")

    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_alignment_pages",
        _fake_rebuild_alignment_pages,
    )
    monkeypatch.setattr(
        chat_run_service_module,
        "_project_documents_added",
        fail_project_documents_added,
    )
    stale_alignment = {"version": -1}
    project_id, document_id = await _seed_project_with_ocr_document(
        session_factory,
        selection_alignment_json=stale_alignment,
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="forced failure"):
            await ChatRunService(session, _service_request()).prepare_new_run(
                thread_id=thread_id,
                payload=ChatRunRequest(
                    message="This title must roll back",
                    currentPdfName="paper.pdf",
                    currentPdfDocumentId=str(document_id),
                    currentPdfPage={
                        "document_id": document_id,
                        "page_index": 2,
                        "page_number": 3,
                    },
                ),
            )
        await session.rollback()

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        artifact = await session.get(DocumentArtifact, document_id)

    assert thread is not None
    assert thread.title is None
    assert thread.metadata_json is None
    assert artifact is not None
    assert artifact.selection_alignment_json == stale_alignment


async def test_prepare_new_run_adds_sparse_reading_position_on_page_change(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
        )
    async with session_factory() as session:
        same_page = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Still here",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
        )
    async with session_factory() as session:
        next_page = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Now explain this",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 1,
                    "page_number": 2,
                },
            ),
        )

    assert len(same_page.agent_input["messages"]) == 1
    assert len(next_page.agent_input["messages"]) == 2
    assert isinstance(next_page.agent_input["messages"][0], SystemMessage)
    assert "<reading_position>" in next_page.agent_input["messages"][0].content
    assert "Current visible page: 2" in next_page.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    reading_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.metadata_json
        and message.metadata_json.get("context_event") == "reading_position"
    ]
    assert len(reading_events) == 1
    assert reading_events[0].metadata_json["current_pdf_page"]["page_number"] == 2


async def test_prepare_new_run_adds_sparse_project_document_added_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )
    added_id = await _seed_project_document(
        session_factory,
        project_id,
        title="New Paper",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_added>" in context_message.content
    assert str(added_id) in context_message.content


async def test_prepare_rerun_rejects_non_latest_assistant_response(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    message_ids = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "second question"),
            (ChatMessageRole.ai, "second answer"),
        ],
    )

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(session, _service_request()).prepare_rerun(
                thread_id=thread_id,
                assistant_message_id=message_ids[1],
                payload=ChatRerunRequest(),
            )

    assert exc_info.value.status_code == 409
    assert "latest assistant" in exc_info.value.detail


async def test_prepare_edit_rejects_wrong_role_or_non_latest_human_message(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    message_ids = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "second question"),
            (ChatMessageRole.ai, "second answer"),
        ],
    )

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(session, _service_request()).prepare_edit(
                thread_id=thread_id,
                human_message_id=message_ids[1],
                payload=ChatEditRequest(message="wrong role"),
            )
    assert exc_info.value.status_code == 409
    assert "not a user message" in exc_info.value.detail

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(session, _service_request()).prepare_edit(
                thread_id=thread_id,
                human_message_id=message_ids[0],
                payload=ChatEditRequest(message="old human"),
            )
    assert exc_info.value.status_code == 409
    assert "latest user message" in exc_info.value.detail


async def test_prepare_rerun_plans_assistant_replacement_and_uses_checkpoint_replay(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="cp-rerun-before-human"
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(checkpoint_history),
        ).prepare_rerun(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.human_message_id == human_id
    assert prepared.turn_id is not None
    assert len(prepared.agent_input["messages"]) == 1
    assert isinstance(prepared.agent_input["messages"][0], HumanMessage)
    assert prepared.agent_input["messages"][0].content == "question"
    assert prepared.checkpoint_id == "cp-rerun-before-human"
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.expected_tail_message_ids == (assistant_id,)
    assert prepared.replacement_plan.human_message_id == human_id
    assert prepared.replacement_plan.turn_id == prepared.turn_id
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.update_human_message is None
    assert prepared.replacement_plan.context_messages == ()
    assert checkpoint_history.before_turn_calls == [(thread_id, prepared.turn_id)]

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "question"),
        (assistant_id, ChatMessageRole.ai, "answer"),
    ]


async def test_prepare_rerun_rejects_missing_checkpoint_history(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_rerun(
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(),
            )

    assert exc_info.value.status_code == 409
    assert "checkpoint history" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "question"),
        (assistant_id, ChatMessageRole.ai, "answer"),
    ]


async def test_prepare_rerun_rejects_legacy_message_without_turn_id(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    _, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "legacy question"),
            (ChatMessageRole.ai, "legacy answer"),
        ],
        with_turn_ids=False,
    )
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_rerun(
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(),
            )

    assert exc_info.value.status_code == 409
    assert "before turn tracking" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls == []


async def test_prepare_rerun_selection_context_preserves_omitted_and_clears_explicit_none(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    selection = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    _, preserved_thread_id = await _seed_thread(session_factory)
    preserved_human_id, preserved_assistant_id = await _seed_messages(
        session_factory,
        preserved_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    preserved_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        preserved = await ChatRunService(
            session,
            _service_request(preserved_history),
        ).prepare_rerun(
            thread_id=preserved_thread_id,
            assistant_message_id=preserved_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert preserved.context["selection"] == selection
    assert preserved.replacement_plan is not None
    assert len(preserved.replacement_plan.context_messages) == 1
    assert preserved.replacement_plan.context_messages[0].event == "active_selection"
    assert len(preserved.agent_input["messages"]) == 2
    assert isinstance(preserved.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" in preserved.agent_input["messages"][0].content

    _, cleared_thread_id = await _seed_thread(session_factory)
    cleared_human_id, cleared_assistant_id = await _seed_messages(
        session_factory,
        cleared_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    cleared_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        cleared = await ChatRunService(
            session,
            _service_request(cleared_history),
        ).prepare_rerun(
            thread_id=cleared_thread_id,
            assistant_message_id=cleared_assistant_id,
            payload=ChatRerunRequest(selection=None),
        )

    assert cleared.context["selection"] is None
    assert cleared.replacement_plan is not None
    assert cleared.replacement_plan.context_messages == ()
    assert len(cleared.agent_input["messages"]) == 1
    assert isinstance(cleared.agent_input["messages"][0], HumanMessage)


async def test_prepare_edit_plans_turn_replacement_and_uses_checkpoint_replay(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="cp-before-edit"
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(checkpoint_history),
        ).prepare_edit(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert prepared.human_message_id == human_id
    assert prepared.turn_id is not None
    assert prepared.title_text == "new question"
    assert prepared.checkpoint_id == "cp-before-edit"
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.expected_tail_message_ids == (
        human_id,
        assistant_id,
    )
    assert prepared.replacement_plan.human_message_id == human_id
    assert prepared.replacement_plan.turn_id == prepared.turn_id
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.update_human_message is not None
    assert prepared.replacement_plan.update_human_message.message_id == human_id
    assert prepared.replacement_plan.update_human_message.content == "new question"
    assert prepared.replacement_plan.update_human_message.metadata_json is None
    assert prepared.replacement_plan.update_human_message.turn_id == prepared.turn_id
    assert checkpoint_history.before_turn_calls == [(thread_id, prepared.turn_id)]
    assert len(prepared.agent_input["messages"]) == 1
    replacement = prepared.agent_input["messages"][0]
    assert isinstance(replacement, HumanMessage)
    assert replacement.id == str(human_id)
    assert replacement.content == "new question"

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]


async def test_prepare_edit_rejects_missing_checkpoint_history(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_edit(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=ChatEditRequest(message="new question"),
            )

    assert exc_info.value.status_code == 409
    assert "checkpoint history" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]


async def test_prepare_edit_rejects_legacy_message_without_turn_id(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, _ = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "legacy question"),
            (ChatMessageRole.ai, "legacy answer"),
        ],
        with_turn_ids=False,
    )
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_edit(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=ChatEditRequest(message="updated legacy question"),
            )

    assert exc_info.value.status_code == 409
    assert "before turn tracking" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls == []


async def test_prepare_edit_selection_metadata_preserves_omitted_and_clears_explicit_none(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    selection = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    _, preserved_thread_id = await _seed_thread(session_factory)
    preserved_human_id, preserved_assistant_id = await _seed_messages(
        session_factory,
        preserved_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    preserved_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        preserved = await ChatRunService(
            session,
            _service_request(preserved_history),
        ).prepare_edit(
            thread_id=preserved_thread_id,
            human_message_id=preserved_human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert preserved.context["selection"] == selection
    assert preserved.replacement_plan is not None
    assert preserved.replacement_plan.update_human_message is not None
    assert preserved.replacement_plan.update_human_message.metadata_json == {
        "selection": selection
    }
    assert len(preserved.replacement_plan.context_messages) == 1
    assert preserved.replacement_plan.context_messages[0].event == "active_selection"
    assert isinstance(preserved.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" in preserved.agent_input["messages"][0].content
    async with session_factory() as session:
        preserved_messages = await ChatRepository(session).list_messages(
            preserved_thread_id
        )
    assert preserved_messages[0].metadata_json == {"selection": selection}
    assert preserved_messages[0].content == "old question"
    assert preserved_messages[1].content == "old answer"

    _, cleared_thread_id = await _seed_thread(session_factory)
    cleared_human_id, cleared_assistant_id = await _seed_messages(
        session_factory,
        cleared_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    cleared_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        cleared = await ChatRunService(
            session,
            _service_request(cleared_history),
        ).prepare_edit(
            thread_id=cleared_thread_id,
            human_message_id=cleared_human_id,
            payload=ChatEditRequest(message="new question", selection=None),
        )

    assert cleared.context["selection"] is None
    assert cleared.replacement_plan is not None
    assert cleared.replacement_plan.update_human_message is not None
    assert cleared.replacement_plan.update_human_message.metadata_json is None
    assert cleared.replacement_plan.context_messages == ()
    assert len(cleared.agent_input["messages"]) == 1
    assert isinstance(cleared.agent_input["messages"][0], HumanMessage)
    async with session_factory() as session:
        cleared_messages = await ChatRepository(session).list_messages(
            cleared_thread_id
        )
    assert cleared_messages[0].metadata_json == {"selection": selection}
    assert cleared_messages[0].content == "old question"
    assert cleared_messages[1].content == "old answer"
