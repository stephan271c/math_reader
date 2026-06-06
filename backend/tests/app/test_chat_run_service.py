from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
import app.chat.runs.turn_context as chat_turn_context_module
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated import (
    GeneratedContextMessageDraft,
    build_turn_generated_context,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatEditError,
    InvalidChatRerunError,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.baseline import (
    ensure_context_baseline,
    pdf_chat_context_baseline_from_metadata,
    selection_with_trusted_document_title,
)
from app.chat.runs.current_pdf import current_pdf_state_from_thread
from app.chat.runs.service import ChatRunService
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.documents.alignment import AlignmentIndexService
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_SHARD_VERSION,
    SELECTION_ALIGNMENT_VERSION,
    _build_source_hashes,
)
from tests.app.factories import AppTestFactory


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


class _FakeBaselineSession:
    def __init__(self) -> None:
        self.flush_calls = 0

    async def flush(self) -> None:
        self.flush_calls += 1


class _FakeBaselineDocumentLoader:
    def __init__(self, documents: list[ProjectDocumentSnapshot]) -> None:
        self.session = _FakeBaselineSession()
        self._documents = documents
        self.list_calls = 0

    async def list(self) -> list[ProjectDocumentSnapshot]:
        self.list_calls += 1
        return list(self._documents)


def _baseline_snapshot(
    document_id: str = "doc-1",
    *,
    title: str = "Paper.pdf",
    status: str = "uploaded",
) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=document_id,
        title=title,
        status=status,
        checksum_sha256="checksum",
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )


def _valid_context_baseline_metadata() -> dict[str, object]:
    snapshot = _baseline_snapshot()
    snapshot_metadata = {
        **snapshot.to_metadata(),
        "legacy_snapshot_key": "ignored",
    }
    return {
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        "projectDocumentSnapshots": [snapshot_metadata],
        "projectDocumentIds": ["doc-1"],
        "initialCurrentPdfName": "Paper.pdf",
        "initialCurrentPdfDocumentId": "doc-1",
        "initialCurrentPdfPage": {
            "document_id": "doc-1",
            "page_index": 0,
            "page_number": 1,
            "markdown_start_line": None,
            "mapping_method": None,
        },
    }


def test_project_document_baseline_snapshot_metadata_rejects_absent_digest_keys() -> (
    None
):
    snapshot = ProjectDocumentSnapshot.from_metadata(
        {
            "id": "doc-1",
            "title": "Old baseline.pdf",
            "status": "uploaded",
        }
    )

    assert snapshot is None


def test_selection_with_trusted_document_title_ignores_partial_baseline_snapshot() -> (
    None
):
    selection = {
        "document_id": "doc-1",
        "text": "selected text",
        "pages": [],
    }
    baseline = {
        "projectDocumentSnapshots": [
            {
                "id": "doc-1",
                "title": "Legacy partial title.pdf",
                "status": "uploaded",
            }
        ]
    }

    enriched = selection_with_trusted_document_title(selection, baseline)

    assert enriched == selection
    assert "document_title" not in enriched


def test_selection_with_trusted_document_title_uses_complete_baseline_snapshot() -> (
    None
):
    selection = {
        "document_id": "doc-1",
        "document_title": "Client title.pdf",
        "text": "selected text",
        "pages": [],
    }
    baseline = {
        "projectDocumentSnapshots": [
            {
                "id": "doc-1",
                "title": "  Complete\nsnapshot title.pdf  ",
                "status": "uploaded",
                "checksum_sha256": "checksum",
                "source_pdf_sha256": None,
                "ocr_markdown_sha256": None,
                "ocr_blocks_sha256": None,
            }
        ]
    }

    enriched = selection_with_trusted_document_title(selection, baseline)

    assert enriched == {
        **selection,
        "document_title": "Complete snapshot title.pdf",
    }


def test_current_pdf_state_from_thread_rejects_invalid_optional_page_fields() -> None:
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "current_pdf_state": {
                "name": "paper.pdf",
                "document_id": "doc-1",
                "page": {
                    "document_id": "doc-1",
                    "page_index": 1,
                    "page_number": 2,
                    "markdown_start_line": False,
                },
            }
        },
    )

    current_pdf = current_pdf_state_from_thread(thread)

    assert current_pdf is not None
    assert current_pdf.name == "paper.pdf"
    assert current_pdf.document_id == "doc-1"
    assert current_pdf.page is None


def test_pdf_chat_context_baseline_from_metadata_accepts_valid_full_baseline() -> None:
    baseline = pdf_chat_context_baseline_from_metadata(
        _valid_context_baseline_metadata()
    )

    assert baseline == {
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        "projectDocumentSnapshots": [_baseline_snapshot().to_metadata()],
        "initialCurrentPdfName": "Paper.pdf",
        "initialCurrentPdfDocumentId": "doc-1",
        "initialCurrentPdfPage": {
            "document_id": "doc-1",
            "page_index": 0,
            "page_number": 1,
            "markdown_start_line": None,
            "mapping_method": None,
        },
    }


def test_pdf_chat_context_baseline_from_metadata_drops_unknown_legacy_key() -> None:
    baseline = pdf_chat_context_baseline_from_metadata(
        _valid_context_baseline_metadata()
    )

    assert baseline is not None
    assert "projectDocumentIds" not in baseline


@pytest.mark.parametrize(
    "metadata",
    [
        {
            **_valid_context_baseline_metadata(),
            "initialCurrentPdfPage": {
                "document_id": "doc-1",
                "page_index": False,
                "page_number": 1,
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "initialCurrentPdfName": 7,
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocuments": {
                "total_count": True,
                "rendered_count": 1,
                "truncated": False,
                "items": [],
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocumentSnapshots": [
                {
                    "id": "doc-1",
                    "title": "Partial legacy snapshot.pdf",
                    "status": "uploaded",
                }
            ],
        },
    ],
)
def test_pdf_chat_context_baseline_from_metadata_rejects_malformed_known_fields(
    metadata: object,
) -> None:
    assert pdf_chat_context_baseline_from_metadata(metadata) is None


async def test_malformed_existing_context_baseline_rebuilds_and_persists() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "retained": "thread metadata",
            "context_baseline": {
                "initialCurrentPdfName": 7,
                "projectDocumentIds": ["legacy-doc"],
                "initialCurrentPdfPage": {
                    "document_id": "legacy-doc",
                    "page_index": False,
                    "page_number": 1,
                },
            },
        },
    )

    baseline = await ensure_context_baseline(
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page={
            "document_id": "doc-fresh",
            "page_index": 2,
            "page_number": 3,
        },
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 1
    assert loader.session.flush_calls == 1
    assert thread.metadata_json["retained"] == "thread metadata"
    assert thread.metadata_json["context_baseline"] == baseline
    assert baseline["initialCurrentPdfName"] == "Fresh.pdf"
    assert baseline["initialCurrentPdfDocumentId"] == "doc-fresh"
    assert baseline["initialCurrentPdfPage"] == {
        "document_id": "doc-fresh",
        "page_index": 2,
        "page_number": 3,
    }
    assert baseline["projectDocumentSnapshots"] == [document.to_metadata()]
    assert "projectDocumentIds" not in baseline


async def _seed_thread(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    project_id: UUID | None = None,
    title: str = "New chat",
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        if project_id is None:
            project = Project(name=f"Project {uuid4()}")
            session.add(project)
            await session.flush()
            project_id = UUID(str(project.id))
        thread = await ChatRepository(session).create_thread(
            project_id=project_id,
            title=title,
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
            ocr_blocks_json=[],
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
    status: DocumentStatus = DocumentStatus.ocr_ready,
    with_ocr: bool = True,
) -> UUID:
    async with session_factory() as session:
        document = Document(
            title=title,
            original_filename=f"{title}.pdf",
            content_type="application/pdf",
            file_size=1,
            checksum_sha256=uuid4().hex,
            status=status,
        )
        session.add(document)
        await session.flush()
        if with_ocr:
            artifact = DocumentArtifact(
                document_id=document.id,
                ocr_markdown=f"OCR text for {title}",
                ocr_blocks_json=[],
            )
            set_artifact_source_hashes(artifact)
            session.add(artifact)
        session.add(ProjectDocument(project_id=project_id, document_id=document.id))
        await session.commit()
        return UUID(str(document.id))


async def _mark_document_ocr_ready(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    *,
    title: str | None = None,
    ocr_markdown: str = "OCR text after baseline",
) -> None:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        if title is not None:
            document.title = title
        document.status = DocumentStatus.ocr_ready
        artifact = await session.get(DocumentArtifact, document_id)
        if artifact is None:
            artifact = DocumentArtifact(document_id=document_id)
            session.add(artifact)
        artifact.ocr_markdown = ocr_markdown
        artifact.ocr_blocks_json = []
        set_artifact_source_hashes(artifact)
        await session.commit()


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


def _page_alignment_json(
    *,
    document_id: UUID,
    page_index: int,
    source_hashes: dict[str, str | None],
    lines: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "version": SELECTION_ALIGNMENT_SHARD_VERSION,
        "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
        "document_id": str(document_id),
        "page_index": page_index,
        "source_hashes": source_hashes,
        "lines": lines,
        "build_summary": {
            "line_count": len(lines),
            "mapped_line_count": sum(
                1 for line in lines if line.get("markdown_fragments")
            ),
        },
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
        [],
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
            alignment_json=_page_alignment_json(
                document_id=document.id,
                page_index=2,
                source_hashes=source_hashes,
                lines=[
                    {
                        "page_index": 2,
                        "markdown_fragments": [
                            {"markdown_offsets": {"start": 7, "end": 13}},
                            {"markdown_offsets": {"start": 14, "end": 20}},
                        ],
                    }
                ],
            ),
        )
    )
    await session.flush()
    return True


async def _fail_list_messages(
    self: ChatRepository, thread_id: UUID
) -> list[ChatMessage]:
    del self, thread_id
    raise AssertionError("list_messages should not be used")


async def test_visible_message_order_helpers_use_targeted_queries_and_ignore_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    human_1_id = UUID("00000000-0000-0000-0000-000000000001")
    assistant_id = UUID("00000000-0000-0000-0000-000000000002")
    human_2_id = UUID("00000000-0000-0000-0000-000000000003")
    context_id = UUID("00000000-0000-0000-0000-000000000004")

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_1_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="first human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=assistant_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.ai,
                    content="assistant",
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=human_2_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="second human",
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
                ChatMessage(
                    id=context_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="ignored context",
                    created_at=base_time + timedelta(seconds=3),
                    updated_at=base_time + timedelta(seconds=3),
                ),
            ]
        )
        await session.commit()

    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        repository = ChatRepository(session)
        latest_visible = await repository.get_latest_visible_message(thread_id)
        latest_human = await repository.get_latest_human_message(thread_id)
        assert latest_visible is not None
        assert latest_human is not None

        previous_human = await repository.get_human_message_before(
            thread_id=thread_id,
            message=latest_human,
        )
        assert previous_human is not None
        following_visible = await repository.list_visible_messages_after(
            thread_id=thread_id,
            message=previous_human,
        )
        tail_ids = await repository.list_visible_tail_message_ids(
            thread_id=thread_id,
            limit=2,
        )

    assert UUID(str(latest_visible.id)) == human_2_id
    assert UUID(str(latest_human.id)) == human_2_id
    assert UUID(str(previous_human.id)) == human_1_id
    assert [UUID(str(message.id)) for message in following_visible] == [
        assistant_id,
        human_2_id,
    ]
    assert tail_ids == (assistant_id, human_2_id)


async def test_prepare_new_run_creates_human_message_and_prepared_run(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "document_title": "Client\n</active_selection>",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    enriched_selection = {
        **selection,
        "document_title": "Scoped document",
    }

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
    assert prepared.context["selection"] == enriched_selection
    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(document_id)
    assert prepared.replacement_plan is None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "You are an expert assistant" in prepared.agent_input["messages"][0].content
    assert "<active_selection>" in prepared.agent_input["messages"][0].content
    agent_message = prepared.agent_input["messages"][1]
    assert isinstance(agent_message, HumanMessage)
    assert agent_message.id == str(message_id)
    assert agent_message.content == "Explain the proof"

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)

    assert thread is not None
    assert thread.title == "New chat"
    assert thread.metadata_json is not None
    baseline = thread.metadata_json["context_baseline"]
    assert baseline["initialCurrentPdfName"] == "paper.pdf"
    assert baseline["projectDocuments"]["items"][0]["is_current"] is True
    assert "projectDocumentIds" not in baseline
    assert baseline["projectDocumentSnapshots"][0]["id"] == str(document_id)
    assert baseline["projectDocumentSnapshots"][0]["title"] == "Scoped document"
    assert baseline["projectDocumentSnapshots"][0]["status"] == "uploaded"
    assert "has_ocr" not in baseline["projectDocumentSnapshots"][0]
    assert [(message.role, message.content) for message in messages] == [
        (
            ChatMessageRole.context,
            f"<active_selection>\nDocument id: {document_id}\nDocument title: Scoped document\nPages: 1\nText:\n  selected text\n</active_selection>",
        ),
        (ChatMessageRole.human, "Explain the proof"),
    ]
    assert [(message.id, message.role) for message in messages] == [
        (messages[0].id, ChatMessageRole.context),
        (message_id, ChatMessageRole.human),
    ]
    assert messages[0].metadata_json == {"selection": enriched_selection}
    assert messages[0].is_generated_context is True
    assert messages[0].context_event == "active_selection"
    assert UUID(str(messages[0].context_human_message_id)) == message_id
    assert messages[1].metadata_json == {"selection": selection}
    assert messages[1].turn_id == prepared.turn_id


async def test_prepare_new_run_for_streaming_leaves_session_open(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="Keep session usable"),
        )
        assert await session.scalar(text("select 1")) == 1


async def test_prepare_new_run_for_streaming_failure_does_not_commit_messages(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async def fail_context_replacement(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("forced failure after human message")

    monkeypatch.setattr(
        ChatRepository,
        "replace_context_messages_for_human",
        fail_context_replacement,
    )

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="forced failure"):
            await ChatRunService(
                session, _service_request()
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=ChatRunRequest(message="This must roll back"),
            )
        await session.rollback()

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)

    assert messages == []


async def test_prepare_new_run_logs_and_strips_selection_debug_metrics(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "document_title": "Scoped document",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        "debug_metrics": {
            "resolution_method": "selection_alignment",
            "final_resolution_method": "selection_alignment_statement_expanded",
            "text_match_score": 0.95,
            "raw_text_length": 13,
            "selected_page_indices": [0],
            "partial_line_expanded": True,
            "unknown_field": "ignored",
            "fell_back_to_raw": "false",
            "resolved_text_length": -1,
            "partial_line_expansion_count": True,
            "expanded_statement_indices": list(range(101)),
        },
    }
    expected_selection = {
        "document_id": str(document_id),
        "document_title": "Scoped document",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    with caplog.at_level(logging.INFO, logger=chat_run_service_module.__name__):
        async with session_factory() as session:
            prepared = await ChatRunService(
                session, _service_request()
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=ChatRunRequest(
                    message="Explain the proof",
                    message_id=message_id,
                    selection=selection,
                ),
            )

    assert prepared.context["selection"] == expected_selection
    assert "debug_metrics" not in prepared.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)

    assert messages[0].metadata_json is not None
    assert messages[0].metadata_json["selection"] == expected_selection
    assert messages[1].metadata_json == {"selection": expected_selection}

    records = [
        record
        for record in caplog.records
        if record.message == "selection_debug_metrics"
    ]
    assert len(records) == 1
    logged = records[0].selection_debug_metrics
    assert logged["thread_id"] == str(thread_id)
    assert logged["human_message_id"] == str(message_id)
    assert logged["document_id"] == str(document_id)
    assert logged["metrics"] == {
        "resolution_method": "selection_alignment",
        "final_resolution_method": "selection_alignment_statement_expanded",
        "text_match_score": 0.95,
        "raw_text_length": 13,
        "selected_page_indices": [0],
        "partial_line_expanded": True,
    }


async def test_prepare_new_run_does_not_load_full_message_list(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain without full load",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    assert prepared.human_message_id is not None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert isinstance(prepared.agent_input["messages"][1], HumanMessage)


async def test_replace_context_messages_for_human_batches_context_creation(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    old_turn_id = uuid4()
    new_turn_id = uuid4()
    selection = {
        "document_id": str(uuid4()),
        "text": "new selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    page = {
        "document_id": selection["document_id"],
        "page_index": 1,
        "page_number": 2,
    }

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
            turn_id=old_turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=old_turn_id,
            generated_context_drafts=(
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="old context",
                    metadata_json={"selection": {"text": "old selected text"}},
                ),
            ),
        )
        await session.commit()

    async def fail_create_message(*args: object, **kwargs: object) -> ChatMessage:
        del args, kwargs
        raise AssertionError("context replacement should not call create_message")

    drafts = build_turn_generated_context(
        selection=selection,
        current_pdf=CurrentPdfContext(
            name="paper.pdf",
            document_id=selection["document_id"],
            page=page,
        ),
        include_reading_position=True,
    )
    monkeypatch.setattr(ChatRepository, "create_message", fail_create_message)

    async with session_factory() as session:
        await ChatRepository(session).replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=new_turn_id,
            generated_context_drafts=drafts,
        )
        await session.commit()

    async with session_factory() as session:
        messages = await ChatRepository(
            session
        ).list_generated_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
        )
    assert [message.content for message in messages] == [
        drafts[0].content,
        drafts[1].content,
    ]
    assert [message.metadata_json for message in messages] == [
        drafts[0].metadata_json,
        drafts[1].metadata_json,
    ]
    assert {message.turn_id for message in messages} == {new_turn_id}
    assert all(message.is_generated_context for message in messages)
    assert [message.context_event for message in messages] == [
        "reading_position",
        "active_selection",
    ]
    assert {message.context_human_message_id for message in messages} == {human_id}


async def test_generated_context_rows_cascade_when_human_message_is_deleted(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    turn_id = uuid4()
    drafts = build_turn_generated_context(
        selection={
            "document_id": str(uuid4()),
            "text": "selected text",
            "pages": [{"page_index": 0, "rects": []}],
        },
        current_pdf=CurrentPdfContext(),
    )

    async with session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))
        repository = ChatRepository(session)
        human = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
            turn_id=turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            generated_context_drafts=drafts,
        )
        await session.delete(human)
        await session.commit()

    async with session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))
        messages = await ChatRepository(session).list_messages(thread_id)
    assert messages == []


async def test_prepare_new_run_uses_initial_page_as_baseline_not_context_event(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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

    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<reading_position>" not in prepared.agent_input["messages"][0].content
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


async def test_prepare_new_run_injects_mentioned_statement_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_ocr_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.1",
                            "statement": "Theorem 4.1.",
                        },
                        {
                            "index": 1,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                            "proof": "Proof body should not be injected.",
                            "markdown_start_line": 120,
                            "markdown_end_line": 128,
                            "proof_markdown_start_line": 129,
                            "proof_markdown_end_line": 160,
                            "references": [0],
                        },
                    ]
                }
            ),
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="How does Lemma 4.5 depend on previous results?",
                currentPdfName="OCR document",
                currentPdfDocumentId=str(document_id),
            ),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert '<mentioned_statements document_id="' in context_message.content
    assert "Statements explicitly mentioned by the user:" in context_message.content
    assert "- Lemma 4.5" in context_message.content
    assert "markdown_lines: 120-128" in context_message.content
    assert "proof_markdown_lines: 129-160" in context_message.content
    assert "references: Theorem 4.1" in context_message.content
    assert "Proof body should not be injected" not in context_message.content

    async with session_factory() as session:
        messages = await ChatRepository(
            session
        ).list_generated_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=prepared.human_message_id,
        )

    assert [message.context_event for message in messages] == ["mentioned_statements"]
    assert messages[0].metadata_json["mentioned_statements"][0]["name"] == "Lemma 4.5"


async def test_prepare_new_run_injects_mentions_for_document_added_after_baseline(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, first_document_id = await _seed_project_with_ocr_document(
        session_factory
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Start on the first document.",
                currentPdfName="OCR document",
                currentPdfDocumentId=str(first_document_id),
            ),
        )

    second_document_id = await _seed_project_document(
        session_factory,
        project_id,
        title="Post-baseline document",
    )
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=second_document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                            "markdown_start_line": 20,
                            "markdown_end_line": 21,
                        },
                    ]
                }
            ),
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Can you locate Lemma 4.5?",
                currentPdfName="Post-baseline document",
                currentPdfDocumentId=str(second_document_id),
            ),
        )

    context_contents = [
        message.content
        for message in prepared.agent_input["messages"]
        if isinstance(message, SystemMessage)
    ]
    mentioned_context = next(
        content for content in context_contents if "<mentioned_statements" in content
    )
    assert f'document_id="{second_document_id}"' in mentioned_context
    assert "- Lemma 4.5" in mentioned_context
    assert "markdown_lines: 20-21" in mentioned_context


async def test_prepare_new_run_reuses_project_documents_for_page_and_baseline(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    list_document_calls = 0
    original_list_document_snapshots = ProjectsRepository.list_document_snapshots

    async def counted_list_document_snapshots(
        self: ProjectsRepository,
        project_id: UUID,
    ) -> list[ProjectDocumentSnapshot]:
        nonlocal list_document_calls
        list_document_calls += 1
        return await original_list_document_snapshots(self, project_id)

    monkeypatch.setattr(
        ProjectsRepository,
        "list_document_snapshots",
        counted_list_document_snapshots,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
    assert "projectDocumentIds" not in prepared.context["contextBaseline"]
    snapshots = prepared.context["contextBaseline"]["projectDocumentSnapshots"]
    assert len(snapshots) == 1
    assert snapshots[0]["id"] == str(document_id)
    assert snapshots[0]["title"] == "Scoped document"
    assert snapshots[0]["status"] == "uploaded"
    assert "has_ocr" not in snapshots[0]
    assert isinstance(snapshots[0]["checksum_sha256"], str)
    assert snapshots[0]["source_pdf_sha256"] is None
    assert snapshots[0]["ocr_markdown_sha256"] is None
    assert snapshots[0]["ocr_blocks_sha256"] is None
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
    project_id, document_id = await _seed_project_with_ocr_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 2},
        )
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
    project_id, document_id = await _seed_project_with_ocr_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    source_hashes = _build_source_hashes(
        "line 1\nline 2\nline 3\nline 4\n",
        [],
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
                alignment_json=_page_alignment_json(
                    document_id=document_id,
                    page_index=2,
                    source_hashes=source_hashes,
                    lines=[],
                ),
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
    project_id, document_id = await _seed_project_with_ocr_document(session_factory)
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
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
    async def fail_project_document_context_diff(**kwargs: Any) -> None:
        del kwargs
        raise RuntimeError("forced failure after page context")

    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_alignment_pages",
        _fake_rebuild_alignment_pages,
    )
    monkeypatch.setattr(
        chat_turn_context_module,
        "project_document_context_diff",
        fail_project_document_context_diff,
    )
    project_id, document_id = await _seed_project_with_ocr_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="forced failure"):
            await ChatRunService(
                session, _service_request()
            ).prepare_new_run_for_streaming(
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
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 2},
        )

    assert thread is not None
    assert thread.title == "New chat"
    assert thread.metadata_json is None
    assert alignment_page is None


async def test_prepare_new_run_adds_sparse_reading_position_on_page_change(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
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
        same_page = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
        next_page = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
    assert (
        "You are an expert assistant"
        not in next_page.agent_input["messages"][0].content
    )
    assert "<reading_position>" in next_page.agent_input["messages"][0].content
    assert "Current visible page: 2" in next_page.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    reading_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "reading_position"
    ]
    assert len(reading_events) == 1
    assert reading_events[0].metadata_json["current_pdf_page"]["page_number"] == 2


async def test_prepare_new_run_reuses_persisted_current_pdf_state_when_omitted(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        first = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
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
        second = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="Still on the same PDF"),
        )

    assert first.context["currentPdfDocumentId"] == str(document_id)
    assert second.context["currentPdfName"] == "paper.pdf"
    assert second.context["currentPdfDocumentId"] == str(document_id)
    assert second.context["currentPdfPage"] == first.context["currentPdfPage"]
    assert len(second.agent_input["messages"]) == 1

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["current_pdf_state"] == {
        "name": "paper.pdf",
        "document_id": str(document_id),
        "page": first.context["currentPdfPage"],
    }
    assert [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "reading_position"
    ] == []


async def test_prepare_new_run_document_only_delta_updates_state_and_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    second_document_id = await _seed_project_document(
        session_factory,
        project_id,
        title="Second.pdf",
        with_ocr=False,
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )
    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Now this document",
                currentPdfName="Second.pdf",
                currentPdfDocumentId=str(second_document_id),
                currentPdfPage=None,
            ),
        )

    assert prepared.context["currentPdfName"] == "Second.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(second_document_id)
    assert prepared.context["currentPdfPage"] is None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<reading_position>" in prepared.agent_input["messages"][0].content
    assert "Current open PDF: Second.pdf" in prepared.agent_input["messages"][0].content
    assert str(second_document_id) in prepared.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    reading_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "reading_position"
    ]
    assert len(reading_events) == 1
    assert reading_events[0].metadata_json["reading_position"] == {
        "current_pdf_name": "Second.pdf",
        "document_id": str(second_document_id),
    }
    assert reading_events[0].metadata_json["current_pdf_page"] is None


async def test_prepare_new_run_explicit_null_clears_current_pdf_state(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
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
        cleared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="No PDF",
                currentPdfName=None,
                currentPdfDocumentId=None,
                currentPdfPage=None,
            ),
        )

    assert cleared.context["currentPdfName"] is None
    assert cleared.context["currentPdfDocumentId"] is None
    assert cleared.context["currentPdfPage"] is None
    assert len(cleared.agent_input["messages"]) == 1

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["current_pdf_state"] == {
        "name": None,
        "document_id": None,
        "page": None,
    }


async def test_prepare_rerun_with_omitted_pdf_fields_uses_persisted_state(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        prepared_first = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )
    async with session_factory() as session:
        assistant = await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=prepared_first.turn_id,
        )
        assistant_id = UUID(str(assistant.id))
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(document_id)
    assert prepared.context["currentPdfPage"] is None


async def test_prepare_rerun_preserves_original_mentioned_statement_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, first_document_id = await _seed_project_with_ocr_document(
        session_factory
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    second_document_id = await _seed_project_document(
        session_factory,
        project_id,
        title="Later document",
    )

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        for document_id, line in (
            (first_document_id, 10),
            (second_document_id, 50),
        ):
            await repository.replace_for_document(
                document_id=document_id,
                app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                    {
                        "statements": [
                            {
                                "index": 0,
                                "type": "Lemma",
                                "author_label": "4.5",
                                "statement": "Lemma 4.5.",
                                "markdown_start_line": line,
                                "markdown_end_line": line + 1,
                            },
                        ]
                    }
                ),
            )
        await session.commit()

    async with session_factory() as session:
        prepared_first = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain Lemma 4.5.",
                currentPdfName="OCR document",
                currentPdfDocumentId=str(first_document_id),
            ),
        )
    async with session_factory() as session:
        repository = ChatRepository(session)
        assistant = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=prepared_first.turn_id,
        )
        assistant_id = UUID(str(assistant.id))
        thread = await repository.get_thread(thread_id)
        assert thread is not None
        metadata = (
            thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
        )
        thread.metadata_json = {
            **metadata,
            "current_pdf_state": {
                "name": "Later document",
                "document_id": str(second_document_id),
                "page": None,
            },
        }
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    mention_drafts = [
        draft
        for draft in prepared.replacement_plan.generated_context_drafts
        if draft.event == "mentioned_statements"
    ]
    assert len(mention_drafts) == 1
    assert f'document_id="{first_document_id}"' in mention_drafts[0].content
    assert f'document_id="{second_document_id}"' not in mention_drafts[0].content
    assert "markdown_lines: 10-11" in mention_drafts[0].content
    assert "markdown_lines: 50-51" not in mention_drafts[0].content
    assert mention_drafts[0].metadata_json["mentioned_statements"][0][
        "document_id"
    ] == str(first_document_id)


async def test_prepare_rerun_preserves_absent_mentioned_statement_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, first_document_id = await _seed_project_with_ocr_document(
        session_factory
    )
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    second_document_id = await _seed_project_document(
        session_factory,
        project_id,
        title="Later current document",
    )

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=second_document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                            "markdown_start_line": 50,
                            "markdown_end_line": 51,
                        },
                    ]
                }
            ),
        )
        await session.commit()

    async with session_factory() as session:
        prepared_first = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain Lemma 4.5.",
                currentPdfName="OCR document",
                currentPdfDocumentId=str(first_document_id),
            ),
        )
    async with session_factory() as session:
        repository = ChatRepository(session)
        assistant = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=prepared_first.turn_id,
        )
        assistant_id = UUID(str(assistant.id))
        thread = await repository.get_thread(thread_id)
        assert thread is not None
        metadata = (
            thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
        )
        thread.metadata_json = {
            **metadata,
            "current_pdf_state": {
                "name": "Later current document",
                "document_id": str(second_document_id),
                "page": None,
            },
        }
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    assert all(
        draft.event != "mentioned_statements"
        for draft in prepared.replacement_plan.generated_context_drafts
    )
    assert all(
        '<mentioned_statements document_id="' not in message.content
        for message in prepared.agent_input["messages"]
        if isinstance(message, SystemMessage)
    )


async def test_prepare_new_run_adds_sparse_project_document_added_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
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
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_added>" in context_message.content
    assert str(added_id) in context_message.content


async def test_prepare_new_run_omits_project_document_context_for_add_then_remove(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    transient_document_id = await _seed_project_document(
        session_factory,
        project_id,
        title="Transient Paper",
    )
    async with session_factory() as session:
        await ProjectsRepository(session).remove_document(
            project_id,
            transient_document_id,
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 1
    assert all(
        "<project_document_added>" not in message.content
        and "<project_document_changed>" not in message.content
        for message in prepared.agent_input["messages"]
        if isinstance(message, SystemMessage)
    )


async def test_prepare_new_run_adds_project_document_changed_context_when_ocr_ready(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    await _mark_document_ocr_ready(
        session_factory,
        document_id,
        title="Scoped document with OCR",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_changed>" in context_message.content
    assert str(document_id) in context_message.content
    assert 'status="ocr_markdown_no_rag_chunks"' in context_message.content
    assert 'status="ocr_ready"' not in context_message.content
    assert "has_ocr" not in context_message.content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    changed_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_changed"
    ]
    assert len(changed_events) == 1
    assert changed_events[0].metadata_json["project_document_events"][0]["item"][
        "id"
    ] == str(document_id)
    snapshot = changed_events[0].metadata_json["project_document_events"][0]["snapshot"]
    assert snapshot["id"] == str(document_id)
    assert snapshot["ocr_markdown_sha256"] is not None

    async with session_factory() as session:
        unchanged = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="Anything else?"),
        )

    assert len(unchanged.agent_input["messages"]) == 1


async def test_prepare_new_run_adds_changed_context_for_post_baseline_added_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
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
        title="New Pending Paper",
        status=DocumentStatus.uploaded,
        with_ocr=False,
    )

    async with session_factory() as session:
        added = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="What was added?"),
        )

    assert len(added.agent_input["messages"]) == 2
    added_context = added.agent_input["messages"][0]
    assert isinstance(added_context, SystemMessage)
    assert "<project_document_added>" in added_context.content
    assert str(added_id) in added_context.content

    await _mark_document_ocr_ready(session_factory, added_id)

    async with session_factory() as session:
        changed = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="Is the new paper ready?"),
        )

    assert len(changed.agent_input["messages"]) == 2
    changed_context = changed.agent_input["messages"][0]
    assert isinstance(changed_context, SystemMessage)
    assert "<project_document_changed>" in changed_context.content
    assert str(added_id) in changed_context.content
    assert 'status="ocr_markdown_no_rag_chunks"' in changed_context.content
    assert 'status="ocr_ready"' not in changed_context.content
    assert "has_ocr" not in changed_context.content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    added_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_added"
    ]
    changed_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_changed"
    ]
    assert len(added_events) == 1
    assert added_events[0].metadata_json["project_document_events"][0]["snapshot"][
        "id"
    ] == str(added_id)
    assert (
        added_events[0].metadata_json["project_document_events"][0]["snapshot"][
            "ocr_markdown_sha256"
        ]
        is None
    )
    assert len(changed_events) == 1
    assert changed_events[0].metadata_json["project_document_events"][0]["snapshot"][
        "id"
    ] == str(added_id)
    assert (
        changed_events[0].metadata_json["project_document_events"][0]["snapshot"][
            "ocr_markdown_sha256"
        ]
        is not None
    )


async def test_prepare_new_run_adds_changed_context_for_checksum_only_update(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    await _mark_document_ocr_ready(
        session_factory,
        document_id,
        ocr_markdown="OCR text version one",
    )
    async with session_factory() as session:
        first_change = await ChatRunService(
            session,
            _service_request(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="Is OCR ready?"),
        )

    assert len(first_change.agent_input["messages"]) == 2
    assert (
        "<project_document_changed>" in first_change.agent_input["messages"][0].content
    )

    await _mark_document_ocr_ready(
        session_factory,
        document_id,
        ocr_markdown="OCR text version two",
    )
    async with session_factory() as session:
        second_change = await ChatRunService(
            session,
            _service_request(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="Did OCR content change?"),
        )

    assert len(second_change.agent_input["messages"]) == 2
    assert (
        "<project_document_changed>" in second_change.agent_input["messages"][0].content
    )

    async with session_factory() as session:
        unchanged = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="Anything else changed?"),
        )
        messages = await ChatRepository(session).list_messages(thread_id)

    assert len(unchanged.agent_input["messages"]) == 1
    changed_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_changed"
    ]
    assert len(changed_events) == 2
    first_snapshot = changed_events[0].metadata_json["project_document_events"][0][
        "snapshot"
    ]
    second_snapshot = changed_events[1].metadata_json["project_document_events"][0][
        "snapshot"
    ]
    assert first_snapshot["id"] == str(document_id)
    assert second_snapshot["id"] == str(document_id)
    assert first_snapshot["status"] == second_snapshot["status"] == "ocr_ready"
    assert "has_ocr" not in first_snapshot
    assert "has_ocr" not in second_snapshot
    assert (
        first_snapshot["ocr_markdown_sha256"] != second_snapshot["ocr_markdown_sha256"]
    )


async def test_prepare_new_run_ignores_legacy_project_document_event_without_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(session, _service_request()).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    await _mark_document_ocr_ready(
        session_factory,
        document_id,
        title="Scoped document with OCR",
    )

    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.context,
            content="<project_document_changed>legacy</project_document_changed>",
            metadata_json={
                "generated_context": True,
                "context_event": "project_document_changed",
                "human_message_id": str(uuid4()),
                "project_document": {
                    "id": str(document_id),
                    "title": "Scoped document with OCR",
                    "status": "ocr_ready",
                    "is_current": False,
                },
            },
            turn_id=uuid4(),
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_changed>" in context_message.content
    assert str(document_id) in context_message.content
    assert 'status="ocr_markdown_no_rag_chunks"' in context_message.content
    assert "has_ocr" not in context_message.content


async def test_prepare_new_run_treats_old_baseline_without_snapshots_as_all_added(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(session_factory, project_id=project_id)
    old_baseline = {
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": str(document_id),
                    "title": "Scoped document",
                    "status": "uploaded",
                    "is_current": False,
                }
            ],
        },
        "projectDocumentIds": [str(document_id)],
        "initialCurrentPdfName": None,
        "initialCurrentPdfPage": None,
    }
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        assert thread is not None
        thread.metadata_json = {"context_baseline": old_baseline}
        await session.commit()

    added_id = await _seed_project_document(
        session_factory,
        project_id,
        title="New Paper",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert context_message.content.count("<project_document_added>") == 1
    contents = context_message.content
    assert str(document_id) in contents
    assert str(added_id) in contents

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    added_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_added"
    ]
    assert len(added_events) == 1
    assert {
        event["snapshot"]["id"]
        for event in added_events[0].metadata_json["project_document_events"]
    } == {str(document_id), str(added_id)}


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
        with pytest.raises(InvalidChatRerunError) as exc_info:
            await ChatRunService(
                session, _service_request()
            ).prepare_rerun_for_streaming(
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
        with pytest.raises(InvalidChatEditError) as exc_info:
            await ChatRunService(
                session, _service_request()
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=message_ids[1],
                payload=ChatEditRequest(message="wrong role"),
            )
    assert exc_info.value.status_code == 409
    assert "not a user message" in exc_info.value.detail

    async with session_factory() as session:
        with pytest.raises(InvalidChatEditError) as exc_info:
            await ChatRunService(
                session, _service_request()
            ).prepare_edit_for_streaming(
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
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.human_message_id == human_id
    assert prepared.turn_id is not None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "You are an expert assistant" in prepared.agent_input["messages"][0].content
    assert isinstance(prepared.agent_input["messages"][1], HumanMessage)
    assert prepared.agent_input["messages"][1].content == "question"
    assert prepared.checkpoint_id == "cp-rerun-before-human"
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.expected_tail_message_ids == (assistant_id,)
    assert prepared.replacement_plan.human_message_id == human_id
    assert prepared.replacement_plan.turn_id == prepared.turn_id
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.update_human_message is None
    assert prepared.replacement_plan.generated_context_drafts == ()
    assert checkpoint_history.before_turn_calls == [(thread_id, prepared.turn_id)]

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "question"),
        (assistant_id, ChatMessageRole.ai, "answer"),
    ]


async def test_prepare_rerun_later_turn_does_not_rebuild_initial_prompt(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    (
        _first_human_id,
        _first_assistant_id,
        second_human_id,
        second_assistant_id,
    ) = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "follow-up question"),
            (ChatMessageRole.ai, "follow-up answer"),
        ],
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=second_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.human_message_id == second_human_id
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)
    assert replay_message.content == "follow-up question"


async def test_prepare_rerun_uses_targeted_queries_and_rebuilds_context(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "question with page context"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    page_context = {
        "document_id": str(uuid4()),
        "page_index": 4,
        "page_number": 5,
    }
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {
                "projectDocumentIds": [],
                "initialCurrentPdfName": None,
                "initialCurrentPdfPage": None,
            }
        }
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<reading_position>Current visible page: 5</reading_position>",
                metadata_json={
                    "reading_position": {
                        "current_pdf_name": "paper.pdf",
                        "document_id": page_context["document_id"],
                    },
                    "current_pdf_page": page_context,
                },
                is_generated_context=True,
                context_event="reading_position",
                context_human_message_id=human_id,
            )
        )
        await session.commit()
    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfPage"] == page_context
    assert prepared.replacement_plan is not None
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "reading_position"
    )
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "Current visible page: 5" in prepared.agent_input["messages"][0].content


async def test_prepare_rerun_replays_projected_project_document_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "question with document context"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    document_id = str(uuid4())

    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<project_document_added>doc</project_document_added>",
                metadata_json={
                    "project_document_events": [
                        {
                            "item": {
                                "id": document_id,
                                "title": "Added.pdf",
                                "status": "uploaded",
                                "is_current": False,
                            },
                            "snapshot": {
                                "id": document_id,
                                "title": "Added.pdf",
                                "status": "uploaded",
                                "checksum_sha256": None,
                                "source_pdf_sha256": None,
                                "ocr_markdown_sha256": "ocr",
                                "ocr_blocks_sha256": "blocks",
                            },
                        }
                    ],
                },
                is_generated_context=True,
                context_event="project_document_added",
                context_human_message_id=human_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "project_document_added"
    )
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<project_document_added>" in prepared.agent_input["messages"][0].content
    assert document_id in prepared.agent_input["messages"][0].content
    assert (
        'status="ocr_markdown_no_rag_chunks"'
        in prepared.agent_input["messages"][0].content
    )


async def test_prepare_rerun_replays_aggregated_project_document_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "question with document context"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    document_ids = [str(uuid4()), str(uuid4())]

    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<project_document_added>docs</project_document_added>",
                metadata_json={
                    "project_document_events": [
                        {
                            "item": {
                                "id": document_ids[0],
                                "title": "First.pdf",
                                "status": "uploaded",
                                "is_current": False,
                            },
                            "snapshot": {
                                "id": document_ids[0],
                                "title": "First.pdf",
                                "status": "uploaded",
                                "checksum_sha256": None,
                                "source_pdf_sha256": None,
                                "ocr_markdown_sha256": "first-ocr",
                                "ocr_blocks_sha256": "first-blocks",
                            },
                        },
                        {
                            "item": {
                                "id": document_ids[1],
                                "title": "Second.pdf",
                                "status": "uploaded",
                                "is_current": False,
                            },
                            "snapshot": {
                                "id": document_ids[1],
                                "title": "Second.pdf",
                                "status": "uploaded",
                                "checksum_sha256": None,
                                "source_pdf_sha256": None,
                                "ocr_markdown_sha256": "second-ocr",
                                "ocr_blocks_sha256": "second-blocks",
                            },
                        },
                    ],
                },
                is_generated_context=True,
                context_event="project_document_added",
                context_human_message_id=human_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    draft = prepared.replacement_plan.generated_context_drafts[0]
    assert draft.event == "project_document_added"
    assert [
        event["item"]["id"] for event in draft.metadata_json["project_document_events"]
    ] == document_ids
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert context_message.content.count("<project_document_added>") == 1
    assert all(document_id in context_message.content for document_id in document_ids)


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
        with pytest.raises(ChatCheckpointUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_rerun_for_streaming(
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
        with pytest.raises(ChatTurnReplayUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_rerun_for_streaming(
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
    expected_selection = {
        "document_id": selection["document_id"],
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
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
        ).prepare_rerun_for_streaming(
            thread_id=preserved_thread_id,
            assistant_message_id=preserved_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert preserved.context["selection"] == expected_selection
    assert preserved.replacement_plan is not None
    assert len(preserved.replacement_plan.generated_context_drafts) == 1
    assert (
        preserved.replacement_plan.generated_context_drafts[0].event
        == "active_selection"
    )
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
        ).prepare_rerun_for_streaming(
            thread_id=cleared_thread_id,
            assistant_message_id=cleared_assistant_id,
            payload=ChatRerunRequest(selection=None),
        )

    assert cleared.context["selection"] is None
    assert cleared.replacement_plan is not None
    assert cleared.replacement_plan.generated_context_drafts == ()
    assert len(cleared.agent_input["messages"]) == 2
    assert isinstance(cleared.agent_input["messages"][0], SystemMessage)
    assert isinstance(cleared.agent_input["messages"][1], HumanMessage)

    _, malformed_thread_id = await _seed_thread(session_factory)
    _malformed_human_id, malformed_assistant_id = await _seed_messages(
        session_factory,
        malformed_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={
            0: {
                "selection": {
                    **selection,
                    "selection_expansion": {
                        "original_offsets": {"start": 0, "end": 1},
                        "expanded_offsets": {"start": 0, "end": 2},
                        "threshold": 0.5,
                        "expanded_statement_indices": [False],
                    },
                }
            }
        },
    )
    malformed_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        malformed = await ChatRunService(
            session,
            _service_request(malformed_history),
        ).prepare_rerun_for_streaming(
            thread_id=malformed_thread_id,
            assistant_message_id=malformed_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert malformed.context["selection"] is None
    assert malformed.replacement_plan is not None
    assert malformed.replacement_plan.generated_context_drafts == ()
    assert isinstance(malformed.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" not in malformed.agent_input["messages"][0].content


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
        ).prepare_edit_for_streaming(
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
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    replacement = prepared.agent_input["messages"][1]
    assert isinstance(replacement, HumanMessage)
    assert replacement.id == str(human_id)
    assert replacement.content == "new question"

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]


async def test_prepare_edit_later_turn_does_not_rebuild_initial_prompt(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    (
        _first_human_id,
        _first_assistant_id,
        second_human_id,
        second_assistant_id,
    ) = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "old follow-up"),
            (ChatMessageRole.ai, "old follow-up answer"),
        ],
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=second_human_id,
            payload=ChatEditRequest(message="new follow-up"),
        )

    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == (second_assistant_id,)
    assert len(prepared.agent_input["messages"]) == 1
    replacement = prepared.agent_input["messages"][0]
    assert isinstance(replacement, HumanMessage)
    assert replacement.content == "new follow-up"


async def test_prepare_edit_uses_targeted_queries_and_rebuilds_context(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "old question with context"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    page_context = {
        "document_id": str(uuid4()),
        "page_index": 2,
        "page_number": 3,
    }
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {
                "projectDocumentIds": [],
                "initialCurrentPdfName": None,
                "initialCurrentPdfPage": None,
            }
        }
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<reading_position>Current visible page: 3</reading_position>",
                metadata_json={
                    "reading_position": {
                        "current_pdf_name": "paper.pdf",
                        "document_id": page_context["document_id"],
                    },
                    "current_pdf_page": page_context,
                },
                is_generated_context=True,
                context_event="reading_position",
                context_human_message_id=human_id,
            )
        )
        await session.commit()
    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfPage"] == page_context
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.expected_tail_message_ids == (
        human_id,
        assistant_id,
    )
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "reading_position"
    )
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "Current visible page: 3" in prepared.agent_input["messages"][0].content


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
        with pytest.raises(ChatCheckpointUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_edit_for_streaming(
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
        with pytest.raises(ChatTurnReplayUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_edit_for_streaming(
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
    expected_selection = {
        "document_id": selection["document_id"],
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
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
        ).prepare_edit_for_streaming(
            thread_id=preserved_thread_id,
            human_message_id=preserved_human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert preserved.context["selection"] == expected_selection
    assert preserved.replacement_plan is not None
    assert preserved.replacement_plan.update_human_message is not None
    assert preserved.replacement_plan.update_human_message.metadata_json == {
        "selection": expected_selection
    }
    assert len(preserved.replacement_plan.generated_context_drafts) == 1
    assert (
        preserved.replacement_plan.generated_context_drafts[0].event
        == "active_selection"
    )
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
        ).prepare_edit_for_streaming(
            thread_id=cleared_thread_id,
            human_message_id=cleared_human_id,
            payload=ChatEditRequest(message="new question", selection=None),
        )

    assert cleared.context["selection"] is None
    assert cleared.replacement_plan is not None
    assert cleared.replacement_plan.update_human_message is not None
    assert cleared.replacement_plan.update_human_message.metadata_json is None
    assert cleared.replacement_plan.generated_context_drafts == ()
    assert len(cleared.agent_input["messages"]) == 2
    assert isinstance(cleared.agent_input["messages"][0], SystemMessage)
    assert isinstance(cleared.agent_input["messages"][1], HumanMessage)
    async with session_factory() as session:
        cleared_messages = await ChatRepository(session).list_messages(
            cleared_thread_id
        )
    assert cleared_messages[0].metadata_json == {"selection": selection}
    assert cleared_messages[0].content == "old question"
    assert cleared_messages[1].content == "old answer"

    _, malformed_thread_id = await _seed_thread(session_factory)
    malformed_human_id, _malformed_assistant_id = await _seed_messages(
        session_factory,
        malformed_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={
            0: {
                "selection": {
                    **selection,
                    "selection_expansion": {
                        "original_offsets": {"start": 0, "end": 1},
                        "expanded_offsets": {"start": 0, "end": 2},
                        "threshold": 0.5,
                        "expanded_statement_indices": [False],
                    },
                }
            }
        },
    )
    malformed_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        malformed = await ChatRunService(
            session,
            _service_request(malformed_history),
        ).prepare_edit_for_streaming(
            thread_id=malformed_thread_id,
            human_message_id=malformed_human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert malformed.context["selection"] is None
    assert malformed.replacement_plan is not None
    assert malformed.replacement_plan.update_human_message is not None
    assert malformed.replacement_plan.update_human_message.metadata_json is None
    assert malformed.replacement_plan.generated_context_drafts == ()
    assert isinstance(malformed.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" not in malformed.agent_input["messages"][0].content
