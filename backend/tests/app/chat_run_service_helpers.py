from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.documents.alignment import AlignmentIndexService
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.projects.models import Project, ProjectDocument
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_SHARD_VERSION,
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
