from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.documents.artifact_repository import (
    DocumentArtifactRepository,
    set_artifact_source_hashes,
)
from app.documents.enums import DocumentStatus
from app.documents.repository import DocumentsRepository
from app.projects.repository import ProjectsRepository
from doc_processing.layout.bbox_index import OcrBlocksPayload


class _Unset:
    pass


_UNSET = _Unset()


class AppTestFactory:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def _create_document_in_session(
        self,
        session: AsyncSession,
        *,
        title: str,
        original_filename: str,
        status: DocumentStatus,
    ) -> UUID:
        document = await DocumentsRepository(session).create_document(
            title=title,
            original_filename=original_filename,
            content_type="application/pdf",
            file_size=1,
            checksum_sha256=uuid4().hex,
            status=status,
        )
        return UUID(str(document.id))

    async def _update_artifact_in_session(
        self,
        session: AsyncSession,
        document_id: UUID,
        *,
        source_pdf: bytes | None | _Unset = _UNSET,
        ocr_markdown: str | None | _Unset = _UNSET,
        ocr_blocks_json: OcrBlocksPayload | None | _Unset = _UNSET,
        rag_manifest_json: dict[str, Any] | None | _Unset = _UNSET,
    ) -> None:
        artifact = await DocumentArtifactRepository(session).get_or_create_artifact(
            document_id
        )
        if source_pdf is not _UNSET:
            artifact.source_pdf = cast(bytes | None, source_pdf)
        if ocr_markdown is not _UNSET:
            artifact.ocr_markdown = cast(str | None, ocr_markdown)
        if ocr_blocks_json is not _UNSET:
            artifact.ocr_blocks_json = cast(OcrBlocksPayload | None, ocr_blocks_json)
        if rag_manifest_json is not _UNSET:
            artifact.rag_manifest_json = cast(
                dict[str, Any] | None,
                rag_manifest_json,
            )
        set_artifact_source_hashes(artifact)

    async def create_project(self, *, name: str | None = None) -> UUID:
        async with self._session_factory() as session:
            project = await ProjectsRepository(session).create(
                name=name or f"Project {uuid4()}"
            )
            await session.commit()
            return UUID(str(project.id))

    async def create_document(
        self,
        *,
        title: str = "Scoped document",
        original_filename: str | None = None,
        status: DocumentStatus = DocumentStatus.uploaded,
    ) -> UUID:
        async with self._session_factory() as session:
            document_id = await self._create_document_in_session(
                session,
                title=title,
                original_filename=original_filename or f"{title}.pdf",
                status=status,
            )
            await session.commit()
            return document_id

    async def link_document(self, project_id: UUID, document_id: UUID) -> None:
        async with self._session_factory() as session:
            await ProjectsRepository(session).add_documents(project_id, [document_id])
            await session.commit()

    async def create_project_with_document(
        self,
        *,
        title: str = "Scoped document",
        original_filename: str = "scoped.pdf",
        status: DocumentStatus = DocumentStatus.uploaded,
    ) -> tuple[UUID, UUID]:
        async with self._session_factory() as session:
            project = await ProjectsRepository(session).create(
                name=f"Project {uuid4()}"
            )
            project_id = UUID(str(project.id))
            document_id = await self._create_document_in_session(
                session,
                title=title,
                original_filename=original_filename,
                status=status,
            )
            await ProjectsRepository(session).add_documents(project_id, [document_id])
            await session.commit()
            return project_id, document_id

    async def create_project_with_ocr_document(
        self,
        *,
        title: str = "OCR document",
        original_filename: str = "ocr.pdf",
        ocr_markdown: str = "line 1\nline 2\nline 3\nline 4\n",
        ocr_blocks_json: OcrBlocksPayload | None = None,
    ) -> tuple[UUID, UUID]:
        async with self._session_factory() as session:
            project = await ProjectsRepository(session).create(
                name=f"Project {uuid4()}"
            )
            project_id = UUID(str(project.id))
            document_id = await self._create_document_in_session(
                session,
                title=title,
                original_filename=original_filename,
                status=DocumentStatus.ocr_ready,
            )
            await ProjectsRepository(session).add_documents(project_id, [document_id])
            await self._update_artifact_in_session(
                session,
                document_id,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=[] if ocr_blocks_json is None else ocr_blocks_json,
            )
            await session.commit()
            return project_id, document_id

    async def add_project_document(
        self,
        project_id: UUID,
        *,
        title: str = "Added document",
        status: DocumentStatus = DocumentStatus.ocr_ready,
        with_ocr: bool = True,
    ) -> UUID:
        async with self._session_factory() as session:
            document_id = await self._create_document_in_session(
                session,
                title=title,
                original_filename=f"{title}.pdf",
                status=status,
            )
            if with_ocr:
                await self._update_artifact_in_session(
                    session,
                    document_id,
                    ocr_markdown=f"OCR text for {title}",
                    ocr_blocks_json=[],
                )
            await ProjectsRepository(session).add_documents(project_id, [document_id])
            await session.commit()
            return document_id

    async def add_artifact(
        self,
        document_id: UUID,
        *,
        source_pdf: bytes | None | _Unset = _UNSET,
        ocr_markdown: str | None | _Unset = _UNSET,
        ocr_blocks_json: OcrBlocksPayload | None | _Unset = _UNSET,
        rag_manifest_json: dict[str, Any] | None | _Unset = _UNSET,
    ) -> None:
        async with self._session_factory() as session:
            await self._update_artifact_in_session(
                session,
                document_id,
                source_pdf=source_pdf,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=ocr_blocks_json,
                rag_manifest_json=rag_manifest_json,
            )
            await session.commit()

    async def mark_ocr_ready(
        self,
        document_id: UUID,
        *,
        title: str | None = None,
        ocr_markdown: str = "OCR text after baseline",
        ocr_blocks_json: OcrBlocksPayload | None = None,
    ) -> None:
        async with self._session_factory() as session:
            document = await DocumentsRepository(session).get_basic(document_id)
            assert document is not None
            if title is not None:
                document.title = title
            document.status = DocumentStatus.ocr_ready
            artifact = await DocumentArtifactRepository(session).get_or_create_artifact(
                document_id
            )
            artifact.ocr_markdown = ocr_markdown
            artifact.ocr_blocks_json = (
                [] if ocr_blocks_json is None else ocr_blocks_json
            )
            set_artifact_source_hashes(artifact)
            await session.commit()

    async def create_thread(
        self,
        *,
        project_id: UUID | None = None,
        title: str = "New chat",
    ) -> tuple[UUID, UUID]:
        async with self._session_factory() as session:
            if project_id is None:
                project = await ProjectsRepository(session).create(
                    name=f"Project {uuid4()}"
                )
                project_id = UUID(str(project.id))
            thread = await ChatRepository(session).create_thread(
                project_id=project_id,
                title=title,
            )
            await session.commit()
            return project_id, UUID(str(thread.id))

    async def seed_messages(
        self,
        thread_id: UUID,
        messages: list[tuple[ChatMessageRole, str]],
        *,
        metadata_by_index: dict[int, dict[str, Any] | None] | None = None,
        with_turn_ids: bool = True,
    ) -> list[UUID]:
        base_time = datetime(2026, 1, 1, tzinfo=UTC)
        message_ids: list[UUID] = []
        current_turn_id: UUID | None = None
        async with self._session_factory() as session:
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
