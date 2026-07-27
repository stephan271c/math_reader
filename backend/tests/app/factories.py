from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, NamedTuple, cast
from uuid import UUID, uuid4

import pymupdf
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.documents.repositories.artifacts import (
    DocumentArtifactRepository,
    set_artifact_source_hashes,
)
from app.documents.enums import DocumentStatus
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.projects.repository import ProjectsRepository
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.layout.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from tests.alignment_fixtures import alignment_source_fixture


class _Unset:
    pass


_UNSET = _Unset()


def _blank_partial_non_alignment_pdf_bytes() -> bytes:
    document = pymupdf.open()
    try:
        document.new_page(width=360, height=400)
        return document.tobytes()
    finally:
        document.close()


_PARTIAL_NON_ALIGNMENT_OCR_SOURCE_PDF = _blank_partial_non_alignment_pdf_bytes()


class ProjectDocumentScenario(NamedTuple):
    project_id: UUID
    document_id: UUID


class ThreadScenario(NamedTuple):
    project_id: UUID
    thread_id: UUID


def partial_non_alignment_ocr_source_pdf() -> bytes:
    """Blank PDF bytes for tests that only need a partial OCR artifact."""
    return _PARTIAL_NON_ALIGNMENT_OCR_SOURCE_PDF


def default_ocr_source_pdf() -> bytes:
    """Backward-compatible name for partial non-alignment OCR source PDF bytes."""
    return partial_non_alignment_ocr_source_pdf()


def partial_non_alignment_ocr_blocks_json() -> OcrBlocksPayload:
    """OCR blocks with no retained text; not valid selection-alignment input."""
    return [[]]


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
            file_size=1,
            checksum_sha256="0" * 64,
            status=status,
        )
        return UUID(str(document.id))

    async def _update_artifact_in_session(
        self,
        session: AsyncSession,
        document_id: UUID,
        *,
        source_pdf: bytes | None | _Unset = _UNSET,
        annotated_pdf: bytes | None | _Unset = _UNSET,
        ocr_markdown: str | None | _Unset = _UNSET,
        ocr_blocks_json: OcrBlocksPayload | None | _Unset = _UNSET,
        rag_manifest_json: dict[str, Any] | None | _Unset = _UNSET,
    ) -> None:
        artifact = await DocumentArtifactRepository(session).get_or_create_artifact(
            document_id
        )
        if source_pdf is not _UNSET:
            source_pdf_value = cast(bytes | None, source_pdf)
            artifact.source_pdf = source_pdf_value
            document = await DocumentsRepository(session).get_basic(document_id)
            assert document is not None
            if source_pdf_value is not None:
                document.file_size = len(source_pdf_value)
                document.checksum_sha256 = hashlib.sha256(source_pdf_value).hexdigest()
        if annotated_pdf is not _UNSET:
            annotated_pdf_value = cast(bytes | None, annotated_pdf)
            artifact.annotated_pdf = annotated_pdf_value
            artifact.annotated_pdf_sha256 = (
                hashlib.sha256(annotated_pdf_value).hexdigest()
                if annotated_pdf_value is not None
                else None
            )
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
        if (
            artifact.source_pdf is not None
            and artifact.ocr_markdown is not None
            and artifact.ocr_blocks_json is not None
        ):
            artifact.pdf_line_index_json = build_pdf_line_index(
                artifact.source_pdf
            ).to_payload()
            artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
            artifact.pdf_line_index_source_pdf_sha256 = artifact.source_pdf_sha256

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

    async def create_ocr_pending_document(
        self,
        *,
        title: str = "Doc",
        original_filename: str = "doc.pdf",
        source_pdf: bytes | None = b"%PDF-1.4 fake",
        annotated_pdf: bytes | None = b"%PDF-1.4 annotated copy",
    ) -> UUID:
        async with self._session_factory() as session:
            document_id = await self._create_document_in_session(
                session,
                title=title,
                original_filename=original_filename,
                status=DocumentStatus.ocr_pending,
            )
            await self._update_artifact_in_session(
                session,
                document_id,
                source_pdf=source_pdf,
                annotated_pdf=annotated_pdf,
            )
            await session.commit()
            return document_id

    async def create_ocr_ready_document(
        self,
        *,
        title: str = "Doc",
        original_filename: str = "doc.pdf",
        source_pdf: bytes | None = _PARTIAL_NON_ALIGNMENT_OCR_SOURCE_PDF,
        ocr_markdown: str = "# Parsed OCR",
        ocr_blocks_json: OcrBlocksPayload | None = None,
        rag_manifest_json: dict[str, Any] | None | _Unset = _UNSET,
    ) -> UUID:
        """Create OCR-ready state with partial defaults for non-alignment tests."""
        async with self._session_factory() as session:
            document_id = await self._create_document_in_session(
                session,
                title=title,
                original_filename=original_filename,
                status=DocumentStatus.ocr_ready,
            )
            await self._update_artifact_in_session(
                session,
                document_id,
                source_pdf=source_pdf,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=(
                    partial_non_alignment_ocr_blocks_json()
                    if ocr_blocks_json is None
                    else ocr_blocks_json
                ),
                rag_manifest_json=rag_manifest_json,
            )
            await session.commit()
            return document_id

    async def create_alignment_ready_document(
        self,
        *,
        title: str = "Alignment document",
        original_filename: str = "alignment.pdf",
        markdown_text: str = "Mapped markdown.",
        rag_manifest_json: dict[str, Any] | None | _Unset = _UNSET,
    ) -> UUID:
        source_fixture = alignment_source_fixture(markdown_text)
        return await self.create_ocr_ready_document(
            title=title,
            original_filename=original_filename,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
            rag_manifest_json=rag_manifest_json,
        )

    async def create_statement_ready_document(
        self,
        *,
        title: str = "Statement Document",
        original_filename: str = "statements.pdf",
        source_pdf: bytes | None = _PARTIAL_NON_ALIGNMENT_OCR_SOURCE_PDF,
        ocr_markdown: str = "# Parsed OCR",
        ocr_blocks_json: OcrBlocksPayload | None = None,
        resolved_statements: dict[str, Any] | None = None,
    ) -> UUID:
        """Create statement-ready state with partial defaults for non-alignment tests."""
        async with self._session_factory() as session:
            document_id = await self._create_document_in_session(
                session,
                title=title,
                original_filename=original_filename,
                status=DocumentStatus.statements_ready,
            )
            await self._update_artifact_in_session(
                session,
                document_id,
                source_pdf=source_pdf,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=(
                    partial_non_alignment_ocr_blocks_json()
                    if ocr_blocks_json is None
                    else ocr_blocks_json
                ),
            )
            if resolved_statements is not None:
                await StatementIndexRepository(session).replace_for_document(
                    document_id=document_id,
                    app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                        resolved_statements
                    ),
                    ocr_markdown=ocr_markdown,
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
    ) -> ProjectDocumentScenario:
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
            return ProjectDocumentScenario(project_id, document_id)

    async def create_project_with_ocr_document(
        self,
        *,
        title: str = "OCR document",
        original_filename: str = "ocr.pdf",
        source_pdf: bytes | None = _PARTIAL_NON_ALIGNMENT_OCR_SOURCE_PDF,
        ocr_markdown: str = "line 1\nline 2\nline 3\nline 4\n",
        ocr_blocks_json: OcrBlocksPayload | None = None,
    ) -> ProjectDocumentScenario:
        """Create a project OCR document with partial defaults unless overridden."""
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
                source_pdf=source_pdf,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=(
                    partial_non_alignment_ocr_blocks_json()
                    if ocr_blocks_json is None
                    else ocr_blocks_json
                ),
            )
            await session.commit()
            return ProjectDocumentScenario(project_id, document_id)

    async def create_project_with_alignment_ready_document(
        self,
        *,
        title: str = "Alignment document",
        original_filename: str = "alignment.pdf",
        markdown_text: str = "Mapped markdown.",
    ) -> ProjectDocumentScenario:
        source_fixture = alignment_source_fixture(markdown_text)
        return await self.create_project_with_ocr_document(
            title=title,
            original_filename=original_filename,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
        )

    async def add_project_document(
        self,
        project_id: UUID,
        *,
        title: str = "Added document",
        status: DocumentStatus = DocumentStatus.ocr_ready,
        with_ocr: bool = True,
        source_pdf: bytes | None = _PARTIAL_NON_ALIGNMENT_OCR_SOURCE_PDF,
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
                    source_pdf=source_pdf,
                    ocr_markdown=f"OCR text for {title}",
                    ocr_blocks_json=partial_non_alignment_ocr_blocks_json(),
                )
            await ProjectsRepository(session).add_documents(project_id, [document_id])
            await session.commit()
            return document_id

    async def add_artifact(
        self,
        document_id: UUID,
        *,
        source_pdf: bytes | None | _Unset = _UNSET,
        annotated_pdf: bytes | None | _Unset = _UNSET,
        ocr_markdown: str | None | _Unset = _UNSET,
        ocr_blocks_json: OcrBlocksPayload | None | _Unset = _UNSET,
        rag_manifest_json: dict[str, Any] | None | _Unset = _UNSET,
    ) -> None:
        async with self._session_factory() as session:
            await self._update_artifact_in_session(
                session,
                document_id,
                source_pdf=source_pdf,
                annotated_pdf=annotated_pdf,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=ocr_blocks_json,
                rag_manifest_json=rag_manifest_json,
            )
            await session.commit()

    async def _extraction_config_record(
        self,
        *,
        document_id: UUID,
        source: Literal["request", "environment"],
        stored_api_key: str | None,
        model: str = "request-model",
        provider: str = "openrouter",
        base_url: str = "https://request.test/v1",
        chunk_limit: int = 10000,
        reasoning_effort: str | None = None,
        expires_at: datetime | None = None,
        consumed_at: datetime | None = None,
    ) -> UUID:
        if expires_at is None:
            expires_at = datetime.now(UTC) + timedelta(hours=1)
        async with self._session_factory() as session:
            record = ExtractionPipelineConfigRecord(
                document_id=document_id,
                source=source,
                api_key=stored_api_key,
                model=model,
                provider=provider,
                base_url=base_url,
                chunk_limit=chunk_limit,
                reasoning_effort=reasoning_effort,
                expires_at=expires_at,
                consumed_at=consumed_at,
            )
            session.add(record)
            await session.commit()
            return UUID(str(record.id))

    async def request_extraction_config_record(
        self,
        *,
        document_id: UUID,
        api_key: str = "request-key",
        model: str = "request-model",
        provider: str = "openrouter",
        base_url: str = "https://request.test/v1",
        chunk_limit: int = 10000,
        reasoning_effort: str | None = None,
        expires_at: datetime | None = None,
        consumed_at: datetime | None = None,
    ) -> UUID:
        return await self._extraction_config_record(
            document_id=document_id,
            source="request",
            stored_api_key=api_key,
            model=model,
            provider=provider,
            base_url=base_url,
            chunk_limit=chunk_limit,
            reasoning_effort=reasoning_effort,
            expires_at=expires_at,
            consumed_at=consumed_at,
        )

    async def env_backed_extraction_config_record(
        self,
        *,
        document_id: UUID,
        api_key: str = "environment-key-not-stored",
        model: str = "env-model",
        provider: str = "openrouter",
        base_url: str = "https://env.test/v1",
        chunk_limit: int = 10000,
        reasoning_effort: str | None = None,
        expires_at: datetime | None = None,
        consumed_at: datetime | None = None,
    ) -> UUID:
        del api_key
        return await self._extraction_config_record(
            document_id=document_id,
            source="environment",
            stored_api_key=None,
            model=model,
            provider=provider,
            base_url=base_url,
            chunk_limit=chunk_limit,
            reasoning_effort=reasoning_effort,
            expires_at=expires_at,
            consumed_at=consumed_at,
        )

    async def expired_extraction_config_record(
        self,
        *,
        document_id: UUID,
        api_key: str = "expired-key",
        model: str = "expired-model",
        provider: str = "openrouter",
        base_url: str = "https://expired.test/v1",
        chunk_limit: int = 10000,
        reasoning_effort: str | None = None,
    ) -> UUID:
        return await self.request_extraction_config_record(
            document_id=document_id,
            api_key=api_key,
            model=model,
            provider=provider,
            base_url=base_url,
            chunk_limit=chunk_limit,
            reasoning_effort=reasoning_effort,
            expires_at=datetime.now(UTC) - timedelta(hours=1),
        )

    async def consumed_extraction_config_record(
        self,
        *,
        document_id: UUID,
        api_key: str = "consumed-key",
        model: str = "consumed-model",
        provider: str = "openrouter",
        base_url: str = "https://consumed.test/v1",
        chunk_limit: int = 10000,
        reasoning_effort: str | None = None,
        consumed_at: datetime | None = None,
    ) -> UUID:
        return await self.request_extraction_config_record(
            document_id=document_id,
            api_key=api_key,
            model=model,
            provider=provider,
            base_url=base_url,
            chunk_limit=chunk_limit,
            reasoning_effort=reasoning_effort,
            consumed_at=consumed_at or datetime.now(UTC),
        )

    @staticmethod
    def database_extraction_config_reference(config_id: UUID) -> dict[str, str]:
        return ExtractionConfigReference.database(config_id).to_task_arg()

    async def mark_ocr_ready(
        self,
        document_id: UUID,
        *,
        title: str | None = None,
        source_pdf: bytes | None | _Unset = _PARTIAL_NON_ALIGNMENT_OCR_SOURCE_PDF,
        ocr_markdown: str = "OCR text after baseline",
        ocr_blocks_json: OcrBlocksPayload | None = None,
    ) -> None:
        """Mark OCR-ready with partial defaults for non-alignment tests."""
        async with self._session_factory() as session:
            document = await DocumentsRepository(session).get_basic(document_id)
            assert document is not None
            if title is not None:
                document.title = title
            document.status = DocumentStatus.ocr_ready
            artifact = await DocumentArtifactRepository(session).get_or_create_artifact(
                document_id
            )
            if source_pdf is not _UNSET:
                source_pdf_value = cast(bytes | None, source_pdf)
                artifact.source_pdf = source_pdf_value
                if source_pdf_value is not None:
                    document.file_size = len(source_pdf_value)
                    document.checksum_sha256 = hashlib.sha256(
                        source_pdf_value
                    ).hexdigest()
            artifact.ocr_markdown = ocr_markdown
            artifact.ocr_blocks_json = (
                partial_non_alignment_ocr_blocks_json()
                if ocr_blocks_json is None
                else ocr_blocks_json
            )
            set_artifact_source_hashes(artifact)
            if artifact.source_pdf is not None:
                artifact.pdf_line_index_json = build_pdf_line_index(
                    artifact.source_pdf
                ).to_payload()
                artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
                artifact.pdf_line_index_source_pdf_sha256 = artifact.source_pdf_sha256
            await session.commit()

    async def mark_alignment_ready(
        self,
        document_id: UUID,
        *,
        title: str | None = None,
        markdown_text: str = "Mapped markdown.",
    ) -> None:
        source_fixture = alignment_source_fixture(markdown_text)
        await self.mark_ocr_ready(
            document_id,
            title=title,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
        )

    async def create_thread(
        self,
        *,
        project_id: UUID | None = None,
        title: str = "New chat",
    ) -> ThreadScenario:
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
            return ThreadScenario(project_id, UUID(str(thread.id)))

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
                        turn_context_json=(
                            {
                                "version": 1,
                                "frozen_model_context": "",
                                "selections": (
                                    ((metadata_by_index or {}).get(index) or {}).get(
                                        "selections", []
                                    )
                                ),
                                "project_documents_added": [],
                                "project_documents_changed": [],
                                "mentioned_statements": None,
                                "emitted_reading_position": None,
                                "last_announced_reading_position": None,
                            }
                            if role == ChatMessageRole.human
                            else None
                        ),
                        turn_id=turn_id,
                        created_at=base_time + timedelta(seconds=index),
                        updated_at=base_time + timedelta(seconds=index),
                    )
                )
            await session.commit()
        return message_ids
