"""Independent metadata admission and source/attempt-fenced worker publication."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.documents.exceptions import (
    DocumentMetadataRetryNotAllowedError,
    DocumentNotFoundError,
)
from app.documents.models import Document, DocumentArtifact, DocumentSearchMetadata
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigResolver,
    admit_statement_extraction_reference,
)
from app.observability.contracts import CorrelationSnapshot
from app.ingestion.statement_observability import StatementLlmUsageRecorder
from doc_processing.extraction.contracts import ExtractionConfig
from doc_processing.extraction.document_metadata import (
    extract_document_metadata,
    first_metadata_chunk,
    METADATA_PROMPT_VERSION,
)


def metadata_lease_active(metadata: DocumentSearchMetadata) -> bool:
    expires = metadata.lease_expires_at
    if expires is not None and expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    return (
        metadata.status in {"pending", "running"}
        and expires is not None
        and expires > datetime.now(UTC)
    )


async def metadata_retry_reference(
    session: AsyncSession,
    document_id: UUID,
) -> tuple[UUID, ExtractionConfigReference]:
    document = await session.get(Document, document_id)
    if document is None:
        raise DocumentNotFoundError(details={"document_id": str(document_id)})
    artifact = await session.get(DocumentArtifact, document_id)
    if artifact is None or not artifact.ocr_markdown:
        raise DocumentMetadataRetryNotAllowedError(
            details={"document_id": str(document_id)}
        )
    metadata = await session.get(DocumentSearchMetadata, document_id)
    reference = (
        metadata.provenance.get("extraction_config_reference")
        if metadata is not None
        else None
    ) or document.statement_extraction_config_reference_json
    if reference is None:
        raise DocumentMetadataRetryNotAllowedError(
            details={"document_id": str(document_id)}
        )
    try:
        admitted = admit_statement_extraction_reference(reference)
    except (TypeError, ValueError) as exc:
        raise DocumentMetadataRetryNotAllowedError(
            details={"document_id": str(document_id)}
        ) from exc
    return document.pipeline_generation_id, admitted


class DocumentMetadataService:
    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], *, settings: Settings
    ):
        self.session_factory = session_factory
        self.settings = settings

    async def admit(
        self,
        document_id: UUID,
        reference: ExtractionConfigReference,
        *,
        expected_generation_id: UUID,
        regenerate: bool = False,
        restart_before: datetime | None = None,
    ) -> UUID | None:
        """Reserve before publication; only startup may replace pre-start ownership."""
        async with self.session_factory() as session:
            document = await session.scalar(
                select(Document).where(Document.id == document_id).with_for_update()
            )
            if (
                document is None
                or document.pipeline_generation_id != expected_generation_id
            ):
                return None
            artifact = await session.get(DocumentArtifact, document_id)
            if artifact is None or not artifact.ocr_markdown:
                return None
            metadata = await session.get(DocumentSearchMetadata, document_id)
            # One worker-startup pass may replace abandoned ownership, but must
            # not restart work admitted or completed since that worker started.
            if restart_before is not None and (
                metadata is None
                or metadata.updated_at >= restart_before
                or metadata.status == "succeeded"
                or metadata.source_generation_id != expected_generation_id
                or metadata.source_revision != artifact.ocr_revision
            ):
                return None
            if metadata is not None:
                current = (
                    metadata.source_generation_id == expected_generation_id
                    and metadata.source_revision == artifact.ocr_revision
                )
                if current and (
                    (restart_before is None and metadata_lease_active(metadata))
                    or (metadata.status == "succeeded" and not regenerate)
                ):
                    return None
            else:
                metadata = DocumentSearchMetadata(document_id=document_id)
                session.add(metadata)
            attempt_id = uuid4()
            metadata.source_revision = artifact.ocr_revision
            metadata.source_generation_id = expected_generation_id
            metadata.attempt_id = attempt_id
            metadata.status = "pending"
            metadata.lease_expires_at = datetime.now(UTC) + timedelta(
                seconds=self.settings.statement_task_time_limit_seconds + 300
            )
            metadata.extracted_title = None
            metadata.key_terms = []
            metadata.concepts = []
            metadata.error = None
            metadata.provenance = {
                "extraction_config_reference": reference.to_task_arg()
            }
            metadata.updated_at = datetime.now(UTC)
            await session.commit()
            return attempt_id

    async def fail(self, document_id: UUID, *, attempt_id: UUID, error: str) -> bool:
        async with self.session_factory() as session:
            document = await session.scalar(
                select(Document).where(Document.id == document_id).with_for_update()
            )
            metadata = await session.get(DocumentSearchMetadata, document_id)
            artifact = await session.get(DocumentArtifact, document_id)
            if (
                document is None
                or metadata is None
                or artifact is None
                or metadata.attempt_id != attempt_id
                or metadata.source_generation_id != document.pipeline_generation_id
                or metadata.source_revision != artifact.ocr_revision
                or metadata.status not in {"pending", "running"}
            ):
                return False
            metadata.status = "failed"
            metadata.error = error[:255]
            metadata.lease_expires_at = None
            metadata.updated_at = datetime.now(UTC)
            await session.commit()
            return True

    async def run(
        self,
        document_id: UUID,
        reference: ExtractionConfigReference,
        *,
        expected_generation_id: UUID,
        attempt_id: UUID,
        correlation: CorrelationSnapshot | None = None,
    ) -> bool:
        async with self.session_factory() as session:
            document = await session.scalar(
                select(Document).where(Document.id == document_id).with_for_update()
            )
            metadata = await session.get(DocumentSearchMetadata, document_id)
            artifact = await session.get(DocumentArtifact, document_id)
            if (
                document is None
                or document.pipeline_generation_id != expected_generation_id
                or metadata is None
                or artifact is None
                or not artifact.ocr_markdown
                or metadata.attempt_id != attempt_id
                or metadata.status != "pending"
                or metadata.source_generation_id != expected_generation_id
                or metadata.source_revision != artifact.ocr_revision
            ):
                return False
            if (
                metadata.provenance["extraction_config_reference"]
                != reference.to_task_arg()
            ):
                return False
            markdown = artifact.ocr_markdown
            source_revision = artifact.ocr_revision
            metadata.status = "running"
            metadata.lease_expires_at = datetime.now(UTC) + timedelta(
                seconds=self.settings.statement_task_time_limit_seconds + 60
            )
            metadata.updated_at = datetime.now(UTC)
            await session.commit()
        try:
            resolved = await ExtractionConfigResolver(
                self.session_factory, settings=self.settings
            ).resolve_task_reference(reference.to_task_arg(), document_id=document_id)
            chunk = first_metadata_chunk(markdown, chunk_limit=reference.chunk_limit)
            config = ExtractionConfig(
                provider="llm",
                api_key=resolved.api_key,
                base_url=resolved.base_url,
                custom_llm_provider=resolved.provider,
                model=resolved.model,
                api_protocol=resolved.api_protocol,
                adapter_family=resolved.adapter_family,
                timeout_seconds=self.settings.llm_timeout_seconds,
                retries_after_initial=self.settings.llm_retries_after_initial,
                reasoning_effort=resolved.reasoning_effort,
                reasoning_control_kind=resolved.reasoning_control_kind,
                thinking_enabled=self.settings.llm_thinking_enabled,
                concurrency=resolved.concurrency,
            )
            output = await extract_document_metadata(
                chunk,
                config=config,
                usage_observer=StatementLlmUsageRecorder(
                    document_id=document_id,
                    operation="document_metadata",
                    correlation=correlation,
                    pipeline_phase="document_metadata",
                ),
            )
            async with self.session_factory() as session:
                document = await session.scalar(
                    select(Document).where(Document.id == document_id).with_for_update()
                )
                metadata = await session.get(DocumentSearchMetadata, document_id)
                artifact = await session.get(DocumentArtifact, document_id)
                if (
                    document is None
                    or document.pipeline_generation_id != expected_generation_id
                    or metadata is None
                    or artifact is None
                    or metadata.attempt_id != attempt_id
                    or metadata.status != "running"
                    or artifact.ocr_revision != source_revision
                    or metadata.source_generation_id != expected_generation_id
                ):
                    return False
                metadata.extracted_title = output.title
                metadata.key_terms = output.key_terms
                metadata.concepts = output.concepts
                metadata.provenance = {
                    "extraction_config_reference": reference.to_task_arg(),
                    "first_chunk_start": chunk.start,
                    "first_chunk_end": chunk.end,
                    "prompt_version": METADATA_PROMPT_VERSION,
                }
                metadata.status = "succeeded"
                metadata.error = None
                metadata.lease_expires_at = None
                metadata.updated_at = datetime.now(UTC)
                if document.title_origin in {"filename", "generated"}:
                    document.title = output.title or document.original_filename
                await session.commit()
                return True
        except Exception as exc:
            await self.fail(
                document_id, attempt_id=attempt_id, error=type(exc).__name__
            )
            raise


async def invalidate_document_metadata(
    session: AsyncSession, document: Document
) -> None:
    """Keep the captured config for explicit repair but remove obsolete lexical data."""
    metadata = await session.get(DocumentSearchMetadata, document.id)
    if metadata is None:
        return
    if document.title_origin in {"filename", "generated"}:
        document.title = document.original_filename
    metadata.status = "pending"
    metadata.attempt_id = None
    metadata.lease_expires_at = None
    metadata.extracted_title = None
    metadata.key_terms = []
    metadata.concepts = []
    metadata.error = None
    metadata.updated_at = datetime.now(UTC)
