"""One bounded retry of existing metadata work when the document worker starts."""

from datetime import datetime
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.documents.models import Document, DocumentArtifact, DocumentSearchMetadata
from app.ingestion.document_metadata import metadata_retry_reference

logger = logging.getLogger(__name__)
METADATA_STARTUP_RETRY_LIMIT = 50


async def retry_document_metadata_on_startup(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    publisher: CeleryDocumentPipelinePublisher,
    started_at: datetime,
) -> None:
    """Reuse captured routes; never backfill the corpus or retry in a loop."""
    async with session_factory() as session:
        document_ids = list(
            await session.scalars(
                select(Document.id)
                .join(DocumentArtifact, DocumentArtifact.document_id == Document.id)
                .join(
                    DocumentSearchMetadata,
                    DocumentSearchMetadata.document_id == Document.id,
                )
                .where(
                    DocumentSearchMetadata.status.in_(("pending", "running", "failed")),
                    DocumentSearchMetadata.updated_at < started_at,
                    DocumentSearchMetadata.source_generation_id
                    == Document.pipeline_generation_id,
                    DocumentSearchMetadata.source_revision
                    == DocumentArtifact.ocr_revision,
                    DocumentArtifact.ocr_markdown.is_not(None),
                    DocumentArtifact.ocr_markdown != "",
                )
                .order_by(DocumentSearchMetadata.updated_at, Document.id)
                .limit(METADATA_STARTUP_RETRY_LIMIT)
            )
        )
    for document_id in document_ids:
        try:
            async with session_factory() as session:
                generation_id, reference = await metadata_retry_reference(
                    session, document_id
                )
            await publisher.dispatch_metadata(
                document_id,
                reference,
                expected_generation_id=generation_id,
                parent_request_id=None,
                restart_before=started_at,
            )
        except Exception as exc:
            # Optional enrichment cannot stop other documents from being queued.
            logger.warning(
                "Metadata startup retry failed for document %s (%s).",
                document_id,
                type(exc).__name__,
            )
