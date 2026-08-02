"""Prepare extraction config references before queue dispatch.

Database handoff rows and Celery enqueue cannot share one transaction, so this
module owns the compensating cleanup for rows created during a failed dispatch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.document_pipeline.gateway import ExtractionPhasePublisher
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.models import Document
from app.document_pipeline.publication import EnqueuedPipelineTask
from app.ingestion.extraction_config_handoff import (
    DatabaseExtractionConfigReference,
    ExtractionConfigHandoffPlan,
    ExtractionTaskReference,
)
from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
from app.ingestion.schemas import ResolvedExtractionPipelineConfig


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PreparedExtractionConfigReference:
    """Task argument plus any database row created for this dispatch attempt."""

    task_arg: ExtractionTaskReference | None
    newly_created_config_id: UUID | None = None


class ExtractionConfigHandoffDispatcher:
    """Create extraction config handoff references and enqueue pipeline tasks."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
        publisher: ExtractionPhasePublisher,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.publisher = publisher

    async def dispatch_ocr(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None,
        expected_pipeline_generation_id: UUID | None = None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        generation_id = await self._resolve_generation(
            document_id, expected_pipeline_generation_id
        )
        reference = await self.prepare_reference(
            document_id,
            extraction_config=extraction_config,
            expected_pipeline_generation_id=generation_id,
        )
        try:
            # The handoff row commit and Celery dispatch are intentionally
            # non-atomic. If dispatch fails after commit, delete the new row
            # best-effort and re-raise the original dispatch failure.
            return await self.publisher.dispatch_ocr(
                document_id,
                reference.task_arg,
                expected_pipeline_generation_id=generation_id,
                parent_request_id=parent_request_id,
            )
        except Exception:
            await self.cleanup_new_reference(reference)
            raise

    async def dispatch_statements(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig,
        force_refresh: bool,
        expected_pipeline_generation_id: UUID | None = None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        generation_id = await self._resolve_generation(
            document_id, expected_pipeline_generation_id
        )
        reference = await self.prepare_reference(
            document_id,
            extraction_config=extraction_config,
            expected_pipeline_generation_id=generation_id,
        )
        if reference.task_arg is None:
            raise ValueError("Statement extraction requires extraction settings.")
        try:
            # The handoff row commit and Celery dispatch are intentionally
            # non-atomic. If dispatch fails after commit, delete the new row
            # best-effort and re-raise the original dispatch failure.
            return await self.publisher.dispatch_statements(
                document_id,
                reference.task_arg,
                force_refresh=force_refresh,
                expected_pipeline_generation_id=generation_id,
                parent_request_id=parent_request_id,
            )
        except Exception:
            await self.cleanup_new_reference(reference)
            raise

    async def prepare_reference(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None,
        expected_pipeline_generation_id: UUID | None = None,
    ) -> PreparedExtractionConfigReference:
        if extraction_config is None:
            return PreparedExtractionConfigReference(task_arg=None)
        plan = ExtractionConfigHandoffPlan.from_resolved_config(extraction_config)
        if not plan.requires_database_handoff:
            return PreparedExtractionConfigReference(
                task_arg=plan.environment_reference()
            )

        expires_at = datetime.now(UTC) + timedelta(
            hours=self.settings.extraction_pipeline_config_retention_hours
        )
        record_id = await self._create_extraction_config_handoff(
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            plan=plan,
            expires_at=expires_at,
        )
        return PreparedExtractionConfigReference(
            task_arg=DatabaseExtractionConfigReference(record_id),
            newly_created_config_id=record_id,
        )

    async def cleanup_new_reference(
        self,
        reference: PreparedExtractionConfigReference,
    ) -> None:
        """Best-effort compensation for a row created before enqueue failed."""

        if reference.newly_created_config_id is None:
            return
        try:
            async with self.session_factory() as session:
                async with session.begin():
                    await ExtractionPipelineConfigRepository(session).delete_config(
                        config_id=reference.newly_created_config_id
                    )
        except Exception:
            logger.warning(
                "Failed to delete extraction config %s after dispatch failure.",
                reference.newly_created_config_id,
                exc_info=True,
            )

    async def _create_extraction_config_handoff(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID | None,
        plan: ExtractionConfigHandoffPlan,
        expires_at: datetime,
    ) -> UUID:
        async with self.session_factory() as session:
            async with session.begin():
                if expected_pipeline_generation_id is not None:
                    await DocumentPipelineStateService(
                        session
                    ).require_current_generation(
                        document_id=document_id,
                        expected_pipeline_generation_id=(
                            expected_pipeline_generation_id
                        ),
                        lock=True,
                    )
                record = await ExtractionPipelineConfigRepository(session).create(
                    document_id=document_id,
                    plan=plan,
                    expires_at=expires_at,
                )
                return record.id

    async def _resolve_generation(
        self,
        document_id: UUID,
        expected_pipeline_generation_id: UUID | None,
    ) -> UUID:
        if expected_pipeline_generation_id is not None:
            return expected_pipeline_generation_id
        async with self.session_factory() as session:
            generation_id = await session.scalar(
                select(Document.pipeline_generation_id).where(
                    Document.id == document_id
                )
            )
        if generation_id is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )
        return generation_id
