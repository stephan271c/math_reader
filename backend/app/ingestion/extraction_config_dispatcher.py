from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigReferencePayload,
)
from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
from app.ingestion.maintenance import best_effort_prune_expired_extraction_configs
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.observability.pipeline import EnqueuedPipelineTask


logger = logging.getLogger(__name__)


OcrDispatch = Callable[
    [UUID, ExtractionConfigReferencePayload | None, str | None],
    EnqueuedPipelineTask,
]
StatementDispatch = Callable[
    [UUID, ExtractionConfigReferencePayload, bool, str | None],
    EnqueuedPipelineTask,
]


@dataclass(frozen=True, slots=True)
class PreparedExtractionConfigReference:
    task_arg: ExtractionConfigReferencePayload | None
    newly_created_config_id: UUID | None = None


class ExtractionConfigHandoffDispatcher:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings | None = None,
        ocr_dispatch: OcrDispatch | None = None,
        statement_dispatch: StatementDispatch | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings or get_settings()
        self._ocr_dispatch = ocr_dispatch or _enqueue_document_ocr
        self._statement_dispatch = statement_dispatch or _enqueue_document_statements

    async def dispatch_ocr(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        reference = await self.prepare_reference(
            document_id,
            extraction_config=extraction_config,
        )
        try:
            # The handoff row commit and Celery dispatch are intentionally
            # non-atomic. If dispatch fails after commit, delete the new row
            # best-effort and re-raise the original dispatch failure.
            return await asyncio.to_thread(
                self._ocr_dispatch,
                document_id,
                reference.task_arg,
                parent_request_id,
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
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        reference = await self.prepare_reference(
            document_id,
            extraction_config=extraction_config,
        )
        if reference.task_arg is None:
            raise ValueError("Statement extraction requires extraction settings.")
        try:
            # The handoff row commit and Celery dispatch are intentionally
            # non-atomic. If dispatch fails after commit, delete the new row
            # best-effort and re-raise the original dispatch failure.
            return await asyncio.to_thread(
                self._statement_dispatch,
                document_id,
                reference.task_arg,
                force_refresh,
                parent_request_id,
            )
        except Exception:
            await self.cleanup_new_reference(reference)
            raise

    async def prepare_reference(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None,
    ) -> PreparedExtractionConfigReference:
        if extraction_config is None:
            return PreparedExtractionConfigReference(task_arg=None)
        if extraction_config.handoff == "environment":
            return PreparedExtractionConfigReference(
                task_arg=ExtractionConfigReference.environment().to_task_arg()
            )

        expires_at = datetime.now(UTC) + timedelta(
            hours=self.settings.extraction_pipeline_config_retention_hours
        )
        record_id = await self._create_extraction_config_handoff(
            document_id=document_id,
            config=extraction_config,
            expires_at=expires_at,
        )
        await best_effort_prune_expired_extraction_configs(
            self.session_factory,
            now=datetime.now(UTC),
        )
        return PreparedExtractionConfigReference(
            task_arg=ExtractionConfigReference.database(record_id).to_task_arg(),
            newly_created_config_id=record_id,
        )

    async def cleanup_new_reference(
        self,
        reference: PreparedExtractionConfigReference,
    ) -> None:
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
        config: ResolvedExtractionPipelineConfig,
        expires_at: datetime,
    ) -> UUID:
        async with self.session_factory() as session:
            async with session.begin():
                record = await ExtractionPipelineConfigRepository(session).create(
                    document_id=document_id,
                    config=config,
                    expires_at=expires_at,
                )
                return _uuid_from_orm_value(record.id)


def _enqueue_document_ocr(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None,
    parent_request_id: str | None,
) -> EnqueuedPipelineTask:
    from app.document_pipeline.dispatch import enqueue_document_ocr

    return enqueue_document_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id=parent_request_id,
    )


def _enqueue_document_statements(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload,
    force_refresh: bool,
    parent_request_id: str | None,
) -> EnqueuedPipelineTask:
    from app.document_pipeline.dispatch import enqueue_document_statements

    return enqueue_document_statements(
        document_id,
        extraction_config_reference,
        force_refresh=force_refresh,
        parent_request_id=parent_request_id,
    )


def _uuid_from_orm_value(value: object) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))
