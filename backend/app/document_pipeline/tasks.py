"""Celery task entry points and direct-call helpers for document pipeline work.

Celery wrappers own lifecycle correlation. The process_* helpers own
document-status transitions and failure marking around service boundaries.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timedelta
import logging
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import (
    celery_app,
    embedding_runtime,
    host_tool_process_state,
)
from app.core.config import Settings, get_settings
from app.db.session import task_session_factory_context
from app.document_pipeline.flow import DocumentPipelineFlow, PipelinePhase
from app.document_pipeline.composition import build_celery_document_pipeline_publisher
from app.document_pipeline.publication import RAG_RUN_TOKEN_HEADER
from app.document_pipeline.publication import PIPELINE_GENERATION_ID_HEADER
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    StatementPublicationStateStaleError,
    StatementPublicationSourceStaleError,
    StatementExtractionOwnershipLostError,
)
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_METADATA_TASK_NAME,
    DOCUMENT_METADATA_STARTUP_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReferencePayload,
    ExtractionConfigResolver,
)
from app.host_tools.tex_execution import build_boot_tex_execution_backend
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.ingestion.statements import StatementExtractionService
from app.llm_request_admission import RedisRequestAdmission
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import (
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
from app.rag.config import app_rag_chunking_config
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.rag.embeddings import EmbeddingRuntime
from app.rag.indexing import RAGIndexingService
from app.rag.ownership import (
    RAGExecutionFence,
    RAGOwnershipLostError,
    RAGWorkRepository,
)
from app.rag.repository import (
    RAGIndexingCheckpointMismatchError,
    RAGIndexingSourceStaleError,
)
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig as StatementPipelineContractConfig,
)
from doc_processing.tex_source.compiler_execution import TexExecutionBackend


settings = get_settings()
logger = logging.getLogger(__name__)

STATEMENT_TASK_LEASE_SECONDS = 90
STATEMENT_TASK_HEARTBEAT_SECONDS = 20


def _build_document_pipeline_flow(
    session_factory: async_sessionmaker[AsyncSession],
    flow_settings: Settings,
) -> DocumentPipelineFlow:
    """Compose task-owned transitions with the shared producer contract."""

    publisher = build_celery_document_pipeline_publisher(session_factory, flow_settings)
    return DocumentPipelineFlow(
        session_factory,
        publisher,
        DurableAdmittedRAGPhaseDispatcher(
            session_factory,
            publisher=publisher,
        ),
    )


@celery_app.task(name=DOCUMENT_METADATA_STARTUP_TASK_NAME, lazy=False)
def retry_document_metadata_on_startup_task(started_at: str) -> None:
    """One bounded background pass; failures wait for a later worker startup."""
    from app.document_pipeline.metadata_startup import (
        retry_document_metadata_on_startup,
    )

    async def retry() -> None:
        async with task_session_factory_context() as session_factory:
            await retry_document_metadata_on_startup(
                session_factory,
                publisher=build_celery_document_pipeline_publisher(
                    session_factory, settings
                ),
                started_at=datetime.fromisoformat(started_at),
            )

    asyncio.run(retry())


async def _run_document_metadata_task(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload,
    attempt_id: UUID,
    *,
    expected_generation_id: UUID,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    from app.ingestion.document_metadata import DocumentMetadataService
    from app.ingestion.extraction_config_handoff import (
        admit_statement_extraction_reference,
    )

    async with task_session_factory_context() as session_factory:
        service = DocumentMetadataService(session_factory, settings=settings)
        try:
            reference = admit_statement_extraction_reference(
                extraction_config_reference
            )
            completed = await service.run(
                document_id,
                reference,
                expected_generation_id=expected_generation_id,
                attempt_id=attempt_id,
                correlation=correlation,
            )
        except Exception as exc:
            await service.fail(
                document_id, attempt_id=attempt_id, error=type(exc).__name__
            )
            raise
        return (
            PipelineTaskOutcome.COMPLETED if completed else PipelineTaskOutcome.SKIPPED
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_METADATA_TASK_NAME,
    acks_late=True,
    reject_on_worker_lost=True,
    soft_time_limit=settings.statement_task_soft_time_limit_seconds,
    time_limit=settings.statement_task_time_limit_seconds,
    lazy=False,
)
def process_document_metadata_task(
    self,
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload,
    attempt_id: UUID,
) -> None:
    expected_generation_id = _task_pipeline_generation(self.request)

    async def operation(correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        if isinstance(expected_generation_id, PipelineTaskOutcome):
            return expected_generation_id
        return await _run_document_metadata_task(
            document_id,
            extraction_config_reference,
            attempt_id,
            expected_generation_id=expected_generation_id,
            correlation=correlation,
        )

    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.DOCUMENT_METADATA,
            celery_request=self.request,
            operation=operation,
            settings=settings,
        )
    )


async def _mark_current_statement_phase_failed(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    expected_generation_id: UUID,
    expected_task_id: str | None,
) -> bool:
    """Mark failure only while this generation/task still owns extraction."""

    async with session_factory() as session:
        try:
            document = await DocumentPipelineStateService(
                session
            ).require_statement_extraction_owner(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                expected_task_id=expected_task_id,
                lock=True,
            )
        except (
            DocumentPipelineDocumentMissing,
            DocumentPipelineGenerationStaleError,
            StatementExtractionOwnershipLostError,
        ):
            return False
        document.status = DocumentStatus.statement_failed
        document.statement_extraction_task_id = None
        document.statement_extraction_lease_expires_at = None
        document.statement_extraction_config_reference_json = None
        await session.commit()
        return True


# Private task runners are lifecycle-bound; run_pipeline_task_lifecycle supplies
# the required CorrelationSnapshot. Public service helpers below keep direct-call
# correlation fallbacks where tests and callers intentionally use them.
async def _run_document_ocr_task(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    *,
    expected_generation_id: UUID,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    """Run OCR under task lifecycle and continue only after completed work."""

    async with task_session_factory_context() as session_factory:
        task_correlation = _task_correlation(
            correlation,
            document_id=document_id,
            pipeline_phase=PipelinePhase.OCR,
        )
        service = DocumentOcrService(
            session_factory,
            settings=settings,
            provider=build_boot_ocr_provider(settings),
        )
        outcome = await service.process_document(
            document_id,
            expected_generation_id=expected_generation_id,
            correlation=task_correlation,
        )
        if outcome != PipelineTaskOutcome.COMPLETED:
            return outcome
        return await _build_document_pipeline_flow(
            session_factory,
            settings,
        ).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            extraction_config_reference=extraction_config_reference,
            correlation=task_correlation,
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_OCR_TASK_NAME,
    soft_time_limit=settings.ocr_task_soft_time_limit_seconds,
    time_limit=settings.ocr_task_time_limit_seconds,
    lazy=False,
)
def process_document_ocr_task(
    self,
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
) -> None:
    expected_generation_id = _task_pipeline_generation(self.request)
    operation = (
        (lambda _correlation: _return_task_outcome(expected_generation_id))
        if isinstance(expected_generation_id, PipelineTaskOutcome)
        else (
            lambda correlation: _run_document_ocr_task(
                document_id,
                extraction_config_reference,
                expected_generation_id=expected_generation_id,
                correlation=correlation,
            )
        )
    )
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.OCR,
            celery_request=self.request,
            operation=operation,
            settings=settings,
        )
    )


def _build_statement_pipeline_config(
    config: ResolvedExtractionPipelineConfig,
    *,
    settings: Settings,
) -> StatementPipelineContractConfig:
    """Translate resolved app config into the doc_processing pipeline contract."""

    statement_config = StatementPipelineContractConfig(
        extraction_chunk_limit=config.chunk_limit
    )

    statement_config.extraction = ExtractionConfig(
        provider="llm",
        api_key=config.api_key,
        base_url=config.base_url,
        custom_llm_provider=config.provider,
        model=config.model,
        api_protocol=config.api_protocol,
        adapter_family=config.adapter_family,
        timeout_seconds=settings.llm_timeout_seconds,
        retries_after_initial=settings.llm_retries_after_initial,
        reasoning_effort=config.reasoning_effort,
        reasoning_control_kind=config.reasoning_control_kind,
        thinking_enabled=settings.llm_thinking_enabled,
        concurrency=config.concurrency,
        delay_seconds=settings.app_extraction_delay_seconds,
        success_cooldown_seconds=settings.app_extraction_success_cooldown_seconds,
    )
    return statement_config


async def process_document_statements(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    parent_request_id: str | None = None,
    correlation: CorrelationSnapshot | None = None,
    *,
    expected_generation_id: UUID,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    tex_execution_backend: TexExecutionBackend | None = None,
) -> PipelineTaskOutcome:
    """Run statement extraction from app code or Celery task runners.

    The helper marks statements_pending before config resolution, persists
    progress through StatementExtractionService, and marks statement_failed
    before re-raising unexpected exceptions. Missing documents return SKIPPED.
    """

    # Public service helper: direct callers may provide correlation or a parent ID.
    task_correlation = _task_correlation(
        correlation,
        document_id=document_id,
        pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION,
        parent_request_id=parent_request_id,
    )
    async with session_factory() as state_session:
        current = (
            await state_session.execute(
                select(Document.pipeline_generation_id, Document.status).where(
                    Document.id == document_id
                )
            )
        ).one_or_none()
    if current is None:
        return PipelineTaskOutcome.SKIPPED
    if current.pipeline_generation_id != expected_generation_id:
        return PipelineTaskOutcome.SKIPPED_STALE_GENERATION
    current_status = current.status
    if current_status == DocumentStatus.chunks_pending:
        # Statement publication committed before the task was acknowledged.
        # Continue the cheap downstream handoff without replaying extraction.
        return await _build_document_pipeline_flow(
            session_factory,
            settings,
        ).continue_after(
            PipelinePhase.STATEMENT_EXTRACTION,
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            correlation=task_correlation,
        )
    if current_status in {
        DocumentStatus.indexing_pending,
        DocumentStatus.indexing_failed,
        DocumentStatus.indexed,
    }:
        # RAG has already claimed or completed the published statement index.
        return PipelineTaskOutcome.SKIPPED
    statement_task_id = task_correlation.celery_task_id
    heartbeat_task: asyncio.Task[None] | None = None
    try:
        async with session_factory() as session:
            # Pending is committed before config resolution so the UI reflects
            # task handoff even if worker-local setup fails.
            state = DocumentPipelineStateService(session)
            if statement_task_id is None:
                await state.update_status(
                    document_id,
                    DocumentStatus.statements_pending,
                    expected_generation_id=expected_generation_id,
                )
            elif not await state.claim_statement_extraction_task(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                celery_task_id=statement_task_id,
                lease_seconds=STATEMENT_TASK_LEASE_SECONDS,
                checkpoint_retention=timedelta(
                    hours=settings.processing_checkpoint_retention_hours
                ),
            ):
                return PipelineTaskOutcome.SKIPPED
            await session.commit()
        if statement_task_id is not None:
            heartbeat_task = asyncio.create_task(
                _heartbeat_statement_extraction_task(
                    session_factory=session_factory,
                    document_id=document_id,
                    expected_generation_id=expected_generation_id,
                    celery_task_id=statement_task_id,
                    checkpoint_retention=timedelta(
                        hours=settings.processing_checkpoint_retention_hours
                    ),
                )
            )
        parsed_config = await ExtractionConfigResolver(
            session_factory,
            settings=settings,
        ).resolve_task_reference(
            extraction_config_reference,
            document_id=document_id,
        )
        statement_service = StatementExtractionService(
            session_factory,
            settings=settings,
            tex_execution_backend=tex_execution_backend,
        )
        async with Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=5,
            socket_timeout=5,
        ) as redis:
            await statement_service.run_statement_extraction(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                config=_build_statement_pipeline_config(
                    parsed_config,
                    settings=settings,
                ),
                expected_task_id=statement_task_id,
                correlation=task_correlation,
                request_admission=RedisRequestAdmission(
                    redis,
                    provider=parsed_config.provider_slug,
                    base_url=parsed_config.base_url,
                    api_key=parsed_config.api_key,
                    model=parsed_config.model,
                    concurrency=parsed_config.concurrency,
                    delay_seconds=settings.app_extraction_delay_seconds,
                    request_timeout_seconds=settings.llm_timeout_seconds,
                ),
            )
    except DocumentPipelineDocumentMissing:
        return PipelineTaskOutcome.SKIPPED
    except DocumentPipelineGenerationStaleError:
        return PipelineTaskOutcome.SKIPPED_STALE_GENERATION
    except StatementPublicationStateStaleError:
        return PipelineTaskOutcome.SKIPPED
    except StatementPublicationSourceStaleError:
        return PipelineTaskOutcome.SKIPPED
    except StatementExtractionOwnershipLostError:
        return PipelineTaskOutcome.SKIPPED
    except Exception:
        # Preserve lifecycle failure observability by re-raising after the
        # document status records the user-visible statement failure.
        if not await _mark_current_statement_phase_failed(
            session_factory,
            document_id,
            expected_generation_id,
            statement_task_id,
        ):
            return PipelineTaskOutcome.SKIPPED
        raise
    finally:
        if heartbeat_task is not None:
            heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat_task
        if statement_task_id is not None:
            await _release_statement_extraction_task(
                session_factory=session_factory,
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                celery_task_id=statement_task_id,
            )
    return await _build_document_pipeline_flow(
        session_factory,
        settings,
    ).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=document_id,
        expected_generation_id=expected_generation_id,
        correlation=task_correlation,
    )


async def _heartbeat_statement_extraction_task(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    expected_generation_id: UUID,
    celery_task_id: str,
    checkpoint_retention: timedelta,
) -> None:
    """Renew a live task lease until settlement or ownership loss."""

    while True:
        await asyncio.sleep(STATEMENT_TASK_HEARTBEAT_SECONDS)
        try:
            async with session_factory() as session:
                renewed = await DocumentPipelineStateService(
                    session
                ).renew_statement_extraction_task(
                    document_id=document_id,
                    expected_generation_id=expected_generation_id,
                    celery_task_id=celery_task_id,
                    lease_seconds=STATEMENT_TASK_LEASE_SECONDS,
                    checkpoint_retention=checkpoint_retention,
                )
                await session.commit()
        except Exception:
            logger.warning(
                "Failed to renew statement extraction task lease.",
                extra={"document_id": str(document_id)},
            )
            continue
        if not renewed:
            return


async def _release_statement_extraction_task(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    expected_generation_id: UUID,
    celery_task_id: str,
) -> None:
    """Best-effort settlement cleanup for the matching task lease."""

    try:
        async with session_factory() as session:
            await DocumentPipelineStateService(
                session
            ).release_statement_extraction_task(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                celery_task_id=celery_task_id,
            )
            await session.commit()
    except Exception:
        # The lease expires on its own; cleanup failure must not change the task
        # outcome after extraction has already settled.
        return


async def _run_document_statements_task(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    *,
    expected_generation_id: UUID,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        return await process_document_statements(
            document_id,
            extraction_config_reference,
            expected_generation_id=expected_generation_id,
            correlation=correlation,
            settings=settings,
            session_factory=session_factory,
            tex_execution_backend=build_boot_tex_execution_backend(
                settings,
                process_state=host_tool_process_state,
            ),
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_STATEMENTS_TASK_NAME,
    acks_late=True,
    reject_on_worker_lost=True,
    soft_time_limit=settings.statement_task_soft_time_limit_seconds,
    time_limit=settings.statement_task_time_limit_seconds,
    lazy=False,
)
def process_document_statements_task(
    self,
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
) -> None:
    expected_generation_id = _task_pipeline_generation(self.request)
    operation = (
        (lambda _correlation: _return_task_outcome(expected_generation_id))
        if isinstance(expected_generation_id, PipelineTaskOutcome)
        else (
            lambda correlation: _run_document_statements_task(
                document_id,
                extraction_config_reference,
                expected_generation_id=expected_generation_id,
                correlation=correlation,
            )
        )
    )
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION,
            celery_request=self.request,
            operation=operation,
            settings=settings,
        )
    )


async def _process_document_rag(
    document_id: UUID,
    *,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    embedding_runtime: EmbeddingRuntime,
    expected_generation_id: UUID,
    correlation: CorrelationSnapshot | None = None,
    run_token: UUID,
    redelivered: bool = False,
) -> PipelineTaskOutcome:
    """Run RAG indexing and mark authoritative failures before surfacing them.

    The helper makes indexing_pending visible before delegation. Missing
    documents and stale-source work return SKIPPED because neither owns a
    user-visible failure transition.
    """

    # Task-only helper: admission has already committed this exact fence.
    task_correlation = (correlation or CorrelationSnapshot()).merge(
        document_id=document_id,
        pipeline_phase=PipelinePhase.RAG,
    )
    async with session_factory() as generation_session:
        current_generation_id = await generation_session.scalar(
            select(Document.pipeline_generation_id).where(Document.id == document_id)
        )
    if current_generation_id is None:
        return PipelineTaskOutcome.SKIPPED
    if current_generation_id != expected_generation_id:
        return PipelineTaskOutcome.SKIPPED_STALE_GENERATION
    async with session_factory() as session:
        claimed = await RAGWorkRepository(session).claim(
            document_id,
            run_token=run_token,
            expected_generation_id=expected_generation_id,
            redelivered=redelivered,
        )
        await session.commit()
    if not claimed:
        return PipelineTaskOutcome.SKIPPED
    fence = RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=expected_generation_id,
        run_token=run_token,
    )
    try:
        rag_service = RAGIndexingService(
            session_factory,
            settings=settings,
            embedding_runtime=embedding_runtime,
        )
        await rag_service.index_document(
            config=app_rag_chunking_config(settings),
            fence=fence,
            correlation=task_correlation,
        )
    except DocumentPipelineDocumentMissing:
        return PipelineTaskOutcome.SKIPPED
    except RAGIndexingSourceStaleError:
        return PipelineTaskOutcome.SKIPPED
    except RAGOwnershipLostError:
        return PipelineTaskOutcome.SKIPPED
    except Exception as exc:
        # Re-raise after status marking so lifecycle logs keep the root cause.
        async with session_factory() as session:
            try:
                owns_failure = await RAGWorkRepository(session).fail_if_owned(
                    fence=fence,
                    discard_checkpoint=isinstance(
                        exc,
                        RAGIndexingCheckpointMismatchError,
                    ),
                )
            except DocumentPipelineDocumentMissing:
                return PipelineTaskOutcome.SKIPPED
            else:
                await session.commit()
                if not owns_failure:
                    return PipelineTaskOutcome.SKIPPED
        raise
    return PipelineTaskOutcome.COMPLETED


async def _run_document_rag_task(
    document_id: UUID,
    *,
    correlation: CorrelationSnapshot,
    expected_generation_id: UUID,
    run_token: UUID,
    redelivered: bool = False,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        return await _process_document_rag(
            document_id,
            correlation=correlation,
            run_token=run_token,
            redelivered=redelivered,
            expected_generation_id=expected_generation_id,
            settings=settings,
            session_factory=session_factory,
            embedding_runtime=embedding_runtime,
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_RAG_TASK_NAME,
    acks_late=True,
    reject_on_worker_lost=True,
    soft_time_limit=settings.rag_task_soft_time_limit_seconds,
    time_limit=settings.rag_task_time_limit_seconds,
    lazy=False,
)
def process_document_rag_task(self, document_id: UUID) -> None:
    run_token = _task_rag_run_token(self.request)
    expected_generation_id = _task_pipeline_generation(self.request)
    redelivered = _task_was_redelivered(self.request)

    async def operation(correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        if isinstance(expected_generation_id, PipelineTaskOutcome):
            return expected_generation_id
        if isinstance(run_token, PipelineTaskOutcome):
            return run_token
        return await _run_document_rag_task(
            document_id,
            correlation=correlation,
            expected_generation_id=expected_generation_id,
            run_token=run_token,
            redelivered=redelivered,
        )

    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.RAG,
            celery_request=self.request,
            operation=operation,
            settings=settings,
        )
    )


def _task_pipeline_generation(
    celery_request: object,
) -> UUID | PipelineTaskOutcome:
    headers = getattr(celery_request, "headers", None)
    if headers is None or (
        isinstance(headers, Mapping) and PIPELINE_GENERATION_ID_HEADER not in headers
    ):
        return PipelineTaskOutcome.REJECTED_MISSING_GENERATION
    if not isinstance(headers, Mapping):
        return PipelineTaskOutcome.REJECTED_MALFORMED_GENERATION
    value = headers[PIPELINE_GENERATION_ID_HEADER]
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return PipelineTaskOutcome.REJECTED_MALFORMED_GENERATION


def _task_rag_run_token(celery_request: object) -> UUID | PipelineTaskOutcome:
    headers = getattr(celery_request, "headers", None)
    if headers is None or (
        isinstance(headers, Mapping) and RAG_RUN_TOKEN_HEADER not in headers
    ):
        return PipelineTaskOutcome.REJECTED_MISSING_RUN_TOKEN
    if not isinstance(headers, Mapping):
        return PipelineTaskOutcome.REJECTED_MALFORMED_RUN_TOKEN
    value = headers[RAG_RUN_TOKEN_HEADER]
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return PipelineTaskOutcome.REJECTED_MALFORMED_RUN_TOKEN


def _task_was_redelivered(celery_request: object) -> bool:
    """Return the broker's narrow redelivery signal for a bound Celery task."""

    delivery_info = getattr(celery_request, "delivery_info", None)
    return bool(
        isinstance(delivery_info, Mapping) and delivery_info.get("redelivered") is True
    )


async def _return_task_outcome(outcome: PipelineTaskOutcome) -> PipelineTaskOutcome:
    return outcome


def _task_correlation(
    correlation: CorrelationSnapshot | None,
    *,
    document_id: UUID,
    pipeline_phase: PipelinePhase | str,
    parent_request_id: str | None = None,
) -> CorrelationSnapshot:
    """Merge lifecycle correlation with direct-call fallbacks.

    Existing parent IDs win so downstream phases remain tied to the originating
    request even when direct callers provide a fallback parent_request_id.
    """

    base = correlation or CorrelationSnapshot(parent_request_id=parent_request_id)
    return base.merge(
        document_id=document_id,
        pipeline_phase=str(pipeline_phase),
        parent_request_id=base.parent_request_id or parent_request_id,
    )
