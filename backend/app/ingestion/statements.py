"""Bridge OCR artifacts into the app-owned statement extraction state."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import timedelta
import logging
from time import monotonic
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    StatementExtractionOwnershipLostError,
    StatementPublicationStateStaleError,
    StatementPublicationSourceStaleError,
    statement_extraction_progress,
)
from app.documents.progress import ProviderRecoveryProgress
from app.documents.ocr_source import load_pdf_backed_ocr_layout_source
from app.ingestion.extraction_checkpoint import (
    DocumentStatementExtractionCheckpointStore,
)
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    StatementPipelineTelemetryAdapter,
)
from app.ingestion.tex_source import OptionalTexSourceFailure, extract_document_tex
from app.ingestion.tex_observability import (
    record_tex_pipeline_failure,
    record_tex_resolution_outcomes,
    record_tex_source_outcomes,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)
from app.statement_index.sanitization import (
    AppResolvedStatements,
    project_publishable_statements,
)
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import (
    StatementPipelineResult,
    run_statement_pipeline_async,
)
from doc_processing.llm_io.request_scheduling import (
    RequestAdmissionStore,
    RequestScheduler,
    RequestSchedulingStatus,
)
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.tex_source.compiler_execution import TexExecutionBackend

logger = logging.getLogger(__name__)


class StatementExtractionService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
        tex_execution_backend: TexExecutionBackend | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.tex_execution_backend = tex_execution_backend

    async def run_statement_extraction(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        config: StatementPipelineConfig,
        expected_task_id: str | None = None,
        correlation: CorrelationSnapshot | None = None,
        request_admission: RequestAdmissionStore | None = None,
    ) -> int:
        """Run extraction from PDF-backed OCR and store app-valid statements."""

        async with self.session_factory() as generation_session:
            await DocumentPipelineStateService(
                generation_session
            ).require_statement_extraction_owner(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                expected_task_id=expected_task_id,
            )

        detail = self.settings.pipeline_diagnostic_detail
        verbose = detail is PipelineDiagnosticDetail.VERBOSE
        diagnostics_enabled = detail is not PipelineDiagnosticDetail.OFF
        stage_recorder = PipelineStageRecorder(
            DiagnosticRecorder(),
            detail=detail,
            document_id=document_id,
            correlation=correlation
            or CorrelationSnapshot(
                document_id=document_id,
                pipeline_phase="statement_extraction",
            ),
            pipeline_phase="statement_extraction",
            event_name_prefix="document_pipeline.statement_extraction",
        )
        usage_recorder = StatementLlmUsageRecorder(
            document_id=document_id,
            operation="statement_extraction",
            correlation=correlation,
        )
        source_ocr = await run_observed_stage(
            recorder=stage_recorder,
            stage="source_ocr",
            completed_status="loaded",
            operation=lambda: load_pdf_backed_ocr_layout_source(
                self.session_factory,
                document_id=document_id,
            ),
        )
        tex_failed = False
        try:
            execution_options = (
                {}
                if self.tex_execution_backend is None
                else {"execution_backend": self.tex_execution_backend}
            )
            tex_result = await extract_document_tex(
                self.session_factory,
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                expected_task_id=expected_task_id,
                settings=self.settings,
                checkpoint_retention=timedelta(
                    hours=self.settings.processing_checkpoint_retention_hours
                ),
                aux_compilation_enabled=self.settings.tex_aux_compilation_enabled,
                aux_timeout_seconds=self.settings.tex_aux_timeout_seconds,
                **execution_options,
            )
        except OptionalTexSourceFailure as exc:
            if not diagnostics_enabled:
                logger.warning(
                    "Optional TeX extraction failed; continuing with OCR statements.",
                    extra={"document_id": str(document_id)},
                )
            if diagnostics_enabled:
                await record_tex_pipeline_failure(
                    stage_recorder,
                    stage="tex_extract",
                    exc=exc,
                )
                await stage_recorder.record(
                    stage="tex_aux",
                    status="skipped",
                    level="warning",
                )
            tex_result = None
            tex_failed = True
        except Exception as exc:
            if diagnostics_enabled:
                await record_tex_pipeline_failure(
                    stage_recorder,
                    stage="tex_extract",
                    exc=exc,
                )
                await stage_recorder.record(
                    stage="tex_aux",
                    status="skipped",
                    level="warning",
                )
            raise
        if diagnostics_enabled and not tex_failed:
            await record_tex_source_outcomes(
                stage_recorder,
                tex_result=tex_result,
            )

        progress_lock = asyncio.Lock()
        current_progress = statement_extraction_progress(completed=0, total=None)
        last_recovery_write = 0.0

        async def persist_progress() -> None:
            try:
                async with self.session_factory() as progress_session:
                    await DocumentPipelineStateService(
                        progress_session
                    ).update_processing_progress(
                        document_id=document_id,
                        expected_generation_id=expected_generation_id,
                        progress=current_progress,
                        expected_task_id=expected_task_id,
                    )
                    await progress_session.commit()
            except (
                DocumentPipelineDocumentMissing,
                DocumentPipelineGenerationStaleError,
                StatementExtractionOwnershipLostError,
            ):
                raise
            except Exception:
                logger.warning(
                    "Failed to persist statement extraction progress milestone.",
                    extra={"document_id": str(document_id)},
                )

        async def report_progress(completed: int, total: int) -> None:
            nonlocal current_progress
            async with progress_lock:
                updated = statement_extraction_progress(
                    completed=completed, total=total
                )
                if completed != total:
                    updated.provider_recovery = current_progress.provider_recovery
                current_progress = updated
                await persist_progress()

        async def report_scheduling(status: RequestSchedulingStatus) -> None:
            nonlocal last_recovery_write
            recovery = (
                None
                if status.mode == "normal"
                else ProviderRecoveryProgress.model_validate(asdict(status))
            )
            async with progress_lock:
                previous = current_progress.provider_recovery
                if recovery == previous:
                    return
                important = (
                    previous is None
                    or recovery is None
                    or previous.mode != recovery.mode
                    or previous.concurrency != recovery.concurrency
                )
                if not important and monotonic() - last_recovery_write < 5:
                    return
                current_progress.provider_recovery = recovery
                await persist_progress()
                last_recovery_write = monotonic()

        request_scheduler = None
        if request_admission is not None:
            request_scheduler = RequestScheduler(
                store=request_admission,
                request_timeout_seconds=config.extraction.timeout_seconds,
                retries_after_initial=config.extraction.retries_after_initial,
                on_status=report_scheduling,
            )

        # The extraction runner is framework-neutral. Cache, progress, and
        # diagnostic adapters are the only app side effects during the run.
        pipeline_observer = (
            None
            if not diagnostics_enabled
            else StatementPipelineTelemetryAdapter(stage_recorder)
        )
        result = await run_statement_pipeline_async(
            document_id=str(document_id),
            markdown_text=source_ocr.ocr_source.content.markdown,
            layout_context=source_ocr.layout_context,
            config=config,
            extraction_checkpoint=DocumentStatementExtractionCheckpointStore(
                self.session_factory,
                document_id=document_id,
                expected_generation_id=(expected_generation_id),
                expected_task_id=expected_task_id,
                retention=timedelta(
                    hours=self.settings.processing_checkpoint_retention_hours
                ),
            ),
            progress_callback=report_progress,
            request_scheduler=request_scheduler,
            observer=pipeline_observer,
            usage_observer=usage_recorder,
            tex_result=tex_result,
            reconciliation_policy=ReconciliationPolicy(),
            collect_matcher_diagnostics=verbose,
            include_diagnostic_details=verbose,
            build_diagnostic_summary=diagnostics_enabled,
        )
        if result.reconciliation_summary is not None:
            await record_tex_resolution_outcomes(
                stage_recorder,
                tex_result=tex_result,
                reconciliation=result.reconciliation_summary,
            )
        statement_count = await run_observed_stage(
            recorder=stage_recorder,
            stage="resolved_statements",
            completed_status="stored",
            operation=lambda: self._store_resolved_statements(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                result=result,
                ocr_markdown=source_ocr.ocr_source.content.markdown,
                expected_ocr_revision=source_ocr.ocr_source.ocr_revision,
                expected_task_id=expected_task_id,
            ),
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=StatementPublicationStateStaleError,
                    status="skipped",
                ),
                ObservedStageExceptionStatus(
                    exception_type=StatementPublicationSourceStaleError,
                    status="skipped",
                ),
            ),
        )
        return statement_count

    async def _store_resolved_statements(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        result: StatementPipelineResult,
        ocr_markdown: str,
        expected_ocr_revision: int,
        expected_task_id: str | None,
    ) -> int:
        async with self.session_factory() as session:
            resolved_statements = AppResolvedStatements.from_pipeline_payload(
                result.resolved_statements
            )
            publishable_statements = project_publishable_statements(
                resolved_statements
            ).statements
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                app_resolved_statements=publishable_statements,
                ocr_markdown=ocr_markdown,
                expected_ocr_revision=expected_ocr_revision,
                expected_task_id=expected_task_id,
                actual_protocols=result.actual_protocols,
            )
            await session.commit()
            return len(publishable_statements.statement_rows())
