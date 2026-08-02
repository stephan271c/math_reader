"""Bridge OCR artifacts into the app-owned statement extraction state."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    StatementPublicationSourceStaleError,
    statement_extraction_progress,
)
from app.documents.ocr_source import (
    PdfBackedOcrLayoutSource,
    alignment_diagnostic_fields,
    load_pdf_backed_ocr_layout_source,
)
from app.ingestion.extraction_cache import DocumentStatementExtractionCache
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    StatementPipelineTelemetryAdapter,
)
from app.ingestion.tex_source import OptionalTexSourceFailure, load_document_tex_result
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
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import (
    StatementPipelineResult,
    run_statement_pipeline_async,
)
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.selection.source_hashes import ArtifactSourceDigests


logger = logging.getLogger(__name__)


def _require_downstream_publication_source(
    source: PdfBackedOcrLayoutSource,
) -> ArtifactSourceDigests:
    publication_source = source.downstream_publication_source
    if publication_source is None:
        raise RuntimeError(
            "Statement extraction requires the persisted downstream publication source."
        )
    return publication_source


class StatementExtractionService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings

    async def run_statement_extraction(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID | None = None,
        config: StatementPipelineConfig,
        force_refresh: bool = False,
        correlation: CorrelationSnapshot | None = None,
    ) -> int:
        """Run extraction from PDF-backed OCR and store app-valid statements."""

        async with self.session_factory() as generation_session:
            generation_state = DocumentPipelineStateService(generation_session)
            if expected_pipeline_generation_id is None:
                document = await generation_state._get_document_or_raise(document_id)
            else:
                document = await generation_state.require_current_generation(
                    document_id=document_id,
                    expected_pipeline_generation_id=(expected_pipeline_generation_id),
                )
            expected_pipeline_generation_id = document.pipeline_generation_id

        detail = self.settings.pipeline_diagnostic_detail
        verbose = detail is PipelineDiagnosticDetail.VERBOSE
        diagnostics_enabled = detail is not PipelineDiagnosticDetail.OFF
        stage_recorder = PipelineStageRecorder(
            DiagnosticRecorder(self.session_factory, self.settings),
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
        usage_recorder = (
            StatementLlmUsageRecorder(
                self.session_factory,
                self.settings,
                document_id=document_id,
                operation="statement_extraction",
                correlation=correlation,
            )
            if self.settings.llm_usage_logging_enabled
            else None
        )
        source_ocr = await run_observed_stage(
            recorder=stage_recorder,
            stage="source_ocr",
            started_message="Statement extraction source OCR load started.",
            completed_status="loaded",
            completed_message="Statement extraction source OCR loaded.",
            operation=lambda: load_pdf_backed_ocr_layout_source(
                self.session_factory,
                document_id=document_id,
                collect_diagnostics=verbose,
            ),
            completed_fields=_source_ocr_loaded_fields,
            failed_message="Statement extraction source OCR load failed.",
        )
        optional_tex_failure = False
        try:
            tex_result = await load_document_tex_result(
                self.session_factory,
                document_id=document_id,
                aux_compilation_enabled=self.settings.tex_aux_compilation_enabled,
                aux_timeout_seconds=self.settings.tex_aux_timeout_seconds,
            )
        except OptionalTexSourceFailure as exc:
            if not diagnostics_enabled:
                logger.warning(
                    "Optional TeX extraction failed; continuing with OCR statements.",
                    exc_info=True,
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
                    message=(
                        "TeX AUX enrichment skipped after source extraction failure."
                    ),
                    level="warning",
                )
            tex_result = None
            optional_tex_failure = True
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
                    message=(
                        "TeX AUX enrichment skipped after source extraction failure."
                    ),
                    level="warning",
                )
            raise
        if diagnostics_enabled and not optional_tex_failure:
            await record_tex_source_outcomes(
                stage_recorder,
                tex_result=tex_result,
                verbose=verbose,
            )

        async def report_progress(completed: int, total: int) -> None:
            # The state row is the user-visible progress authority. Milestones
            # commit independently of final storage, while ordinary database
            # failures remain best effort so a durable cache part is not paid
            # for twice. A deleted document is still a typed task failure.
            progress = statement_extraction_progress(
                completed=completed,
                total=total,
            )
            try:
                async with self.session_factory() as progress_session:
                    await DocumentPipelineStateService(
                        progress_session
                    ).update_processing_progress(
                        document_id=document_id,
                        expected_pipeline_generation_id=(
                            expected_pipeline_generation_id
                        ),
                        progress=progress,
                    )
                    await progress_session.commit()
            except DocumentPipelineDocumentMissing:
                raise
            except DocumentPipelineGenerationStaleError:
                raise
            except Exception:
                logger.warning(
                    "Failed to persist statement extraction progress milestone.",
                    exc_info=True,
                    extra={
                        "document_id": str(document_id),
                        "completed": completed,
                        "total": total,
                    },
                )

        # The extraction runner is framework-neutral. Cache, progress, and
        # diagnostic adapters are the only app side effects during the run.
        pipeline_observer = (
            None
            if not diagnostics_enabled
            else StatementPipelineTelemetryAdapter(
                stage_recorder,
                verbose=verbose,
            )
        )
        result = await run_statement_pipeline_async(
            document_id=str(document_id),
            markdown_text=source_ocr.ocr_source.content.markdown,
            layout_context=source_ocr.layout_context,
            config=config,
            extraction_cache=DocumentStatementExtractionCache(
                self.session_factory,
                document_id=document_id,
                expected_pipeline_generation_id=(expected_pipeline_generation_id),
            ),
            force_refresh=force_refresh,
            progress_callback=report_progress,
            observer=pipeline_observer,
            usage_observer=usage_recorder,
            tex_result=tex_result,
            reconciliation_policy=ReconciliationPolicy(
                automatic_recovery_enabled=(
                    self.settings.tex_automatic_recovery_enabled
                ),
            ),
            collect_matcher_diagnostics=verbose,
            include_diagnostic_details=verbose,
            build_diagnostic_summary=diagnostics_enabled,
        )
        if result.reconciliation_summary is not None:
            await record_tex_resolution_outcomes(
                stage_recorder,
                tex_result=tex_result,
                reconciliation=result.reconciliation_summary,
                verbose=verbose,
            )
        statement_count = await run_observed_stage(
            recorder=stage_recorder,
            stage="resolved_statements",
            started_message="Statement extraction resolved statement storage started.",
            completed_status="stored",
            completed_message="Statement extraction resolved statements stored.",
            operation=lambda: self._store_resolved_statements(
                document_id=document_id,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
                result=result,
                ocr_markdown=source_ocr.ocr_source.content.markdown,
                expected_source=_require_downstream_publication_source(source_ocr),
            ),
            completed_fields=lambda value: {"statement_count": value},
            failed_message="Statement extraction resolved statement storage failed.",
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=StatementPublicationSourceStaleError,
                    status="skipped",
                    message=(
                        "Statement storage skipped because its OCR source is stale."
                    ),
                    fields={"stale_source": True},
                ),
            ),
        )
        return statement_count

    async def _store_resolved_statements(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        result: StatementPipelineResult,
        ocr_markdown: str,
        expected_source: ArtifactSourceDigests,
    ) -> int:
        async with self.session_factory() as session:
            app_resolved_statements = AppResolvedStatements.from_pipeline_payload(
                result.resolved_statements
            )
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
                app_resolved_statements=app_resolved_statements,
                ocr_markdown=ocr_markdown,
                expected_source=expected_source,
            )
            await session.commit()
            return len(app_resolved_statements.statement_rows())


def _source_ocr_loaded_fields(
    source_ocr: PdfBackedOcrLayoutSource,
) -> dict[str, int | str | None]:
    ocr_source = source_ocr.ocr_source
    return {
        **alignment_diagnostic_fields(source_ocr),
        "markdown_char_count": len(ocr_source.content.markdown),
        "page_count": ocr_source.content.page_count,
        "block_count": ocr_source.content.block_count,
        "source_pdf_byte_count": ocr_source.source_pdf_byte_count,
    }
