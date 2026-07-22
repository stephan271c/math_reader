"""Bridge OCR artifacts into the app-owned statement extraction state.

doc_processing returns pipeline-shaped data. This module projects that output
into validated statement-index rows while preserving a response-shaped payload
for callers.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import logging
from typing import Any, Mapping
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.document_pipeline.state import (
    DocumentPipelineStateService,
    statement_extraction_progress,
)
from app.documents.ocr_source import (
    PdfBackedOcrLayoutSource,
    load_pdf_backed_ocr_layout_source,
)
from app.ingestion.extraction_cache import DocumentStatementExtractionCache
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    StatementPipelineTelemetryAdapter,
    statement_stage_recorder,
)
from app.ingestion.tex_source import OptionalTexSourceFailure, load_document_tex_result
from app.ingestion.tex_observability import (
    record_tex_pipeline_failure,
    record_tex_resolution_outcomes,
    record_tex_source_outcomes,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.stage_recorder import run_observed_stage
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import run_statement_pipeline_async
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.tex_source import TEX_EXTRACTION_SCHEMA_VERSION, TexExtractionResult
from core.digests import canonical_json_sha256


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StoredStatementExtractionResult:
    """Validated app projection of a statement pipeline result."""

    app_resolved_statements: AppResolvedStatements
    _response_payload: Mapping[str, Any]

    @classmethod
    def from_pipeline_payload(
        cls,
        result: Mapping[str, Any],
    ) -> StoredStatementExtractionResult:
        """Validate pipeline statements before exposing or storing app state."""

        if "resolved_statements" not in result:
            raise ValueError("Statement pipeline result requires resolved_statements.")
        app_resolved_statements = AppResolvedStatements.from_pipeline_payload(
            result["resolved_statements"]
        )
        response_payload = {
            key: deepcopy(value)
            for key, value in result.items()
            if key != "resolved_statements"
        }
        response_payload["resolved_statements"] = app_resolved_statements.as_dict()
        return cls(
            app_resolved_statements=app_resolved_statements,
            _response_payload=response_payload,
        )

    @property
    def statement_count(self) -> int:
        return len(self.app_resolved_statements.statement_rows())

    def as_response_payload(self) -> dict[str, Any]:
        return deepcopy(dict(self._response_payload))


class StatementExtractionService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings or get_settings()

    async def run_statement_extraction(
        self,
        *,
        document_id: UUID,
        config: StatementPipelineConfig,
        extraction_payloads: list[dict] | None = None,
        force_refresh: bool = False,
        correlation: CorrelationSnapshot | None = None,
    ) -> dict:
        """Run extraction from PDF-backed OCR and store app-valid statements."""

        stage_recorder = statement_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            correlation=correlation,
            logger=logger,
            logger_name=__name__,
        )
        usage_recorder = StatementLlmUsageRecorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            operation="statement_extraction",
            correlation=correlation,
            logger=logger,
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
            ),
            completed_payload=_source_ocr_loaded_payload,
            failed_message="Statement extraction source OCR load failed.",
        )
        optional_tex_failure = False
        try:
            tex_result = await load_document_tex_result(
                self.session_factory,
                document_id=document_id,
                aux_compilation_enabled=self.settings.tex_aux_compilation_enabled,
                aux_engine=self.settings.tex_aux_engine,
                aux_timeout_seconds=self.settings.tex_aux_timeout_seconds,
            )
        except OptionalTexSourceFailure as exc:
            await record_tex_pipeline_failure(
                stage_recorder,
                stage="tex_extract",
                exc=exc,
            )
            await stage_recorder.record(
                stage="tex_aux",
                status="skipped",
                message="TeX AUX enrichment skipped after source extraction failure.",
                level="warning",
            )
            tex_result = None
            optional_tex_failure = True
        except Exception as exc:
            await record_tex_pipeline_failure(
                stage_recorder,
                stage="tex_extract",
                exc=exc,
            )
            await stage_recorder.record(
                stage="tex_aux",
                status="skipped",
                message="TeX AUX enrichment skipped after source extraction failure.",
                level="warning",
            )
            raise
        if not optional_tex_failure:
            await record_tex_source_outcomes(
                stage_recorder,
                tex_result=tex_result,
            )

        async def report_progress(completed: int, total: int) -> None:
            # Progress is committed with its own session because the extraction
            # runner invokes this callback outside final statement storage.
            async with self.session_factory() as progress_session:
                await DocumentPipelineStateService(
                    progress_session
                ).update_statement_progress(
                    document_id=document_id,
                    progress=statement_extraction_progress(
                        completed=completed,
                        total=total,
                    ),
                )
                await progress_session.commit()
            await stage_recorder.record(
                stage="progress",
                status="updated",
                message="Statement extraction progress updated.",
                payload_json={"completed": completed, "total": total},
            )

        # The extraction runner is framework-neutral. Cache, progress, and
        # observability adapters are the only app side effects during the run.
        try:
            result = await run_statement_pipeline_async(
                document_id=str(document_id),
                markdown_text=source_ocr.ocr_source.content.markdown,
                layout_context=source_ocr.layout_context,
                config=config,
                extraction_payloads=extraction_payloads,
                extraction_cache=DocumentStatementExtractionCache(
                    self.session_factory,
                    document_id=document_id,
                ),
                force_refresh=force_refresh,
                progress_callback=report_progress,
                observer=StatementPipelineTelemetryAdapter(stage_recorder),
                usage_observer=usage_recorder,
                tex_result=tex_result,
                reconciliation_policy=ReconciliationPolicy(
                    automatic_recovery_enabled=(
                        self.settings.tex_automatic_recovery_enabled
                    )
                ),
            )
        except Exception as exc:
            if tex_result is not None and tex_result.status in {"available", "partial"}:
                await record_tex_pipeline_failure(
                    stage_recorder,
                    stage="tex_reconcile",
                    exc=exc,
                )
                await record_tex_pipeline_failure(
                    stage_recorder,
                    stage="tex_reference_projection",
                    exc=exc,
                )
            raise
        summary = result["resolved_statements"].get("summary")
        reconciliation = (
            summary.get("reconciliation") if isinstance(summary, Mapping) else None
        )
        await record_tex_resolution_outcomes(
            stage_recorder,
            tex_result=tex_result,
            reconciliation=(
                reconciliation if isinstance(reconciliation, Mapping) else None
            ),
        )
        stored = await run_observed_stage(
            recorder=stage_recorder,
            stage="resolved_statements",
            started_message="Statement extraction resolved statement storage started.",
            completed_status="stored",
            completed_message="Statement extraction resolved statements stored.",
            operation=lambda: self._store_resolved_statements(
                document_id=document_id,
                result=result,
                ocr_markdown=source_ocr.ocr_source.content.markdown,
                tex_result=tex_result,
            ),
            completed_payload=lambda value: {"statement_count": value.statement_count},
            failed_message="Statement extraction resolved statement storage failed.",
        )
        return stored.as_response_payload()

    async def _store_resolved_statements(
        self,
        *,
        document_id: UUID,
        result: dict[str, Any],
        ocr_markdown: str,
        tex_result: TexExtractionResult | None,
    ) -> StoredStatementExtractionResult:
        async with self.session_factory() as session:
            stored_result = StoredStatementExtractionResult.from_pipeline_payload(
                result
            )
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=stored_result.app_resolved_statements,
                ocr_markdown=ocr_markdown,
            )
            if tex_result is not None:
                summary = result["resolved_statements"].get("summary")
                reconciliation = (
                    summary.get("reconciliation")
                    if isinstance(summary, Mapping)
                    else None
                )
                if not isinstance(reconciliation, Mapping):
                    raise ValueError(
                        "TeX statement enrichment requires reconciliation provenance."
                    )
                tex_payload = asdict(tex_result)
                aux_payload = asdict(tex_result.aux)
                await ArxivDocumentSourceRepository(session).store_statement_enrichment(
                    document_id=document_id,
                    tex_extraction_json=tex_payload,
                    tex_extraction_sha256=canonical_json_sha256(tex_payload),
                    tex_extractor_version=f"schema-{TEX_EXTRACTION_SCHEMA_VERSION}",
                    aux_compilation_json=aux_payload,
                    aux_compilation_sha256=canonical_json_sha256(aux_payload),
                    aux_compiler_version=str(
                        tex_result.aux.metadata.get("runner_policy_version")
                        or "disabled-or-unavailable"
                    ),
                    reconciliation_json=reconciliation,
                    reconciliation_sha256=canonical_json_sha256(reconciliation),
                    matcher_version=str(
                        reconciliation.get("policy_version")
                        or ReconciliationPolicy().version
                    ),
                )
            await session.commit()
            return stored_result


def _source_ocr_loaded_payload(
    source_ocr: PdfBackedOcrLayoutSource,
) -> dict[str, int | None]:
    ocr_source = source_ocr.ocr_source
    return {
        "markdown_char_count": len(ocr_source.content.markdown),
        "page_count": ocr_source.content.page_count,
        "block_count": ocr_source.content.block_count,
        "source_pdf_byte_count": ocr_source.source_pdf_byte_count,
    }
