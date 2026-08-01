from __future__ import annotations

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.tex_source.contracts import TexExtractionResult
from app.observability.contracts import LlmUsageObserver

from .chunks import build_markdown_chunks
from .contracts import StatementPipelineConfig
from .extraction_runner import (
    ExtractionStageResult,
    StatementExtractionCache,
    _run_extraction_async,
)
from .observability import (
    StatementPipelineObserver,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    duration_ms,
    notify_statement_event,
    observe_statement_stage,
)
from .progress import ProgressCallback, report_required_progress
from .region_enrichment import (
    run_base_reference_graph_stage,
    run_geometry_enrichment_stage,
    run_statement_publication_stage,
    run_structural_reconciliation_stage,
    run_tex_reference_projection_stage,
)


@dataclass(frozen=True, slots=True, init=False)
class StatementPipelineResult:
    """Response-shaped pipeline payload with a typed observability side result."""

    _payload: dict[str, Any]
    reconciliation_summary: ReconciliationObservabilitySummary

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("Use StatementPipelineResult.from_pipeline_data().")

    @classmethod
    def from_pipeline_data(
        cls,
        *,
        chunking: Mapping[str, Any],
        extraction: Mapping[str, Any],
        enrichment: Mapping[str, Any],
        resolved_statements: Mapping[str, Any],
        reconciliation_summary: ReconciliationObservabilitySummary,
    ) -> StatementPipelineResult:
        """Serialize one typed reconciliation authority into response data."""

        if not isinstance(reconciliation_summary, ReconciliationObservabilitySummary):
            raise ValueError("pipeline reconciliation summary is not typed")
        resolved_payload = dict(resolved_statements)
        raw_resolved_summary = resolved_payload.get("summary")
        if not isinstance(raw_resolved_summary, dict):
            raise ValueError("resolved statement summary must be a concrete dictionary")
        resolved_summary = dict(raw_resolved_summary)
        enrichment_payload = dict(enrichment)
        reconciliation_payload = reconciliation_summary.to_payload()
        resolved_summary["reconciliation"] = deepcopy(reconciliation_payload)
        resolved_payload["summary"] = resolved_summary
        enrichment_payload["reconciliation_totals"] = deepcopy(
            reconciliation_payload["link_counts"]
        )
        enrichment_payload["reference_projection_totals"] = deepcopy(
            reconciliation_payload.get("reference_projection_totals")
        )

        instance = object.__new__(cls)
        object.__setattr__(
            instance,
            "_payload",
            {
                "chunking": dict(chunking),
                "extraction": dict(extraction),
                "enrichment": enrichment_payload,
                "resolved_statements": resolved_payload,
            },
        )
        object.__setattr__(instance, "reconciliation_summary", reconciliation_summary)
        return instance

    def to_payload(self) -> dict[str, Any]:
        """Return a concrete mutable payload for JSON and app boundaries."""

        return deepcopy(self._payload)

    @property
    def resolved_statements(self) -> Mapping[str, Any]:
        """Expose only the resolver subtree for trusted application projection."""

        return self._payload["resolved_statements"]


async def run_statement_pipeline_async(
    *,
    document_id: str,
    markdown_text: str,
    layout_context: PdfBackedDocumentLayoutContext,
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    tex_result: TexExtractionResult | None = None,
    reconciliation_policy: ReconciliationPolicy | None = None,
    statement_matcher_diagnostics_enabled: bool = False,
) -> StatementPipelineResult:
    chunk_planning_start = perf_counter()
    try:
        chunks = build_markdown_chunks(
            markdown_text,
            limit=config.extraction_chunk_limit,
        )
    except Exception as exc:
        await notify_statement_event(
            observer,
            stage=StatementTelemetryStage.CHUNKS_PLANNED,
            status=StatementTelemetryStatus.FAILED,
            level="error",
            duration_ms=duration_ms(chunk_planning_start),
            error=exc,
            payload_json={"chunk_limit": config.extraction_chunk_limit},
        )
        raise
    chunk_char_counts = [len(chunk.source_text) for chunk in chunks]
    chunking = {
        "limit": config.extraction_chunk_limit,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "char_count": len(chunk.source_text),
                "source_offsets": {"start": chunk.start, "end": chunk.end},
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ],
    }
    await notify_statement_event(
        observer,
        stage=StatementTelemetryStage.CHUNKS_PLANNED,
        status=StatementTelemetryStatus.COMPLETED,
        payload_json={
            "chunk_count": len(chunks),
            "chunk_limit": config.extraction_chunk_limit,
            "total_chunk_chars": sum(chunk_char_counts),
            "min_chunk_chars": min(chunk_char_counts) if chunk_char_counts else 0,
            "max_chunk_chars": max(chunk_char_counts) if chunk_char_counts else 0,
            "chunk_ids": [chunk.chunk_id for chunk in chunks],
        },
    )
    if progress_callback is not None:
        await report_required_progress(
            progress_callback=progress_callback,
            observer=observer,
            completed=0,
            total=len(chunks),
        )

    async def extract_and_enrich() -> tuple[
        ExtractionStageResult,
        dict[str, Any],
        dict[str, Any],
        ReconciliationObservabilitySummary,
    ]:
        extraction = await _run_extraction_async(
            chunks,
            config.extraction,
            markdown_text=markdown_text,
            chunk_limit=config.extraction_chunk_limit,
            extraction_payloads=extraction_payloads,
            extraction_cache=extraction_cache,
            force_refresh=force_refresh,
            progress_callback=progress_callback,
            observer=observer,
            usage_observer=usage_observer,
        )
        structural = await observe_statement_stage(
            observer,
            stage=StatementTelemetryStage.STRUCTURAL_RECONCILIATION,
            payload_json={"part_count": len(extraction.parts)},
            operation=lambda: run_structural_reconciliation_stage(
                extraction,
                markdown_text=markdown_text,
                tex_result=tex_result,
                reconciliation_policy=reconciliation_policy,
                statement_matcher_diagnostics_enabled=(
                    statement_matcher_diagnostics_enabled
                ),
            ),
        )
        geometry = await observe_statement_stage(
            observer,
            stage=StatementTelemetryStage.GEOMETRY_ENRICHMENT,
            payload_json={"statement_count": len(structural.statements)},
            operation=lambda: run_geometry_enrichment_stage(
                structural,
                markdown_text=markdown_text,
                layout_context=layout_context,
                config=config.enrichment,
            ),
        )
        base = await observe_statement_stage(
            observer,
            stage=StatementTelemetryStage.BASE_REFERENCE_GRAPH,
            payload_json={"statement_count": len(geometry.statements)},
            operation=lambda: run_base_reference_graph_stage(
                geometry,
                layout_context=layout_context,
                config=config.enrichment,
                tex_result=tex_result,
            ),
        )
        projection = await observe_statement_stage(
            observer,
            stage=StatementTelemetryStage.TEX_REFERENCE_PROJECTION,
            payload_json={
                "tex_available": (
                    tex_result is not None
                    and tex_result.status in {"available", "partial"}
                )
            },
            operation=lambda: run_tex_reference_projection_stage(
                base,
                tex_result=tex_result,
            ),
            emit_completed=False,
        )
        publication = await observe_statement_stage(
            observer,
            stage=StatementTelemetryStage.STATEMENT_PUBLICATION,
            payload_json={"publication_outcome": projection.outcome},
            operation=lambda: run_statement_publication_stage(
                projection,
                document_id=document_id,
            ),
        )
        return (
            extraction,
            publication.enrichment,
            publication.resolved_statements,
            publication.reconciliation_summary,
        )

    (
        extraction,
        enrichment,
        resolved_statements,
        reconciliation_summary,
    ) = await observe_statement_stage(
        observer,
        stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
        payload_json={"chunk_count": len(chunks)},
        operation=extract_and_enrich,
        emit_started=False,
        emit_completed=False,
    )
    return StatementPipelineResult.from_pipeline_data(
        chunking=chunking,
        extraction=extraction.summary,
        enrichment=enrichment,
        resolved_statements=resolved_statements,
        reconciliation_summary=reconciliation_summary,
    )


def run_statement_pipeline(
    *,
    document_id: str,
    markdown_text: str,
    layout_context: PdfBackedDocumentLayoutContext,
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    tex_result: TexExtractionResult | None = None,
    reconciliation_policy: ReconciliationPolicy | None = None,
    statement_matcher_diagnostics_enabled: bool = False,
) -> StatementPipelineResult:
    return asyncio.run(
        run_statement_pipeline_async(
            document_id=document_id,
            markdown_text=markdown_text,
            layout_context=layout_context,
            config=config,
            extraction_payloads=extraction_payloads,
            extraction_cache=extraction_cache,
            force_refresh=force_refresh,
            progress_callback=progress_callback,
            observer=observer,
            usage_observer=usage_observer,
            tex_result=tex_result,
            reconciliation_policy=reconciliation_policy,
            statement_matcher_diagnostics_enabled=(
                statement_matcher_diagnostics_enabled
            ),
        )
    )
