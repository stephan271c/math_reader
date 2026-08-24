from __future__ import annotations

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.layout.artifacts.bbox_index import (
    project_ocr_pages_to_markdown_spans,
)
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.tex_source.contracts import TexExtractionResult
from app.observability.contracts import JsonValue, LlmUsageObserver

from .chunks import build_markdown_chunks
from .contracts import ExtractionStageResult, StatementPipelineConfig
from .extraction_runner import (
    StatementExtractionCheckpoint,
    run_live_extraction_async,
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
    """Response-shaped pipeline payload with an optional diagnostic summary."""

    _payload: dict[str, Any]
    reconciliation_summary: ReconciliationObservabilitySummary | None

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
        reconciliation_summary: ReconciliationObservabilitySummary | None,
    ) -> StatementPipelineResult:
        """Serialize an optional typed reconciliation side result."""

        if reconciliation_summary is not None and not isinstance(
            reconciliation_summary,
            ReconciliationObservabilitySummary,
        ):
            raise ValueError("pipeline reconciliation summary is not typed")
        resolved_payload = dict(resolved_statements)
        raw_resolved_summary = resolved_payload.get("summary")
        if not isinstance(raw_resolved_summary, dict):
            raise ValueError("resolved statement summary must be a concrete dictionary")
        resolved_summary = dict(raw_resolved_summary)
        enrichment_payload = dict(enrichment)
        if reconciliation_summary is not None:
            reconciliation_payload = reconciliation_summary.to_payload()
            resolved_summary["reconciliation"] = deepcopy(reconciliation_payload)
            enrichment_payload["reconciliation_totals"] = deepcopy(
                {
                    "render_admission": reconciliation_payload[
                        "render_admission_counts"
                    ],
                    "author_number": reconciliation_payload["author_number_counts"],
                    "statement_pairs": reconciliation_payload["statement_pair_counts"],
                    "statement_fragments": reconciliation_payload[
                        "statement_fragment_counts"
                    ],
                    "proof_admission": reconciliation_payload["proof_admission_counts"],
                    "canonical_proofs": reconciliation_payload[
                        "canonical_proof_counts"
                    ],
                    "search_bounds": reconciliation_payload["search_bound_counts"],
                    "residual_geometry_abstentions": reconciliation_payload[
                        "residual_geometry_abstention_count"
                    ],
                }
            )
            enrichment_payload["reference_projection_totals"] = deepcopy(
                reconciliation_payload.get("reference_projection_totals")
            )
        resolved_payload["summary"] = resolved_summary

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
    extraction_checkpoint: StatementExtractionCheckpoint | None = None,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    tex_result: TexExtractionResult | None = None,
    reconciliation_policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
    include_diagnostic_details: bool = True,
    build_diagnostic_summary: bool = True,
) -> StatementPipelineResult:
    if observer is None:
        chunks = build_markdown_chunks(
            markdown_text,
            limit=config.extraction_chunk_limit,
        )
    else:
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
                fields={"chunk_limit": config.extraction_chunk_limit},
            )
            raise
    if observer is not None:
        chunk_char_counts = [len(chunk.source_text) for chunk in chunks]
        chunk_planning_fields: dict[str, JsonValue] = {
            "chunk_count": len(chunks),
            "chunk_limit": config.extraction_chunk_limit,
            "total_chunk_chars": sum(chunk_char_counts),
            "min_chunk_chars": min(chunk_char_counts) if chunk_char_counts else 0,
            "max_chunk_chars": max(chunk_char_counts) if chunk_char_counts else 0,
        }
        if include_diagnostic_details:
            chunk_planning_fields["chunk_ids"] = [chunk.chunk_id for chunk in chunks]
        await notify_statement_event(
            observer,
            stage=StatementTelemetryStage.CHUNKS_PLANNED,
            status=StatementTelemetryStatus.COMPLETED,
            fields=chunk_planning_fields,
        )
    if progress_callback is not None:
        await report_required_progress(
            progress_callback=progress_callback,
            observer=observer,
            completed=0,
            total=len(chunks),
        )

    async def extract_and_process() -> StatementPipelineResult:
        extraction = await run_live_extraction_async(
            chunks,
            config.extraction,
            markdown_text=markdown_text,
            chunk_limit=config.extraction_chunk_limit,
            extraction_checkpoint=extraction_checkpoint,
            progress_callback=progress_callback,
            observer=observer,
            usage_observer=usage_observer,
            include_diagnostic_details=include_diagnostic_details,
        )
        return await run_post_extraction_pipeline_async(
            document_id=document_id,
            markdown_text=markdown_text,
            layout_context=layout_context,
            config=config,
            extraction=extraction,
            observer=observer,
            tex_result=tex_result,
            reconciliation_policy=reconciliation_policy,
            collect_matcher_diagnostics=collect_matcher_diagnostics,
            include_diagnostic_details=include_diagnostic_details,
            build_diagnostic_summary=build_diagnostic_summary,
        )

    return await observe_statement_stage(
        observer,
        stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
        fields={"chunk_count": len(chunks)},
        operation=extract_and_process,
        emit_started=False,
        emit_completed=False,
    )


async def run_post_extraction_pipeline_async(
    *,
    document_id: str,
    markdown_text: str,
    layout_context: PdfBackedDocumentLayoutContext,
    config: StatementPipelineConfig,
    extraction: ExtractionStageResult,
    observer: StatementPipelineObserver | None = None,
    tex_result: TexExtractionResult | None = None,
    reconciliation_policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
    include_diagnostic_details: bool = True,
    build_diagnostic_summary: bool = True,
) -> StatementPipelineResult:
    """Run deterministic processing from the typed extraction-stage boundary."""

    bbox_index = getattr(layout_context, "bbox_index", None)
    structural = await observe_statement_stage(
        observer,
        stage=StatementTelemetryStage.STRUCTURAL_RECONCILIATION,
        fields={"part_count": len(extraction.parts)},
        operation=lambda: run_structural_reconciliation_stage(
            extraction,
            markdown_text=markdown_text,
            tex_result=tex_result,
            page_markdown_spans=(
                project_ocr_pages_to_markdown_spans(bbox_index)
                if bbox_index is not None
                else ()
            ),
            reconciliation_policy=reconciliation_policy,
            collect_matcher_diagnostics=collect_matcher_diagnostics,
        ),
    )
    geometry = await observe_statement_stage(
        observer,
        stage=StatementTelemetryStage.GEOMETRY_ENRICHMENT,
        fields={"statement_count": len(structural.statements)},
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
        fields={"statement_count": len(geometry.statements)},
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
        fields={
            "tex_available": (
                tex_result is not None and tex_result.status in {"available", "partial"}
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
        fields={"publication_outcome": projection.outcome},
        operation=lambda: run_statement_publication_stage(
            projection,
            document_id=document_id,
            include_diagnostic_details=include_diagnostic_details,
            build_diagnostic_summary=build_diagnostic_summary,
        ),
    )
    chunking = {
        "limit": config.extraction_chunk_limit,
        "chunk_count": len(extraction.parts),
        "chunks": [
            {
                "chunk_id": part.source_chunk_id,
                "char_count": len(part.source_text),
                "source_offsets": {
                    "start": part.source_start,
                    "end": part.source_end,
                },
                "metadata": dict(part.source_metadata),
            }
            for part in extraction.parts
        ],
    }
    return StatementPipelineResult.from_pipeline_data(
        chunking=chunking,
        extraction=extraction.summary,
        enrichment=publication.enrichment,
        resolved_statements=publication.resolved_statements,
        reconciliation_summary=publication.reconciliation_summary,
    )


def run_statement_pipeline(
    *,
    document_id: str,
    markdown_text: str,
    layout_context: PdfBackedDocumentLayoutContext,
    config: StatementPipelineConfig,
    extraction_checkpoint: StatementExtractionCheckpoint | None = None,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    tex_result: TexExtractionResult | None = None,
    reconciliation_policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
    include_diagnostic_details: bool = True,
    build_diagnostic_summary: bool = True,
) -> StatementPipelineResult:
    return asyncio.run(
        run_statement_pipeline_async(
            document_id=document_id,
            markdown_text=markdown_text,
            layout_context=layout_context,
            config=config,
            extraction_checkpoint=extraction_checkpoint,
            progress_callback=progress_callback,
            observer=observer,
            usage_observer=usage_observer,
            tex_result=tex_result,
            reconciliation_policy=reconciliation_policy,
            collect_matcher_diagnostics=(collect_matcher_diagnostics),
            include_diagnostic_details=include_diagnostic_details,
            build_diagnostic_summary=build_diagnostic_summary,
        )
    )
