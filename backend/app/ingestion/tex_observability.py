"""Safe terminal stage records for optional TeX statement enrichment."""

from __future__ import annotations

from app.observability.stage_recorder import PipelineStageRecorder
from app.ingestion.tex_source import OptionalTexSourceFailure
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.tex_source.contracts import TexExtractionResult


async def record_tex_source_outcomes(
    recorder: PipelineStageRecorder,
    *,
    tex_result: TexExtractionResult | None,
) -> None:
    """Record source parsing and AUX outcomes without source text or logs."""

    if tex_result is None:
        await recorder.record(
            stage="tex_extract",
            status="skipped",
            level="warning",
        )
    else:
        extract_status = (
            "failed"
            if tex_result.status == "invalid"
            else "skipped"
            if tex_result.status == "unavailable"
            else "completed"
        )
        await recorder.record(
            stage="tex_extract",
            status=extract_status,
            level=(
                "error"
                if extract_status == "failed"
                else "warning"
                if tex_result.status in {"partial", "unavailable"}
                else "info"
            ),
        )

    aux_status = (
        "available"
        if tex_result is not None and tex_result.compilation.mappings_available
        else "unavailable"
    )
    await recorder.record(
        stage="tex_aux",
        status=aux_status,
        level="info" if aux_status == "available" else "warning",
    )


async def record_tex_resolution_outcomes(
    recorder: PipelineStageRecorder,
    *,
    tex_result: TexExtractionResult | None,
    reconciliation: ReconciliationObservabilitySummary,
) -> None:
    """Record reconciliation/projection terminal outcomes from typed counts."""

    if tex_result is None or tex_result.status not in {"available", "partial"}:
        await recorder.record(
            stage="tex_reconcile",
            status="skipped",
            level="warning",
        )
        await recorder.record(
            stage="tex_reference_projection",
            status="skipped",
            level="warning",
        )
        return
    if not isinstance(reconciliation, ReconciliationObservabilitySummary):
        raise ValueError(
            "TeX pipeline result is missing typed reconciliation provenance"
        )
    await recorder.record(
        stage="tex_reconcile",
        status="completed",
    )

    await recorder.record(
        stage="tex_reference_projection",
        status="completed",
        level=(
            "warning"
            if reconciliation.reference_projection_totals is not None
            and reconciliation.reference_projection_totals.skipped_conflicts
            else "info"
        ),
    )


async def record_tex_pipeline_failure(
    recorder: PipelineStageRecorder,
    *,
    stage: str,
    exc: Exception,
) -> None:
    if stage not in {"tex_extract", "tex_reconcile", "tex_reference_projection"}:
        raise ValueError("unsupported TeX pipeline failure stage")
    if isinstance(exc, OptionalTexSourceFailure):
        if stage != "tex_extract":
            raise ValueError(
                "optional TeX source degradation belongs to extraction only"
            )
        await recorder.record(
            stage=stage,
            status="degraded",
            level="warning",
        )
        return
    await recorder.record(
        stage=stage,
        status="failed",
        level="error",
        error_type=type(exc).__name__,
    )


__all__ = [
    "record_tex_pipeline_failure",
    "record_tex_resolution_outcomes",
    "record_tex_source_outcomes",
]
