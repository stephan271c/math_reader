"""Safe terminal stage records for optional TeX statement enrichment."""

from __future__ import annotations

import re

from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.tex_source import (
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
)
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.tex_source.contracts import TexExtractionResult


_SAFE_VERSION_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def tex_extraction_payload(
    result: TexExtractionResult | None,
) -> dict[str, object]:
    if result is None:
        return {"tex_statement_count": 0}
    return {
        "tex_statement_count": len(result.statements),
        "tex_extractor_version": f"schema-{result.schema_version}",
        "tex_source_status": result.status,
    }


def tex_aux_payload(result: TexExtractionResult | None) -> dict[str, object]:
    if result is None:
        return {
            "aux_status": "unavailable",
            "aux_available": False,
            "aux_attempt_count": 0,
            "aux_successful_engine": None,
            "aux_had_errors": False,
            "aux_label_mapping_count": 0,
            "aux_bibliography_mapping_count": 0,
        }
    aux = result.aux
    payload: dict[str, object] = {
        "aux_status": aux.status,
        "aux_available": aux.mappings_available,
        "aux_attempt_count": aux.attempt_count,
        "aux_successful_engine": aux.engine,
        "aux_had_errors": aux.had_errors,
        "aux_label_mapping_count": len(aux.label_to_display_number),
        "aux_bibliography_mapping_count": len(aux.bibliography_key_to_marker),
    }
    runner_profile = aux.metadata.get("runner_profile")
    compilation_profile = aux.metadata.get("compilation_profile")
    policy_version = aux.metadata.get("runner_policy_version")
    if runner_profile == TRUSTED_ARXIV_LOCAL_PROFILE:
        payload["aux_runner_profile"] = TRUSTED_ARXIV_LOCAL_PROFILE
        if isinstance(policy_version, str) and _SAFE_VERSION_TOKEN_RE.fullmatch(
            policy_version
        ):
            payload["aux_runner_policy_version"] = policy_version
    if (
        isinstance(compilation_profile, str)
        and compilation_profile.startswith(HISTORICAL_AUX_COMPILATION_PROFILE)
        and _SAFE_VERSION_TOKEN_RE.fullmatch(compilation_profile)
    ):
        payload["aux_compilation_profile"] = compilation_profile
    return payload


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
            message="TeX extraction skipped because source was unavailable.",
            level="warning",
            payload_json=tex_extraction_payload(None),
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
            message=f"TeX extraction {extract_status}.",
            level=(
                "error"
                if extract_status == "failed"
                else "warning"
                if tex_result.status in {"partial", "unavailable"}
                else "info"
            ),
            payload_json=tex_extraction_payload(tex_result),
        )

    aux_status = tex_result.aux.status if tex_result is not None else "unavailable"
    await recorder.record(
        stage="tex_aux",
        status=aux_status,
        message=f"TeX AUX enrichment {aux_status.replace('_', ' ')}.",
        level="info" if aux_status == "available" else "warning",
        payload_json=tex_aux_payload(tex_result),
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
            message="TeX/OCR statement reconciliation skipped.",
            level="warning",
        )
        await recorder.record(
            stage="tex_reference_projection",
            status="skipped",
            message="TeX statement reference projection skipped.",
            level="warning",
            payload_json={"projection_outcome": "no_tex"},
        )
        return
    if not isinstance(reconciliation, ReconciliationObservabilitySummary):
        raise ValueError(
            "TeX pipeline result is missing typed reconciliation provenance"
        )
    reconciliation_payload = reconciliation.reconciliation_event_payload()
    projection_payload = reconciliation.reference_projection_event_payload()

    await recorder.record(
        stage="tex_reconcile",
        status="completed",
        message="TeX/OCR statement reconciliation completed.",
        payload_json=reconciliation_payload,
    )

    await recorder.record(
        stage="tex_reference_projection",
        status="completed",
        message=(
            "TeX statement reference projection completed with skipped conflicts."
            if reconciliation.reference_projection_totals is not None
            and reconciliation.reference_projection_totals.skipped_conflicts
            else "TeX statement reference projection completed."
        ),
        level=(
            "warning"
            if reconciliation.reference_projection_totals is not None
            and reconciliation.reference_projection_totals.skipped_conflicts
            else "info"
        ),
        payload_json=projection_payload,
    )


async def record_tex_pipeline_failure(
    recorder: PipelineStageRecorder,
    *,
    stage: str,
    exc: Exception,
) -> None:
    if stage not in {"tex_extract", "tex_reconcile", "tex_reference_projection"}:
        raise ValueError("unsupported TeX pipeline failure stage")
    await recorder.record(
        stage=stage,
        status="failed",
        message=f"{stage.replace('_', ' ').title()} failed.",
        level="error",
        error_type=type(exc).__name__,
        error_message=None,
    )


__all__ = [
    "record_tex_pipeline_failure",
    "record_tex_resolution_outcomes",
    "record_tex_source_outcomes",
    "tex_aux_payload",
    "tex_extraction_payload",
]
