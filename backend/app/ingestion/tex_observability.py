"""Safe terminal stage records for optional TeX statement enrichment."""

from __future__ import annotations

from app.observability.contracts import JsonValue
from app.observability.stage_recorder import PipelineStageRecorder
from app.ingestion.tex_source import OptionalTexSourceFailure
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.tex_source.contracts import TexExtractionResult
from doc_processing.latex_utils.statements.types import ALL_ENV_NAMES


def tex_extraction_diagnostic_fields(
    result: TexExtractionResult | None,
    *,
    include_details: bool = True,
) -> dict[str, JsonValue]:
    if result is None:
        return {"tex_statement_count": 0}
    payload: dict[str, JsonValue] = {
        "tex_statement_count": len(result.statements),
        "tex_source_status": result.status,
        "tex_proof_count": len(result.proof_candidates),
        "tex_source_order": (
            "compiler_trace" if result.compilation.traced else "static_graph"
        ),
        "tex_reference_linked_count": sum(
            mention.resolution_status == "linked"
            for mention in result.reference_mentions
        ),
        "tex_reference_unlinked_count": sum(
            mention.resolution_status == "unlinked"
            for mention in result.reference_mentions
        ),
        "tex_reference_ambiguous_count": sum(
            mention.resolution_status == "ambiguous"
            for mention in result.reference_mentions
        ),
        "tex_custom_environment_count": sum(
            (statement.source_environment or "") not in ALL_ENV_NAMES
            for statement in result.statements
        ),
        "tex_exact_type_decision_count": sum(
            statement.type_mapping == "exact" for statement in result.statements
        ),
        "tex_alias_type_decision_count": sum(
            statement.type_mapping == "alias" for statement in result.statements
        ),
        "tex_neutral_type_decision_count": sum(
            statement.type_mapping == "neutral" for statement in result.statements
        ),
        "tex_unresolved_dependency_count": sum(
            diagnostic.code
            in {
                "dependency_dynamic_path",
                "dependency_missing",
                "dependency_unsafe_path",
                "source_symlink_ignored",
            }
            for diagnostic in result.diagnostics
        ),
        "tex_unsupported_syntax_count": (
            result.unsupported_statement_declaration_count
        ),
    }
    if include_details:
        payload["tex_extractor_version"] = f"schema-{result.schema_version}"
    return payload


def tex_aux_diagnostic_fields(
    result: TexExtractionResult | None,
    *,
    include_details: bool = True,
) -> dict[str, JsonValue]:
    if result is None:
        payload: dict[str, JsonValue] = {
            "aux_status": "unavailable",
            "aux_available": False,
        }
        if include_details:
            payload.update(
                {
                    "aux_label_mapping_count": 0,
                    "aux_bibliography_mapping_count": 0,
                    "aux_warning_codes": [],
                }
            )
        return payload
    aux = result.compilation
    payload: dict[str, JsonValue] = {
        "aux_status": "available" if aux.mappings_available else "unavailable",
        "aux_available": aux.mappings_available,
    }
    if not include_details:
        return payload
    payload.update(
        {
            "aux_label_mapping_count": len(aux.label_to_display_number),
            "aux_bibliography_mapping_count": len(aux.bibliography_key_to_marker),
            "aux_warning_codes": list(aux.warning_codes),
        }
    )
    return payload


async def record_tex_source_outcomes(
    recorder: PipelineStageRecorder,
    *,
    tex_result: TexExtractionResult | None,
    verbose: bool,
) -> None:
    """Record source parsing and AUX outcomes without source text or logs."""

    if tex_result is None:
        await recorder.record(
            stage="tex_extract",
            status="skipped",
            message="TeX extraction skipped because source was unavailable.",
            level="warning",
            fields=tex_extraction_diagnostic_fields(
                None,
                include_details=verbose,
            ),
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
            fields=tex_extraction_diagnostic_fields(
                tex_result,
                include_details=verbose,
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
        message=f"TeX AUX enrichment {aux_status.replace('_', ' ')}.",
        level="info" if aux_status == "available" else "warning",
        fields=tex_aux_diagnostic_fields(
            tex_result,
            include_details=verbose,
        ),
    )


async def record_tex_resolution_outcomes(
    recorder: PipelineStageRecorder,
    *,
    tex_result: TexExtractionResult | None,
    reconciliation: ReconciliationObservabilitySummary,
    verbose: bool,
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
            fields={"projection_outcome": "no_tex"},
        )
        return
    if not isinstance(reconciliation, ReconciliationObservabilitySummary):
        raise ValueError(
            "TeX pipeline result is missing typed reconciliation provenance"
        )
    reconciliation_payload = reconciliation.reconciliation_diagnostic_fields(
        include_details=verbose
    )
    projection_payload = reconciliation.reference_projection_diagnostic_fields(
        include_details=verbose
    )

    await recorder.record(
        stage="tex_reconcile",
        status="completed",
        message="TeX/OCR statement reconciliation completed.",
        fields=reconciliation_payload,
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
        fields=projection_payload,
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
        fields: dict[str, JsonValue] = {
            "tex_degraded_to_ocr_llm_only_count": 1,
            "tex_optional_failure_reason": exc.reason,
        }
        if exc.source_status is not None:
            fields["tex_source_status"] = exc.source_status
        if exc.diagnostic_codes:
            fields["tex_source_diagnostic_codes"] = list(exc.diagnostic_codes)
        await recorder.record(
            stage=stage,
            status="degraded",
            message="TeX extraction degraded to OCR/LLM-only processing.",
            level="warning",
            fields=fields,
        )
        return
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
    "tex_aux_diagnostic_fields",
    "tex_extraction_diagnostic_fields",
]
