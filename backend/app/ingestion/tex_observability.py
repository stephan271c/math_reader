"""Safe terminal stage records for optional TeX statement enrichment."""

from __future__ import annotations

import re

from app.observability.contracts import JsonValue
from app.observability.stage_recorder import PipelineStageRecorder
from app.ingestion.tex_source import OptionalTexSourceFailure
from doc_processing.tex_source import (
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
)
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.tex_source.contracts import TexExtractionResult
from doc_processing.latex_utils.statements.types import ALL_ENV_NAMES


_SAFE_VERSION_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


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
        "tex_unsupported_syntax_count": sum(
            diagnostic.code == "unsupported_statement_declaration_syntax"
            for diagnostic in result.diagnostics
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
            "aux_had_errors": False,
        }
        if include_details:
            payload.update(
                {
                    "aux_attempt_count": 0,
                    "aux_successful_engine": None,
                    "aux_label_mapping_count": 0,
                    "aux_bibliography_mapping_count": 0,
                }
            )
        return payload
    aux = result.aux
    payload: dict[str, JsonValue] = {
        "aux_status": aux.status,
        "aux_available": aux.mappings_available,
        "aux_had_errors": aux.had_errors,
    }
    if not include_details:
        return payload
    payload.update(
        {
            "aux_attempt_count": aux.attempt_count,
            "aux_successful_engine": aux.engine,
            "aux_label_mapping_count": len(aux.label_to_display_number),
            "aux_bibliography_mapping_count": len(aux.bibliography_key_to_marker),
        }
    )
    authority_reasons = [
        statement.number_authority.reason for statement in result.statements
    ]
    payload.update(
        {
            "aux_statement_number_authoritative_count": authority_reasons.count(
                "authoritative"
            ),
            "aux_statement_number_non_primary_count": sum(
                authority_reasons.count(reason)
                for reason in ("non_primary_label", "ambiguous_primary_labels")
            ),
            "aux_statement_number_duplicate_count": authority_reasons.count(
                "duplicate_or_colliding_label"
            ),
            "aux_statement_number_retained_count": authority_reasons.count(
                "retained_source"
            ),
            "aux_statement_number_degraded_count": authority_reasons.count(
                "degraded_compile"
            ),
            "aux_statement_number_missing_mapping_count": authority_reasons.count(
                "missing_mapping"
            ),
            "aux_statement_number_noncanonical_count": authority_reasons.count(
                "noncanonical_number"
            ),
        }
    )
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

    aux_status = tex_result.aux.status if tex_result is not None else "unavailable"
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
