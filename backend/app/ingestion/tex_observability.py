"""Safe terminal stage records for optional TeX statement enrichment."""

from __future__ import annotations

from collections.abc import Mapping
import re

from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.tex_source import (
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.references.tex_overlay import TexReferenceProjectionResult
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


def reconciliation_payload(result: ReconciliationResult) -> dict[str, object]:
    proofs = result.proof_decisions
    decisions = result.statement_decisions
    return {
        "matcher_version": result.policy_version,
        "matched_statement_count": sum(row.decision == "matched" for row in decisions),
        "recovered_statement_count": sum(
            row.decision == "recovered" and row.final_index is not None
            for row in decisions
        ),
        "ambiguous_statement_count": sum(
            row.decision == "ambiguous" for row in decisions
        ),
        "unmatched_statement_count": sum(
            row.decision == "unmatched" for row in decisions
        ),
        "invalid_statement_count": sum(row.decision == "invalid" for row in decisions),
        "proof_owned_count": sum(proof.owner_tex_id is not None for proof in proofs),
        "proof_located_count": sum(
            proof.markdown_start_offset is not None
            and proof.markdown_end_offset is not None
            for proof in proofs
        ),
        "proof_attached_count": sum(proof.decision == "attached" for proof in proofs),
        "proof_already_complete_count": sum(
            proof.decision == "already_complete" for proof in proofs
        ),
        "proof_abstained_count": sum(not proof.accepted for proof in proofs),
        "proof_ambiguous_count": sum(proof.decision == "ambiguous" for proof in proofs),
        "proof_unowned_count": sum(proof.owner_tex_id is None for proof in proofs),
        "proof_before_owner_rejection_count": sum(
            proof.decision == "before_owner" for proof in proofs
        ),
    }


def reference_projection_payload(
    result: TexReferenceProjectionResult,
) -> dict[str, object]:
    totals = result.totals
    return {
        "reference_mention_count": totals.mentions_considered,
        "reference_eligible_count": totals.eligible_statement_edges,
        "reference_corroborated_count": totals.corroborated_existing_edges,
        "reference_projected_count": totals.newly_projected_edges,
        "reference_conflict_count": totals.conflicts,
        "reference_self_target_count": totals.self_targets_dropped,
        "non_statement_target_count": totals.non_statement_targets_dropped,
        "missing_or_excluded_target_count": totals.missing_or_excluded_targets,
    }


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
    reconciliation: Mapping[str, object] | None,
) -> None:
    """Record reconciliation/projection terminal outcomes from the safe sidecar."""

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
        )
        return
    if reconciliation is None:
        raise ValueError("TeX pipeline result is missing reconciliation provenance")

    statement_counts = reconciliation.get("statement_counts")
    proof_counts = reconciliation.get("proof_counts")
    if not isinstance(statement_counts, Mapping) or not isinstance(
        proof_counts, Mapping
    ):
        raise ValueError(
            "TeX pipeline result has invalid bounded reconciliation counts"
        )

    await recorder.record(
        stage="tex_reconcile",
        status="completed",
        message="TeX/OCR statement reconciliation completed.",
        payload_json={
            "matcher_version": reconciliation.get("policy_version"),
            "matched_statement_count": statement_counts.get("matched", 0),
            "recovered_statement_count": statement_counts.get("recovered", 0),
            "ambiguous_statement_count": statement_counts.get("ambiguous", 0),
            "unmatched_statement_count": statement_counts.get("unmatched", 0),
            "invalid_statement_count": statement_counts.get("invalid", 0),
            "proof_owned_count": proof_counts.get("owned", 0),
            "proof_located_count": proof_counts.get("located", 0),
            "proof_attached_count": proof_counts.get("attached", 0),
            "proof_already_complete_count": proof_counts.get("already_complete", 0),
            "proof_abstained_count": proof_counts.get("abstained", 0),
            "proof_ambiguous_count": proof_counts.get("ambiguous", 0),
            "proof_unowned_count": proof_counts.get("unowned", 0),
            "proof_before_owner_rejection_count": proof_counts.get("before_owner", 0),
        },
    )

    projection_totals = reconciliation.get("reference_projection_totals")
    if not isinstance(projection_totals, Mapping):
        raise ValueError(
            "TeX pipeline result is missing reference projection provenance"
        )
    await recorder.record(
        stage="tex_reference_projection",
        status="completed",
        message="TeX statement reference projection completed.",
        payload_json={
            "reference_mention_count": projection_totals.get("mentions_considered", 0),
            "reference_eligible_count": projection_totals.get(
                "eligible_statement_edges", 0
            ),
            "reference_corroborated_count": projection_totals.get(
                "corroborated_existing_edges", 0
            ),
            "reference_projected_count": projection_totals.get(
                "newly_projected_edges", 0
            ),
            "reference_conflict_count": projection_totals.get("conflicts", 0),
            "reference_self_target_count": projection_totals.get(
                "self_targets_dropped", 0
            ),
            "non_statement_target_count": projection_totals.get(
                "non_statement_targets_dropped", 0
            ),
            "missing_or_excluded_target_count": projection_totals.get(
                "missing_or_excluded_targets", 0
            ),
        },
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
    "reconciliation_payload",
    "record_tex_pipeline_failure",
    "record_tex_resolution_outcomes",
    "record_tex_source_outcomes",
    "reference_projection_payload",
    "tex_aux_payload",
    "tex_extraction_payload",
]
