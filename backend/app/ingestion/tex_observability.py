"""Safe terminal stage records for optional TeX statement enrichment."""

from __future__ import annotations

from collections.abc import Mapping
import re

from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.tex_source import TRUSTED_ARXIV_LOCAL_PROFILE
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
            "aux_label_mapping_count": 0,
            "aux_bibliography_mapping_count": 0,
        }
    aux = result.aux
    payload: dict[str, object] = {
        "aux_status": aux.status,
        "aux_label_mapping_count": len(aux.label_to_display_number),
        "aux_bibliography_mapping_count": len(aux.bibliography_key_to_marker),
    }
    runner_profile = aux.metadata.get("runner_profile")
    policy_version = aux.metadata.get("runner_policy_version")
    if runner_profile == TRUSTED_ARXIV_LOCAL_PROFILE:
        payload["aux_runner_profile"] = TRUSTED_ARXIV_LOCAL_PROFILE
        if isinstance(policy_version, str) and _SAFE_VERSION_TOKEN_RE.fullmatch(
            policy_version
        ):
            payload["aux_runner_policy_version"] = policy_version
    return payload


def reconciliation_payload(result: ReconciliationResult) -> dict[str, object]:
    proofs = [
        proof
        for statement_result in result.tex_results
        for proof in statement_result.proofs
    ] + list(result.unowned_proofs)
    return {
        "matcher_version": result.policy_version,
        "matched_statement_count": result.totals.matched,
        "proposed_recovered_statement_count": result.totals.proposed_recovered,
        "recovered_statement_count": result.totals.recovered,
        "ambiguous_statement_count": result.totals.ambiguous,
        "unmatched_statement_count": result.totals.unmatched,
        "invalid_statement_count": result.totals.invalid,
        "excluded_statement_count": result.totals.excluded,
        "proof_owned_count": sum(proof.owner_tex_id is not None for proof in proofs),
        "proof_located_count": sum(
            proof.markdown_start_offset is not None
            and proof.markdown_end_offset is not None
            for proof in proofs
        ),
        "proof_proposed_attachment_count": result.totals.proofs_proposed_attached,
        "proof_attached_count": result.totals.proofs_attached,
        "proof_already_complete_count": result.totals.proofs_already_complete,
        "proof_abstained_count": result.totals.proofs_abstained,
        "proof_ambiguous_count": sum(
            proof.classification == "ambiguous" for proof in proofs
        ),
        "proof_unowned_count": sum(proof.owner_tex_id is None for proof in proofs),
        "proof_before_owner_rejection_count": sum(
            proof.classification == "before_owner" for proof in proofs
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
        "invalid_mapping_count": totals.invalid_mappings,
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

    totals = reconciliation.get("totals")
    raw_tex_results = reconciliation.get("tex_results")
    tex_results = raw_tex_results if isinstance(raw_tex_results, list) else []
    unowned_proofs = reconciliation.get("unowned_proofs")
    proof_rows = [
        proof
        for statement in tex_results
        if isinstance(statement, Mapping)
        for proof in statement.get("proofs", [])
        if isinstance(statement.get("proofs"), list) and isinstance(proof, Mapping)
    ]
    if isinstance(unowned_proofs, list):
        proof_rows.extend(
            proof for proof in unowned_proofs if isinstance(proof, Mapping)
        )
    totals_mapping = totals if isinstance(totals, Mapping) else {}
    await recorder.record(
        stage="tex_reconcile",
        status="completed",
        message="TeX/OCR statement reconciliation completed.",
        payload_json={
            "matcher_version": reconciliation.get("policy_version"),
            "matched_statement_count": totals_mapping.get("matched", 0),
            "proposed_recovered_statement_count": totals_mapping.get(
                "proposed_recovered", 0
            ),
            "recovered_statement_count": totals_mapping.get("recovered", 0),
            "ambiguous_statement_count": totals_mapping.get("ambiguous", 0),
            "unmatched_statement_count": totals_mapping.get("unmatched", 0),
            "invalid_statement_count": totals_mapping.get("invalid", 0),
            "excluded_statement_count": totals_mapping.get("excluded", 0),
            "proof_owned_count": sum(
                proof.get("owner_tex_id") is not None for proof in proof_rows
            ),
            "proof_located_count": sum(
                proof.get("markdown_start_offset") is not None
                and proof.get("markdown_end_offset") is not None
                for proof in proof_rows
            ),
            "proof_proposed_attachment_count": totals_mapping.get(
                "proofs_proposed_attached", 0
            ),
            "proof_attached_count": totals_mapping.get("proofs_attached", 0),
            "proof_already_complete_count": totals_mapping.get(
                "proofs_already_complete", 0
            ),
            "proof_abstained_count": totals_mapping.get("proofs_abstained", 0),
            "proof_ambiguous_count": sum(
                proof.get("classification") == "ambiguous" for proof in proof_rows
            ),
            "proof_unowned_count": sum(
                proof.get("owner_tex_id") is None for proof in proof_rows
            ),
            "proof_before_owner_rejection_count": sum(
                proof.get("classification") == "before_owner" for proof in proof_rows
            ),
        },
    )

    projection = reconciliation.get("reference_projection")
    if not isinstance(projection, Mapping):
        raise ValueError(
            "TeX pipeline result is missing reference projection provenance"
        )
    projection_totals = projection.get("totals")
    projection_totals = (
        projection_totals if isinstance(projection_totals, Mapping) else {}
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
            "invalid_mapping_count": projection_totals.get("invalid_mappings", 0),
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
