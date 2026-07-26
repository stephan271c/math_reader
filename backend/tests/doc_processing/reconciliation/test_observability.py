from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.matching.content import ContentMatchScores

from doc_processing.reconciliation.contracts import (
    RECONCILIATION_POLICY_VERSION,
    ProofDecision,
    ReconciliationResult,
    StatementDecision,
    StatementFidelityDecision,
)
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementDecisionCounts,
)
from doc_processing.references.tex_overlay import (
    TexReferenceProjectionResult,
    TexReferenceProjectionTotals,
)
from doc_processing.tex_source.contracts import ProofOwnershipResolution


def _statement(index: int) -> dict[str, object]:
    return {
        "type": "Theorem",
        "author_label": str(index + 1),
        "system_number": str(index + 1),
        "inferred": False,
        "statement": f"Statement {index + 1} has enough content.",
        "proof": None,
        "equations": [],
        "references": [],
        "index": index,
        "part_file": "part.json",
        "part_statement_index": index,
    }


def _ownership(owner: str | None) -> ProofOwnershipResolution:
    if owner is None:
        return ProofOwnershipResolution(status="none", claim_kind="none")
    return ProofOwnershipResolution(
        status="resolved",
        claim_kind="structural",
        owner_statement_id=owner,
        method="structural",
    )


def _reconciliation_result() -> ReconciliationResult:
    decisions = (
        StatementDecision(0, "tex-0", "matched", 0, 0, "exact", "theorem"),
        StatementDecision(
            1,
            "tex-1",
            "recovered",
            1,
            None,
            "recovery:heading",
            "theorem",
            markdown_start_offset=20,
            markdown_end_offset=30,
        ),
        StatementDecision(2, "tex-2", "ambiguous", None, None, None, "theorem"),
        StatementDecision(3, "tex-3", "unmatched", None, None, None, "theorem"),
        StatementDecision(4, "tex-4", "invalid", None, None, None, "theorem"),
    )
    proofs = (
        ProofDecision(
            "proof-attached",
            _ownership("tex-0"),
            0,
            "attached",
            0,
            "heading",
            markdown_start_offset=31,
            markdown_end_offset=40,
        ),
        ProofDecision(
            "proof-complete",
            _ownership("tex-1"),
            1,
            "already_complete",
            1,
            None,
        ),
        ProofDecision(
            "proof-ambiguous",
            _ownership(None),
            None,
            "ambiguous",
            None,
            None,
        ),
        ProofDecision(
            "proof-unmatched",
            _ownership(None),
            None,
            "unmatched",
            None,
            None,
        ),
        ProofDecision(
            "proof-before",
            _ownership("tex-0"),
            0,
            "before_owner",
            0,
            "heading",
            markdown_start_offset=10,
            markdown_end_offset=15,
        ),
        ProofDecision(
            "proof-overlap",
            _ownership("tex-0"),
            0,
            "statement_overlap",
            0,
            "heading",
            markdown_start_offset=15,
            markdown_end_offset=25,
        ),
        ProofDecision(
            "proof-conflict",
            _ownership("tex-0"),
            0,
            "attachment_conflict",
            0,
            None,
        ),
        ProofDecision(
            "proof-owner-missing",
            _ownership("tex-2"),
            2,
            "owner_not_represented",
            None,
            None,
        ),
    )
    return ReconciliationResult(
        statements=(_statement(0), _statement(1)),  # type: ignore[arg-type]
        statement_text_origins=("llm", "ocr"),
        tex_to_final_index=((0, 0), (1, 1)),
        statement_decisions=decisions,
        fidelity_decisions=(
            StatementFidelityDecision(
                tex_index=0,
                tex_id="tex-0",
                llm_index=0,
                final_index=0,
                outcome="equivalent",
                action="keep_llm",
                final_text_origin="llm",
                reason_codes=("fixture",),
                tex_llm_scores=ContentMatchScores(4, 1, 1, 1),
                tex_source_tree_hash="fixture-hash",
            ),
        ),
        proof_decisions=proofs,
    )


def _projection_result() -> TexReferenceProjectionResult:
    return TexReferenceProjectionResult(
        statements=(),
        decisions=(),
        totals=TexReferenceProjectionTotals(8, 7, 6, 5, 4, 3, 2, 1),
    )


def test_summary_derives_exact_counts_and_compatibility_payload() -> None:
    summary = ReconciliationObservabilitySummary.from_results(
        _reconciliation_result(), projection=_projection_result()
    )

    assert summary.to_payload() == {
        "policy_version": RECONCILIATION_POLICY_VERSION,
        "statement_counts": {
            "matched": 1,
            "recovered": 1,
            "ambiguous": 1,
            "unmatched": 1,
            "invalid": 1,
        },
        "proof_counts": {
            "owned": 6,
            "located": 3,
            "attached": 1,
            "already_complete": 1,
            "abstained": 6,
            "ambiguous": 1,
            "unowned": 2,
            "before_owner": 1,
        },
        "fidelity_counts": {
            "equivalent": 1,
            "llm_incomplete_ocr_complete": 0,
            "ocr_incomplete_tex_complete": 0,
            "local_content_conflict": 0,
            "ambiguous": 0,
            "not_evaluable": 0,
            "replaced_from_ocr": 0,
            "replaced_from_tex": 0,
            "abstained": 0,
        },
        "reference_projection_totals": {
            "mentions_considered": 8,
            "eligible_statement_edges": 7,
            "corroborated_existing_edges": 6,
            "newly_projected_edges": 5,
            "conflicts": 4,
            "self_targets_dropped": 3,
            "non_statement_targets_dropped": 2,
            "missing_or_excluded_targets": 1,
            "equation_targets_retained": 0,
        },
    }
    assert summary.reconciliation_event_payload() == {
        "matcher_version": RECONCILIATION_POLICY_VERSION,
        "matched_statement_count": 1,
        "recovered_statement_count": 1,
        "ambiguous_statement_count": 1,
        "unmatched_statement_count": 1,
        "invalid_statement_count": 1,
        "proof_owned_count": 6,
        "proof_located_count": 3,
        "proof_attached_count": 1,
        "proof_already_complete_count": 1,
        "proof_abstained_count": 6,
        "proof_ambiguous_count": 1,
        "proof_unowned_count": 2,
        "proof_before_owner_rejection_count": 1,
        "fidelity_equivalent_count": 1,
        "fidelity_llm_incomplete_ocr_complete_count": 0,
        "fidelity_ocr_incomplete_tex_complete_count": 0,
        "fidelity_conflict_count": 0,
        "fidelity_ambiguous_count": 0,
        "fidelity_not_evaluable_count": 0,
        "fidelity_ocr_replacement_count": 0,
        "fidelity_tex_replacement_count": 0,
        "fidelity_abstained_count": 0,
    }
    assert summary.reference_projection_event_payload() == {
        "reference_mention_count": 8,
        "reference_eligible_count": 7,
        "reference_corroborated_count": 6,
        "reference_projected_count": 5,
        "reference_conflict_count": 4,
        "reference_self_target_count": 3,
        "non_statement_target_count": 2,
        "missing_or_excluded_target_count": 1,
    }


@pytest.mark.parametrize("value", [True, -1, "1", 1.0])
def test_typed_counts_reject_invalid_values(value: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        StatementDecisionCounts(value, 0, 0, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        ProofDecisionCounts(value, 0, 0, 0, 0, 0, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        TexReferenceProjectionTotals(value, 0, 0, 0, 0, 0, 0, 0)  # type: ignore[arg-type]


def test_summary_rejects_unsupported_policy_and_missing_projection() -> None:
    summary = ReconciliationObservabilitySummary.from_results(
        _reconciliation_result(), projection=None
    )

    with pytest.raises(ValueError, match="policy version"):
        replace(summary, policy_version="renamed-policy")
    with pytest.raises(ValueError, match="no reference projection"):
        summary.reference_projection_event_payload()


def test_count_contract_rejects_missing_or_extra_fields() -> None:
    with pytest.raises(TypeError):
        StatementDecisionCounts(0, 0, 0, 0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        StatementDecisionCounts(0, 0, 0, 0, 0, extra=0)  # type: ignore[call-arg]
