import pytest

from doc_processing.reconciliation.contracts import ProofDecision, ProofDecisionKind
from doc_processing.references.tex_overlay import build_tex_edges
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexProofCandidate,
)
from tests.doc_processing.references.test_tex_overlay import (
    _mention,
    _project,
    _reconciliation,
    _span,
    _target,
    _tex_result,
)


def _proof(proof_id: str = "proof-1") -> TexProofCandidate:
    return TexProofCandidate(
        proof_id=proof_id,
        raw_tex="Proof body",
        span=_span(80),
        source_order=3,
        title=None,
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
    )


def test_proof_origin_requires_compatible_reconciliation_decision() -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))

    with pytest.raises(ValueError, match="missing proof decision"):
        build_tex_edges(
            tex_result=tex_result,
            reconciliation=_reconciliation(tex_result, proof_decisions=()),
        )


def test_proof_edge_uses_reconciliation_owner_not_extraction_owner() -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))
    proof_decision = ProofDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id="tex-1",
            method="structural",
        ),
        owner_tex_index=1,
        decision="attached",
        owner_final_index=1,
        location_method="exact_tokens",
        proof_text_origin="ocr",
        markdown_start_offset=10,
        markdown_end_offset=20,
    )
    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_decisions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "projected"
    assert result.decisions[0].source_final_index == 1


@pytest.mark.parametrize(
    "decision_kind",
    [
        "ambiguous",
        "unmatched",
        "before_owner",
        "statement_overlap",
        "attachment_conflict",
        "owner_not_represented",
    ],
)
def test_proof_location_decisions_do_not_control_semantic_edge(
    decision_kind: ProofDecisionKind,
) -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))
    proof_decision = ProofDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id="tex-1",
            method="structural",
        ),
        owner_tex_index=1,
        decision=decision_kind,
        owner_final_index=1,
        location_method=None,
    )
    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_decisions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "projected"
    assert result.statements[1]["references"][0]["resolved_index"] == 0


def test_unresolved_proof_ownership_contributes_no_edge() -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))
    proof_decision = ProofDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
        owner_tex_index=None,
        decision="unmatched",
        owner_final_index=None,
        location_method=None,
    )

    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_decisions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "proof_not_accepted"
    assert all(not statement["references"] for statement in result.statements)
