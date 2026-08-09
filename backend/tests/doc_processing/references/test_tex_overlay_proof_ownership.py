import pytest

from doc_processing.reconciliation.contracts import TexProofAdmissionDecision
from doc_processing.references.tex_overlay import build_tex_edges
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexProofCandidate,
)
from tests.doc_processing.references.tex_overlay_scenarios import (
    project_overlay as _project,
    reconciliation_result as _reconciliation,
    reference_mention as _mention,
    reference_target as _target,
    source_span as _span,
    tex_extraction_result as _tex_result,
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
            reconciliation=_reconciliation(tex_result, proof_admissions=()),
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
    proof_decision = TexProofAdmissionDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id="tex-1",
            method="structural",
        ),
        owner_tex_index=1,
        owner_final_index=1,
        status="usable",
        reason="usable",
    )
    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_admissions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "projected"
    assert result.decisions[0].source_final_index == 1


def test_ignored_proof_admission_contributes_no_semantic_edge() -> None:
    target = _target(0)
    proof = _proof()
    mention = _mention(
        source=1,
        target=target,
        owner_kind="proof",
        owner_id=proof.proof_id,
    )
    tex_result = _tex_result(mention, targets=(target,), proofs=(proof,))
    proof_decision = TexProofAdmissionDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id="tex-1",
            method="structural",
        ),
        owner_tex_index=1,
        owner_final_index=1,
        status="ignored",
        reason="projection_not_exact",
    )
    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_admissions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "proof_not_accepted"
    assert not result.statements[1]["references"]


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
    proof_decision = TexProofAdmissionDecision(
        proof_id=proof.proof_id,
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
        owner_tex_index=None,
        owner_final_index=None,
        status="ignored",
        reason="unresolved_owner",
    )

    result = _project(
        tex_result,
        reconciliation=_reconciliation(tex_result, proof_admissions=(proof_decision,)),
    )

    assert result.decisions[0].decision == "proof_not_accepted"
    assert all(not statement["references"] for statement in result.statements)
