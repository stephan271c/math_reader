from __future__ import annotations

import pytest

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
)
from doc_processing.extraction.proof_assignment import (
    ProofOwnerDecision,
    ProofOwnerRequest,
    assign_part_local_proofs,
)
from doc_processing.extraction.statement_offsets import (
    StatementRecoveryCandidate,
    StatementRecoveryCandidateResult,
    enumerate_statement_recovery_candidates,
)
from doc_processing.matching.evidence import collect_token_evidence


def _scope(text: str, *, scope_id: str = "part:one", document_start: int = 0):
    return PreparedStatementSearchContext().prepare_scope(
        scope_id=scope_id,
        raw_text=text,
        document_start=document_start,
    )


def _candidate(
    span: tuple[int, int],
    *,
    tier: str = "light_exact",
    strategy: str = "direct",
    truncated: bool = False,
) -> StatementRecoveryCandidate:
    evidence = collect_token_evidence(("proof", "body"), ("proof", "body"))
    return StatementRecoveryCandidate(
        span=span,
        method=(
            "exact_raw"
            if tier == "light_exact"
            else "exact_normalized"
            if tier == "token_exact"
            else "weak_interval"
        ),
        start_evidence=("raw_exact" if tier == "light_exact" else "normalized_token"),
        end_evidence=("raw_exact" if tier == "light_exact" else "normalized_token"),
        token_evidence=evidence,
        strategy=strategy,
        tier=tier,  # type: ignore[arg-type]
        document_start=0,
        fragment_shape=("internal" if tier == "fuzzy_fragment" else None),
        supported_token_count=evidence.ordered_match_count,
        candidate_precision=evidence.candidate_precision,
        tier_truncated=truncated,
    )


def _request(
    owner_index: int,
    *,
    scope,
    candidate: StatementRecoveryCandidate | None = None,
    candidates: tuple[StatementRecoveryCandidate, ...] | None = None,
    owner_span: tuple[int, int] | None = (0, 5),
    owner_type: str | None = "theorem",
    owner_label: str | None = None,
    truncated_tiers=frozenset(),
) -> ProofOwnerRequest:
    del owner_type, owner_label
    return ProofOwnerRequest(
        owner_index=owner_index,
        prepared_scope=scope,
        proof_text="proof body",
        owner_span=owner_span,
        candidate_result=StatementRecoveryCandidateResult(
            candidates
            if candidates is not None
            else (() if candidate is None else (candidate,)),
            truncated_tiers=truncated_tiers,
        ),
    )


def test_explicit_headings_assign_repeated_body_out_of_provider_order() -> None:
    proof = "The shared proof body establishes the result."
    text = (
        "# Theorem 1\nFirst statement.\n"
        f"# Proof of Theorem 1\n{proof}\n"
        "# Theorem 2\nSecond statement.\n"
        f"# Proof of Theorem 2\n{proof}"
    )
    scope = _scope(text)
    context = PreparedStatementSearchContext()
    candidates = enumerate_statement_recovery_candidates(
        scope, context.prepare_query(proof)
    )
    first_owner = text.index("First statement")
    second_owner = text.index("Second statement")
    requests = (
        ProofOwnerRequest(
            owner_index=2,
            prepared_scope=scope,
            proof_text=proof,
            owner_span=(second_owner, second_owner + len("Second statement.")),
            candidate_result=candidates,
        ),
        ProofOwnerRequest(
            owner_index=1,
            prepared_scope=scope,
            proof_text=proof,
            owner_span=(first_owner, first_owner + len("First statement.")),
            candidate_result=candidates,
        ),
    )

    second, first = assign_part_local_proofs(requests)

    assert second.selected_candidate is None
    assert first.selected_candidate is None
    assert second.reason == first.reason == "proof_evidence_contended"


@pytest.mark.parametrize("spans", [((10, 30), (15, 30)), ((10, 25), (20, 35))])
def test_equal_nested_or_partial_overlap_abstains_for_both(
    spans: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    scope = _scope("x" * 80)
    decisions = assign_part_local_proofs(
        (
            _request(1, scope=scope, candidate=_candidate(spans[0]), owner_label="1"),
            _request(2, scope=scope, candidate=_candidate(spans[1]), owner_label="2"),
        )
    )

    assert [decision.selected_candidate for decision in decisions] == [None, None]
    assert {decision.reason for decision in decisions} == {"proof_evidence_contended"}


def test_decimal_punctuation_heading_identifies_only_exact_owner() -> None:
    proof = "Proof body"
    text = f"# Proof of Theorem 4.5(a)\n{proof}"
    scope = _scope(text)
    span = (text.index(proof), text.index(proof) + len(proof))
    candidate = _candidate(span)

    punctuated, parent = assign_part_local_proofs(
        (
            _request(
                1,
                scope=scope,
                candidate=candidate,
                owner_span=None,
                owner_label="4.5(a)",
            ),
            _request(
                2,
                scope=scope,
                candidate=candidate,
                owner_span=None,
                owner_label="4.5",
            ),
        )
    )

    assert punctuated.selected_candidate is None
    assert parent.selected_candidate is None
    assert punctuated.reason == parent.reason == "proof_evidence_contended"


def test_decimal_heading_preserves_the_canonical_locator() -> None:
    proof = "Proof body"
    text = f"# Proof of Theorem 4.5\n{proof}"
    scope = _scope(text)
    span = (text.index(proof), text.index(proof) + len(proof))
    candidate = _candidate(span)

    exact, unrelated = assign_part_local_proofs(
        (
            _request(
                1, scope=scope, candidate=candidate, owner_span=None, owner_label="4.5"
            ),
            _request(
                2, scope=scope, candidate=candidate, owner_span=None, owner_label="45"
            ),
        )
    )

    assert exact.selected_candidate is None
    assert unrelated.selected_candidate is None
    assert exact.reason == unrelated.reason == "proof_evidence_contended"


def test_explicit_heading_is_decisive_for_nested_contention() -> None:
    text = "# Proof of Theorem 2\n" + ("x" * 80)
    scope = _scope(text)
    headed_start = text.index("x")
    headed = _candidate((headed_start, headed_start + 50))
    nested = _candidate((headed_start + 10, headed_start + 50))

    first, second = assign_part_local_proofs(
        (
            _request(
                1, scope=scope, candidate=nested, owner_span=None, owner_label="1"
            ),
            _request(
                2, scope=scope, candidate=headed, owner_span=None, owner_label="2"
            ),
        )
    )

    assert first.selected_candidate is None
    assert second.selected_candidate is None
    assert first.reason == second.reason == "proof_evidence_contended"


def test_truncated_selected_tier_cannot_claim_unique_ownership() -> None:
    scope = _scope("x" * 80)
    candidate = _candidate(
        (10, 30), tier="fuzzy_fragment", strategy="fuzzy_fragment_internal_6"
    )

    [decision] = assign_part_local_proofs(
        (
            _request(
                1,
                scope=scope,
                candidate=candidate,
                owner_label="1",
                truncated_tiers=frozenset({"fuzzy_fragment"}),
            ),
        )
    )

    assert decision.selected_candidate is None
    assert decision.reason == "proof_candidate_truncated"
    assert decision.candidate_truncated


def test_stronger_overlap_wins_and_parts_do_not_contend() -> None:
    first_scope = _scope("x" * 80, scope_id="part:first")
    second_scope = _scope("x" * 80, scope_id="part:second")
    strong = _candidate((10, 30))
    weak = _candidate(
        (15, 35), tier="fuzzy_fragment", strategy="fuzzy_fragment_internal_2"
    )

    strong_decision, weak_decision, other_part = assign_part_local_proofs(
        (
            _request(1, scope=first_scope, candidate=strong, owner_label="1"),
            _request(2, scope=first_scope, candidate=weak, owner_label="2"),
            _request(3, scope=second_scope, candidate=weak, owner_label="3"),
        )
    )

    assert strong_decision.selected_candidate == strong
    assert weak_decision.selected_candidate is None
    assert weak_decision.reason == "proof_evidence_contended"
    assert other_part.selected_candidate == weak


def test_fixed_winner_does_not_contend_with_another_part() -> None:
    first_scope = _scope("x" * 80, scope_id="part:first")
    second_scope = _scope("x" * 80, scope_id="part:second")
    candidate = _candidate((10, 30))
    fixed_request = _request(
        1,
        scope=first_scope,
        candidate=candidate,
        owner_label="1",
    )
    fixed_request = ProofOwnerRequest(
        owner_index=fixed_request.owner_index,
        prepared_scope=fixed_request.prepared_scope,
        proof_text=fixed_request.proof_text,
        owner_span=fixed_request.owner_span,
        candidate_result=fixed_request.candidate_result,
        fixed_decision=ProofOwnerDecision(1, candidate, "selected"),
    )

    fixed, other_part = assign_part_local_proofs(
        (
            fixed_request,
            _request(
                2,
                scope=second_scope,
                candidate=candidate,
                owner_label="2",
            ),
        )
    )

    assert fixed.selected_candidate == candidate
    assert other_part.selected_candidate == candidate


def test_fixed_winner_reserves_overlapping_evidence_in_same_part() -> None:
    scope = _scope("x" * 80)
    fixed_candidate = _candidate((10, 30))
    fallback_candidate = _candidate((20, 40))
    fixed_request = _request(1, scope=scope, candidate=fixed_candidate)
    fixed_decision = ProofOwnerDecision(1, fixed_candidate, "selected", tie_count=1)

    fixed, fallback = assign_part_local_proofs(
        (
            ProofOwnerRequest(
                owner_index=fixed_request.owner_index,
                prepared_scope=fixed_request.prepared_scope,
                proof_text=fixed_request.proof_text,
                owner_span=fixed_request.owner_span,
                candidate_result=fixed_request.candidate_result,
                fixed_decision=fixed_decision,
            ),
            _request(2, scope=scope, candidate=fallback_candidate),
        )
    )

    assert fixed is fixed_decision
    assert fallback.selected_candidate is None
    assert fallback.reason == "proof_evidence_contended"


def test_fixed_abstention_is_not_searched_again() -> None:
    scope = _scope("x" * 80)
    candidate = _candidate((10, 30))
    request = _request(1, scope=scope, candidate=candidate)
    abstention = ProofOwnerDecision(1, None, "proof_candidate_ambiguous", tie_count=2)

    [decision] = assign_part_local_proofs(
        (
            ProofOwnerRequest(
                owner_index=request.owner_index,
                prepared_scope=request.prepared_scope,
                proof_text=request.proof_text,
                owner_span=request.owner_span,
                candidate_result=request.candidate_result,
                fixed_decision=abstention,
            ),
        )
    )

    assert decision is abstention


def test_stronger_owner_releases_other_owners_tied_compatible_candidate() -> None:
    scope = _scope("x" * 120)
    shared = _candidate((10, 30), tier="fuzzy_fragment")
    released = _candidate((50, 70), tier="fuzzy_fragment")
    stronger = _candidate((10, 30))

    tied, decisive = assign_part_local_proofs(
        (
            _request(
                1,
                scope=scope,
                candidates=(shared, released),
                owner_label="1",
            ),
            _request(2, scope=scope, candidate=stronger, owner_label="2"),
        )
    )

    assert tied.selected_candidate == released
    assert decisive.selected_candidate == stronger


def test_heading_preference_applies_after_stronger_winner_filters_candidates() -> None:
    text = "# Proof of Theorem 1\n" + ("x" * 30) + "\nNeutral\n" + ("y" * 20)
    scope = _scope(text)
    first_start = text.index("x")
    second_start = text.index("y")
    headed = _candidate((first_start, first_start + 20), tier="fuzzy_fragment")
    unheaded = _candidate((second_start, second_start + 20), tier="fuzzy_fragment")
    stronger = _candidate((0, first_start + 20))

    released, winner = assign_part_local_proofs(
        (
            _request(
                1,
                scope=scope,
                candidates=(headed, unheaded),
                owner_span=None,
                owner_label="1",
            ),
            _request(
                2,
                scope=scope,
                candidate=stronger,
                owner_span=None,
                owner_label="2",
            ),
        )
    )

    assert winner.selected_candidate == stronger
    assert released.selected_candidate == unheaded


def test_rejected_middle_proposal_does_not_eliminate_compatible_weaker_owner() -> None:
    scope = _scope("x" * 120)
    strongest = _candidate((10, 30))
    middle = _candidate((20, 45), tier="two_sided")
    weakest = _candidate((40, 60), tier="exact_fragment")

    first, second, third = assign_part_local_proofs(
        (
            _request(1, scope=scope, candidate=strongest, owner_label="1"),
            _request(2, scope=scope, candidate=middle, owner_label="2"),
            _request(3, scope=scope, candidate=weakest, owner_label="3"),
        )
    )

    assert first.selected_candidate == strongest
    assert second.selected_candidate is None
    assert second.reason == "proof_evidence_contended"
    assert third.selected_candidate == weakest


def test_explicit_heading_rejects_nonowner_when_named_owner_has_no_proof() -> None:
    proof = "Proof body"
    text = f"# Proof of Theorem 1\n{proof}"
    scope = _scope(text)
    candidate = _candidate((text.index(proof), text.index(proof) + len(proof)))

    named_without_proof, other = assign_part_local_proofs(
        (
            _request(
                1,
                scope=scope,
                candidates=(),
                owner_span=None,
                owner_label="1",
            ),
            _request(
                2,
                scope=scope,
                candidate=candidate,
                owner_span=None,
                owner_label="2",
            ),
        )
    )

    assert named_without_proof.selected_candidate is None
    assert other.selected_candidate == candidate
    assert other.reason == "selected"


def test_duplicate_canonical_heading_identity_abstains() -> None:
    proof = "Proof body"
    text = f"# Proof of Theorem 4.5(a)\n{proof}"
    scope = _scope(text)
    candidate = _candidate((text.index(proof), text.index(proof) + len(proof)))

    first, duplicate = assign_part_local_proofs(
        (
            _request(
                1,
                scope=scope,
                candidate=candidate,
                owner_span=None,
                owner_label="4.5(a)",
            ),
            _request(
                2,
                scope=scope,
                candidates=(),
                owner_span=None,
                owner_label="4.5(a)",
            ),
        )
    )

    assert first.selected_candidate == candidate
    assert first.reason == "selected"
    assert duplicate.selected_candidate is None
