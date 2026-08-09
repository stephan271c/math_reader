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
    truncated_tiers=frozenset(),
) -> ProofOwnerRequest:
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


def test_repeated_proof_content_contends_regardless_of_provider_order() -> None:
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
def test_equal_strength_overlapping_content_abstains_for_both(
    spans: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    scope = _scope("x" * 80)
    decisions = assign_part_local_proofs(
        (
            _request(1, scope=scope, candidate=_candidate(spans[0])),
            _request(2, scope=scope, candidate=_candidate(spans[1])),
        )
    )

    assert [decision.selected_candidate for decision in decisions] == [None, None]
    assert {decision.reason for decision in decisions} == {"proof_evidence_contended"}


def test_request_permutation_does_not_change_content_ownership() -> None:
    scope = _scope("x" * 100)
    requests = (
        _request(1, scope=scope, candidate=_candidate((10, 30))),
        _request(
            2,
            scope=scope,
            candidate=_candidate((20, 40), tier="fuzzy_fragment"),
        ),
        _request(3, scope=scope, candidate=_candidate((60, 80))),
    )

    def outcome(order):
        return {
            decision.owner_index: (
                None
                if decision.selected_candidate is None
                else decision.selected_candidate.span,
                decision.reason,
            )
            for decision in assign_part_local_proofs(order)
        }

    assert outcome(requests) == outcome(tuple(reversed(requests)))


def test_headings_alone_do_not_change_content_only_ownership() -> None:
    plain_scope = _scope("x" * 80, scope_id="plain")
    headed_text = "# Proof of Theorem 99\n" + ("x" * 80)
    headed_scope = _scope(headed_text, scope_id="headed")
    heading_end = headed_text.index("x")

    plain = assign_part_local_proofs(
        (
            _request(1, scope=plain_scope, candidate=_candidate((10, 40))),
            _request(2, scope=plain_scope, candidate=_candidate((20, 40))),
        )
    )
    headed = assign_part_local_proofs(
        (
            _request(
                1,
                scope=headed_scope,
                candidate=_candidate((heading_end + 10, heading_end + 40)),
            ),
            _request(
                2,
                scope=headed_scope,
                candidate=_candidate((heading_end + 20, heading_end + 40)),
            ),
        )
    )

    assert [(row.selected_candidate is None, row.reason) for row in plain] == [
        (row.selected_candidate is None, row.reason) for row in headed
    ]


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
            _request(1, scope=first_scope, candidate=strong),
            _request(2, scope=first_scope, candidate=weak),
            _request(3, scope=second_scope, candidate=weak),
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
            ),
            _request(2, scope=scope, candidate=stronger),
        )
    )

    assert tied.selected_candidate == released
    assert decisive.selected_candidate == stronger


def test_content_candidate_release_applies_after_stronger_winner_filters() -> None:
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
            ),
            _request(
                2,
                scope=scope,
                candidate=stronger,
                owner_span=None,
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
            _request(1, scope=scope, candidate=strongest),
            _request(2, scope=scope, candidate=middle),
            _request(3, scope=scope, candidate=weakest),
        )
    )

    assert first.selected_candidate == strongest
    assert second.selected_candidate is None
    assert second.reason == "proof_evidence_contended"
    assert third.selected_candidate == weakest
