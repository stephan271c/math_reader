"""Pure part-local ownership for prepared proof-location candidates.

Candidate preparation is shared with statement location.  This module adds only
proof-specific scope, ambiguity, and overlap policy; it does not publish offsets
or geometry.  OCR text is location evidence only: headings never establish or
rank semantic proof ownership.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .prepared_statement_search import PreparedStatementSearchScope
from .statement_offsets import (
    StatementRecoveryCandidate,
    StatementRecoveryCandidateResult,
)


ProofCandidateDirection = Literal["preceding", "following", "overlap", "unanchored"]

_OWNER_LOOKBACK_CHARS = 20_000
_TIER_STRENGTH = {
    "light_exact": 6,
    # Both complete exact profiles participate in one occurrence union.  A
    # token-normalized occurrence must remain a real ambiguity peer of a raw
    # occurrence at a different span.
    "token_exact": 6,
    "two_sided": 4,
    "semi_global": 3,
    "exact_fragment": 2,
    "fuzzy_fragment": 1,
}
_LIGHT_STRATEGY_STRENGTH = {
    "direct": 0,
    "case_insensitive_direct": 0,
    "compact_whitespace": 0,
}


@dataclass(frozen=True, slots=True)
class ProofOwnerRequest:
    """One proof row and its candidates in its originating prepared part."""

    owner_index: int
    prepared_scope: PreparedStatementSearchScope
    proof_text: str
    owner_span: tuple[int, int] | None
    candidate_result: StatementRecoveryCandidateResult
    outside_part_occurrence_count: int = 0
    fixed_decision: ProofOwnerDecision | None = None

    def __post_init__(self) -> None:
        if self.owner_span is not None and (
            self.owner_span[0] < 0 or self.owner_span[0] >= self.owner_span[1]
        ):
            raise ValueError("proof owner span must be ordered and non-negative")
        if self.outside_part_occurrence_count < 0:
            raise ValueError("outside-part occurrence count must be non-negative")
        if (
            self.fixed_decision is not None
            and self.fixed_decision.owner_index != self.owner_index
        ):
            raise ValueError("fixed proof decision must belong to its request owner")


@dataclass(frozen=True, slots=True)
class ProofOwnerDecision:
    """The selected typed candidate, or a bounded abstention diagnostic."""

    owner_index: int
    selected_candidate: StatementRecoveryCandidate | None
    reason: str
    tie_count: int = 0
    candidate_truncated: bool = False
    direction: ProofCandidateDirection | None = None
    distance: int | None = None


@dataclass(frozen=True, slots=True)
class _Proposal:
    request: ProofOwnerRequest
    candidate: StatementRecoveryCandidate
    evidence_key: tuple[int, int, int, float, float, int]
    direction: ProofCandidateDirection
    distance: int | None


@dataclass(frozen=True, slots=True)
class _OwnerProposals:
    request: ProofOwnerRequest
    proposals: tuple[_Proposal, ...]


def _scope_key(
    scope: PreparedStatementSearchScope,
) -> tuple[str, int, int]:
    return scope.scope_id, scope.document_start, scope.document_end


def _evidence_key(
    candidate: StatementRecoveryCandidate,
) -> tuple[int, int, int, float, float, int]:
    evidence = candidate.token_evidence
    edits = evidence.edits
    tier_strength = _TIER_STRENGTH[candidate.tier]
    if candidate.tier == "semi_global" and candidate.method != "aligned_two_sided":
        tier_strength = 0
    return (
        tier_strength,
        _LIGHT_STRATEGY_STRENGTH.get(candidate.strategy, 0),
        -(edits.insertions + edits.deletions + edits.substitutions),
        evidence.source_recall,
        evidence.candidate_precision,
        evidence.ordered_match_count,
    )


def _direction(
    request: ProofOwnerRequest, candidate: StatementRecoveryCandidate
) -> tuple[ProofCandidateDirection, int | None]:
    if request.owner_span is None:
        return "unanchored", None
    owner_start = request.owner_span[0] - request.prepared_scope.document_start
    owner_end = request.owner_span[1] - request.prepared_scope.document_start
    if candidate.span[1] <= owner_start:
        return "preceding", owner_start - candidate.span[1]
    if candidate.span[0] >= owner_end:
        return "following", candidate.span[0] - owner_end
    return "overlap", 0


def _spans_overlap(
    left: StatementRecoveryCandidate, right: StatementRecoveryCandidate
) -> bool:
    return (
        left.document_span[0] < right.document_span[1]
        and right.document_span[0] < left.document_span[1]
    )


def _eligible_candidates(
    request: ProofOwnerRequest,
) -> tuple[StatementRecoveryCandidate, ...]:
    scope = request.prepared_scope
    if request.owner_span is None:
        search_start = 0
    elif not (
        scope.document_start
        <= request.owner_span[0]
        < request.owner_span[1]
        <= scope.document_end
    ):
        return ()
    else:
        search_start = max(
            0,
            request.owner_span[0] - scope.document_start - _OWNER_LOOKBACK_CHARS,
        )
    return tuple(
        candidate
        for candidate in request.candidate_result.candidates
        if search_start <= candidate.span[0] < candidate.span[1] <= len(scope.raw_text)
    )


def _initial_proposals(
    request: ProofOwnerRequest,
) -> tuple[_OwnerProposals | None, ProofOwnerDecision | None]:
    eligible = _eligible_candidates(request)
    if request.owner_span is not None and not (
        request.prepared_scope.document_start
        <= request.owner_span[0]
        < request.owner_span[1]
        <= request.prepared_scope.document_end
    ):
        return None, ProofOwnerDecision(
            request.owner_index, None, "proof_owner_outside_part"
        )
    if not eligible:
        if request.candidate_result.candidates:
            reason = "proof_outside_owner_window"
            tie_count = len(request.candidate_result.candidates)
        elif request.outside_part_occurrence_count:
            reason = "proof_cross_part_mismatch"
            tie_count = request.outside_part_occurrence_count
        elif request.owner_span is None:
            reason = "proof_owner_unlocated"
            tie_count = 0
        else:
            reason = "proof_unlocated"
            tie_count = 0
        return None, ProofOwnerDecision(
            request.owner_index, None, reason, tie_count=tie_count
        )

    by_span: dict[tuple[int, int], StatementRecoveryCandidate] = {}
    for candidate in eligible:
        current = by_span.get(candidate.span)
        if current is None or _evidence_key(candidate) > _evidence_key(current):
            by_span[candidate.span] = candidate

    if not by_span:
        return None, ProofOwnerDecision(
            request.owner_index,
            None,
            "proof_unlocated",
            tie_count=len(eligible),
        )
    strongest = max(_evidence_key(candidate) for candidate in by_span.values())
    best = [
        candidate
        for candidate in by_span.values()
        if _evidence_key(candidate) == strongest
    ]
    truncated = any(
        candidate.tier_truncated
        or candidate.tier in request.candidate_result.truncated_tiers
        for candidate in best
    )
    if truncated:
        return None, ProofOwnerDecision(
            request.owner_index,
            None,
            "proof_candidate_truncated",
            tie_count=len(best),
            candidate_truncated=True,
        )
    proposals: list[_Proposal] = []
    for candidate in sorted(best, key=lambda item: item.span):
        direction, distance = _direction(request, candidate)
        proposals.append(
            _Proposal(
                request=request,
                candidate=candidate,
                evidence_key=strongest,
                direction=direction,
                distance=distance,
            )
        )
    return _OwnerProposals(request=request, proposals=tuple(proposals)), None


def _assign_scope(
    requests: Sequence[ProofOwnerRequest],
    *,
    fixed_claims: Sequence[ProofOwnerRequest] = (),
) -> tuple[ProofOwnerDecision, ...]:
    decisions: dict[int, ProofOwnerDecision] = {}
    proposal_sets: list[_OwnerProposals] = []
    accepted: list[_Proposal] = []
    target_scope = requests[0].prepared_scope
    for fixed_request in fixed_claims:
        fixed = fixed_request.fixed_decision
        if fixed is None or fixed.selected_candidate is None:
            continue
        if _scope_key(fixed_request.prepared_scope) != _scope_key(target_scope):
            continue
        direction, distance = _direction(fixed_request, fixed.selected_candidate)
        accepted.append(
            _Proposal(
                request=fixed_request,
                candidate=fixed.selected_candidate,
                evidence_key=_evidence_key(fixed.selected_candidate),
                direction=direction,
                distance=distance,
            )
        )
    for request in requests:
        fixed = request.fixed_decision
        if fixed is not None:
            decisions[request.owner_index] = fixed
            continue
        proposals, decision = _initial_proposals(request)
        if proposals is not None:
            proposal_sets.append(proposals)
        elif decision is not None:
            decisions[request.owner_index] = decision

    strength_groups: dict[
        tuple[int, int, int, float, float, int], list[_OwnerProposals]
    ] = {}
    for owner_proposals in proposal_sets:
        strength_groups.setdefault(
            owner_proposals.proposals[0].evidence_key, []
        ).append(owner_proposals)

    for _strength, grouped_owners in sorted(
        strength_groups.items(), key=lambda item: item[0], reverse=True
    ):
        available_by_owner: dict[int, list[_Proposal]] = {}
        rejected_by_stronger: dict[int, int] = {}
        for owner_proposals in grouped_owners:
            available = [
                proposal
                for proposal in owner_proposals.proposals
                if not any(
                    _spans_overlap(proposal.candidate, winner.candidate)
                    for winner in accepted
                )
            ]
            available_by_owner[owner_proposals.request.owner_index] = available
            rejected_by_stronger[owner_proposals.request.owner_index] = len(
                owner_proposals.proposals
            ) - len(available)

        # Resolve equal-strength overlaps from the candidates that survived
        # stronger winners. Both peers are removed conservatively.
        equal_group = [
            proposal
            for proposals in available_by_owner.values()
            for proposal in proposals
        ]
        rejected_equal: set[int] = set()
        contention_by_owner: dict[int, int] = {
            owner.request.owner_index: 0 for owner in grouped_owners
        }
        for left_index, left in enumerate(equal_group):
            for right_index in range(left_index + 1, len(equal_group)):
                right = equal_group[right_index]
                if (
                    left.request.owner_index == right.request.owner_index
                    or not _spans_overlap(left.candidate, right.candidate)
                ):
                    continue
                contention_by_owner[left.request.owner_index] += 1
                contention_by_owner[right.request.owner_index] += 1

        for left_index, left in enumerate(equal_group):
            if left_index in rejected_equal:
                continue
            for right_index in range(left_index + 1, len(equal_group)):
                if right_index in rejected_equal:
                    continue
                right = equal_group[right_index]
                if (
                    left.request.owner_index != right.request.owner_index
                    and _spans_overlap(left.candidate, right.candidate)
                ):
                    rejected_equal.update((left_index, right_index))

        surviving_by_owner: dict[int, list[_Proposal]] = {
            owner_index: [] for owner_index in available_by_owner
        }
        for index, proposal in enumerate(equal_group):
            if index not in rejected_equal:
                surviving_by_owner[proposal.request.owner_index].append(proposal)

        for owner_proposals in grouped_owners:
            owner_index = owner_proposals.request.owner_index
            surviving = surviving_by_owner[owner_index]
            if len(surviving) == 1:
                proposal = surviving[0]
                accepted.append(proposal)
                decisions[owner_index] = ProofOwnerDecision(
                    owner_index,
                    proposal.candidate,
                    "selected",
                    tie_count=1,
                    direction=proposal.direction,
                    distance=proposal.distance,
                )
            elif len(surviving) > 1:
                decisions[owner_index] = ProofOwnerDecision(
                    owner_index,
                    None,
                    "proof_candidate_ambiguous",
                    tie_count=len(surviving),
                )
            else:
                decisions[owner_index] = ProofOwnerDecision(
                    owner_index,
                    None,
                    "proof_evidence_contended",
                    tie_count=max(
                        1,
                        rejected_by_stronger[owner_index],
                        contention_by_owner[owner_index],
                    ),
                )
    return tuple(decisions[request.owner_index] for request in requests)


def assign_part_local_proofs(
    requests: Sequence[ProofOwnerRequest],
) -> tuple[ProofOwnerDecision, ...]:
    """Assign prepared proof candidates jointly, independently within each part."""

    seen_indices: set[int] = set()
    grouped: dict[tuple[str, int, int], list[ProofOwnerRequest]] = {}
    for request in requests:
        if request.owner_index in seen_indices:
            raise ValueError("proof owner indexes must be unique")
        seen_indices.add(request.owner_index)
        grouped.setdefault(_scope_key(request.prepared_scope), []).append(request)
    by_index: dict[int, ProofOwnerDecision] = {}
    fixed_claims = tuple(
        request
        for request in requests
        if request.fixed_decision is not None
        and request.fixed_decision.selected_candidate is not None
    )
    for scoped_requests in grouped.values():
        by_index.update(
            (decision.owner_index, decision)
            for decision in _assign_scope(
                scoped_requests,
                fixed_claims=fixed_claims,
            )
        )
    return tuple(by_index[request.owner_index] for request in requests)


def proof_candidate_hazard_spans(
    candidate_result: StatementRecoveryCandidateResult,
) -> tuple[tuple[int, int], ...]:
    """Project only the strongest typed alternatives into bounded hazards."""

    if not candidate_result.candidates:
        return ()
    strongest = max(
        _evidence_key(candidate) for candidate in candidate_result.candidates
    )
    return tuple(
        sorted(
            {
                candidate.document_span
                for candidate in candidate_result.candidates
                if _evidence_key(candidate) == strongest
            }
        )
    )


__all__ = [
    "ProofCandidateDirection",
    "ProofOwnerDecision",
    "ProofOwnerRequest",
    "assign_part_local_proofs",
    "proof_candidate_hazard_spans",
]
