"""Pure part-local ownership for prepared proof-location candidates.

Candidate preparation is shared with statement location.  This module adds only
proof-specific scope, explicit-heading, ambiguity, and overlap policy; it does
not publish offsets or geometry.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.latex_utils.statements.types import STATEMENT_ENVIRONMENTS

from .prepared_statement_search import PreparedStatementSearchScope
from .statement_offsets import (
    StatementRecoveryCandidate,
    StatementRecoveryCandidateResult,
)


ProofCandidateDirection = Literal["preceding", "following", "overlap", "unanchored"]

_OWNER_LOOKBACK_CHARS = 20_000
_TYPE_PATTERN = "|".join(
    re.escape(name)
    for name in sorted(
        {
            variant
            for variants in STATEMENT_ENVIRONMENTS.values()
            for variant in variants
        },
        key=len,
        reverse=True,
    )
)
_PROOF_OWNER_RE = re.compile(
    rf"^proof[ \t]+of[ \t]+(?P<type>{_TYPE_PATTERN})(?!\w)"
    rf"[ \t]+(?P<label>.+?)$",
    re.IGNORECASE,
)
_TIER_STRENGTH = {
    "light_exact": 6,
    # Both complete exact profiles participate in one occurrence union.  A
    # token-normalized occurrence must remain a real ambiguity peer of a raw
    # occurrence at a different span.
    "token_exact": 6,
    "boundary_exact": 5,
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
    owner_type: str | None
    owner_label: str | None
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
class _HeadingOwner:
    canonical_type: str
    canonical_label: str


@dataclass(frozen=True, slots=True)
class _Proposal:
    request: ProofOwnerRequest
    candidate: StatementRecoveryCandidate
    evidence_key: tuple[int, int, int, float, float, int]
    heading_match: bool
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


def _canonical_owner(
    raw_type: str | None, raw_label: str | None
) -> _HeadingOwner | None:
    canonical_type = normalize_type(raw_type)
    canonical_label = normalize_label_canonical(raw_label)
    if canonical_type is None or canonical_label is None:
        return None
    return _HeadingOwner(canonical_type, canonical_label)


def _strip_heading_markup(line: str) -> str:
    content = line.strip()
    if content.startswith("#"):
        content = content.lstrip("#").strip()
    if content.endswith("#"):
        content = content.rstrip("#").rstrip()
    for marker in ("**", "__"):
        if content.startswith(marker) and content.endswith(marker):
            content = content[len(marker) : -len(marker)].strip()
            break
    return content


def _parse_heading_owner(line: str) -> _HeadingOwner | None:
    match = _PROOF_OWNER_RE.match(_strip_heading_markup(line))
    if match is None:
        return None
    # A colon is structural heading punctuation.  Periods, parentheses, dots,
    # and other locator punctuation remain label content.
    label = match.group("label").strip().rstrip(".,;:").strip()
    return _canonical_owner(match.group("type"), label)


def _heading_owner_before(
    scope: PreparedStatementSearchScope, candidate_start: int
) -> _HeadingOwner | None:
    text = scope.raw_text
    line_start = text.rfind("\n", 0, candidate_start) + 1
    same_line_prefix = text[line_start:candidate_start].strip()
    if same_line_prefix:
        parsed = _parse_heading_owner(same_line_prefix)
        if parsed is not None:
            return parsed

    cursor = line_start
    while cursor > 0:
        previous_end = cursor - 1
        previous_start = text.rfind("\n", 0, previous_end) + 1
        line = text[previous_start:previous_end].strip()
        if line:
            return _parse_heading_owner(line)
        cursor = previous_start
    return None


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
    *,
    known_owners: dict[_HeadingOwner, tuple[int, ...]],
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

    canonical_owner = _canonical_owner(request.owner_type, request.owner_label)
    by_span: dict[tuple[int, int], tuple[StatementRecoveryCandidate, bool]] = {}
    ambiguous_heading_count = 0
    for candidate in eligible:
        heading_owner = _heading_owner_before(request.prepared_scope, candidate.span[0])
        heading_match = False
        if heading_owner is not None:
            identified = known_owners.get(heading_owner, ())
            # A parsed heading is ownership evidence even when its named owner
            # has no proof payload.  It is therefore always negative evidence
            # for a nonmatching owner, rather than only when that other owner
            # happens to be another proof request.
            if canonical_owner != heading_owner:
                continue
            # Duplicate canonical identities make the explicit heading
            # insufficient to identify one owner.  Do not silently fall back to
            # weaker direction or distance evidence for that candidate.
            if len(identified) != 1 or request.owner_index not in identified:
                ambiguous_heading_count += 1
                continue
            heading_match = True
        current = by_span.get(candidate.span)
        if current is None or _evidence_key(candidate) > _evidence_key(current[0]):
            by_span[candidate.span] = (candidate, heading_match)
        elif (
            current is not None
            and _evidence_key(candidate) == _evidence_key(current[0])
            and heading_match
            and not current[1]
        ):
            by_span[candidate.span] = (candidate, True)

    if not by_span:
        return None, ProofOwnerDecision(
            request.owner_index,
            None,
            (
                "proof_heading_ambiguous"
                if ambiguous_heading_count
                else "proof_heading_mismatch"
            ),
            tie_count=len(eligible),
        )
    strongest = max(_evidence_key(candidate) for candidate, _match in by_span.values())
    best = [
        (candidate, heading_match)
        for candidate, heading_match in by_span.values()
        if _evidence_key(candidate) == strongest
    ]
    truncated = any(
        candidate.tier_truncated
        or candidate.tier in request.candidate_result.truncated_tiers
        for candidate, _heading_match in best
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
    for candidate, heading_match in sorted(best, key=lambda item: item[0].span):
        direction, distance = _direction(request, candidate)
        proposals.append(
            _Proposal(
                request=request,
                candidate=candidate,
                evidence_key=strongest,
                heading_match=heading_match,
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
    owners: dict[_HeadingOwner, list[int]] = {}
    for request in requests:
        owner = _canonical_owner(request.owner_type, request.owner_label)
        if owner is not None:
            owners.setdefault(owner, []).append(request.owner_index)
    known_owners = {owner: tuple(indices) for owner, indices in owners.items()}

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
                heading_match=False,
                direction=direction,
                distance=distance,
            )
        )
    for request in requests:
        fixed = request.fixed_decision
        if fixed is not None:
            decisions[request.owner_index] = fixed
            continue
        proposals, decision = _initial_proposals(request, known_owners=known_owners)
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
            headed = [proposal for proposal in available if proposal.heading_match]
            if headed:
                available = headed
            available_by_owner[owner_proposals.request.owner_index] = available
            rejected_by_stronger[owner_proposals.request.owner_index] = len(
                owner_proposals.proposals
            ) - len(available)

        # Resolve equal-strength overlaps from the candidates that survived
        # stronger winners.  A headed candidate may decisively reject an
        # unheaded peer.  Otherwise both peers are removed conservatively.
        equal_group = [
            proposal
            for proposals in available_by_owner.values()
            for proposal in proposals
        ]
        rejected_equal: set[int] = set()
        contention_by_owner: dict[int, int] = {
            owner.request.owner_index: 0 for owner in grouped_owners
        }
        # Settle decisive headings first.  Candidates rejected here must not
        # eliminate a third compatible proposal later in this strength group.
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
                if left.heading_match and not right.heading_match:
                    rejected_equal.add(right_index)
                elif right.heading_match and not left.heading_match:
                    rejected_equal.add(left_index)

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
