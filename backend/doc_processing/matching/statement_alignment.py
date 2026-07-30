"""Deterministic anchored alignment for two ordered statement sequences.

The solver in this module is intentionally domain-neutral.  It knows prepared
statement content and typed identity evidence, but nothing about TeX repair,
verifier labels, references, or downstream payloads.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from typing import Literal

from .content import (
    STATEMENT_PREPARATION_VERSION,
    ContentGateThresholds,
    PreparedStatementContent,
)
from .statement_identity import (
    STATEMENT_PAIR_EVIDENCE_VERSION,
    StatementPairEvidence,
    collect_statement_pair_evidence,
)


STATEMENT_ALIGNMENT_ALGORITHM_VERSION = "anchored-monotonic-dense-v1"

AssignmentMethod = Literal["exact_anchor", "dense_monotonic_dp"]
SequenceSide = Literal["source", "candidate"]
StatementEvidenceByPair = Mapping[tuple[str, str], StatementPairEvidence]
OrderDisposition = Literal["monotonic", "crossing_unique_exact_edges"]
NoLinkReason = Literal[
    "no_admissible_pair",
    "duplicate_exact_key_ambiguous",
    "crossing_exact_edge_excluded",
    "endpoint_assigned_elsewhere",
    "monotonicity_excluded",
]


@dataclass(frozen=True, slots=True)
class OrderedStatementRow:
    """One stable prepared row at an explicit sequence position."""

    stable_id: str
    sequence_index: int
    content: PreparedStatementContent
    command_content: PreparedStatementContent | None = None
    raw_command_content: PreparedStatementContent | None = None

    def __post_init__(self) -> None:
        if not self.stable_id or self.stable_id.strip() != self.stable_id:
            raise ValueError("ordered statement identity must be non-empty and stable")
        if (
            isinstance(self.sequence_index, bool)
            or not isinstance(self.sequence_index, int)
            or self.sequence_index < 0
        ):
            raise ValueError("ordered statement sequence index must be non-negative")
        if not isinstance(self.content, PreparedStatementContent):
            raise TypeError("ordered statement content must be prepared")
        for value in (self.command_content, self.raw_command_content):
            if value is not None and not isinstance(value, PreparedStatementContent):
                raise TypeError("ordered statement command content must be prepared")


@dataclass(frozen=True, slots=True)
class StatementAlignmentPolicy:
    """Typed pair admission with the pinned dense alignment objective.

    Assignment always maximizes, in order, selected-pair count, exact-safe
    count, summed source recall, candidate precision, ordered similarity, and
    overlap count.  Equal objectives use the lexicographically smallest stable
    edge-ID sequence.
    """

    policy_id: str
    admission_gates: tuple[ContentGateThresholds, ...]
    algorithm_version: str = STATEMENT_ALIGNMENT_ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if not self.policy_id or self.policy_id.strip() != self.policy_id:
            raise ValueError("statement alignment policy ID must be stable")
        if self.algorithm_version != STATEMENT_ALIGNMENT_ALGORITHM_VERSION:
            raise ValueError("unsupported statement alignment algorithm version")
        if not self.admission_gates or any(
            not isinstance(gate, ContentGateThresholds) for gate in self.admission_gates
        ):
            raise ValueError("statement alignment requires typed admission gates")

    def admits(self, evidence: StatementPairEvidence) -> bool:
        return evidence.exact_safe_equal or any(
            gate.accepts(evidence.scores) for gate in self.admission_gates
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "algorithm_version": self.algorithm_version,
            "preparation_version": STATEMENT_PREPARATION_VERSION,
            "evidence_version": STATEMENT_PAIR_EVIDENCE_VERSION,
            "objective": [
                "selected_pair_count",
                "exact_safe_count",
                "source_recall_sum",
                "candidate_precision_sum",
                "ordered_similarity_sum",
                "multiset_overlap_sum",
                "lexicographically_smallest_stable_edge_sequence",
            ],
            "admission_gates": [
                {
                    "min_overlap": gate.min_overlap,
                    "min_recall": gate.min_recall,
                    "min_precision": gate.min_precision,
                    "min_order": gate.min_order,
                }
                for gate in self.admission_gates
            ],
        }

    @property
    def digest(self) -> str:
        return _payload_digest(self.to_payload())


PINNED_DENSE_ALIGNMENT_POLICY = StatementAlignmentPolicy(
    policy_id="statement-identity-dense-objective-v1",
    admission_gates=(
        ContentGateThresholds(3, 0.80, 0.70, 0.70),
        ContentGateThresholds(6, 0.35, 0.82, 0.55),
    ),
)


@dataclass(frozen=True, slots=True)
class SelectedStatementEdge:
    source_id: str
    candidate_id: str
    source_sequence_index: int
    candidate_sequence_index: int
    evidence: StatementPairEvidence
    assignment_method: AssignmentMethod

    @property
    def stable_edge_id(self) -> str:
        return f"{self.source_id}|{self.candidate_id}"

    def to_payload(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "candidate_id": self.candidate_id,
            "source_sequence_index": self.source_sequence_index,
            "candidate_sequence_index": self.candidate_sequence_index,
            "assignment_method": self.assignment_method,
            "evidence": _evidence_payload(self.evidence),
        }


@dataclass(frozen=True, slots=True)
class UnlinkedStatementRow:
    side: SequenceSide
    stable_id: str
    sequence_index: int
    reason: NoLinkReason

    def to_payload(self) -> dict[str, object]:
        return {
            "side": self.side,
            "stable_id": self.stable_id,
            "sequence_index": self.sequence_index,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class AlignmentSegmentStatistics:
    source_row_count: int
    candidate_row_count: int
    evaluated_pair_count: int
    admissible_edge_count: int

    @property
    def pair_count(self) -> int:
        return self.source_row_count * self.candidate_row_count

    @property
    def dp_cell_count(self) -> int:
        return (self.source_row_count + 1) * (self.candidate_row_count + 1)

    def to_payload(self) -> dict[str, int]:
        return {
            "source_row_count": self.source_row_count,
            "candidate_row_count": self.candidate_row_count,
            "pair_count": self.pair_count,
            "evaluated_pair_count": self.evaluated_pair_count,
            "admissible_edge_count": self.admissible_edge_count,
            "dp_cell_count": self.dp_cell_count,
        }


@dataclass(frozen=True, slots=True)
class StatementAlignmentStatistics:
    source_row_count: int
    candidate_row_count: int
    unique_exact_edge_count: int
    anchor_count: int
    crossing_unique_exact_edge_count: int
    evaluated_pair_count: int
    admissible_edge_count: int
    largest_dp_segment_pair_count: int
    largest_dp_segment_cell_count: int
    segments: tuple[AlignmentSegmentStatistics, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "source_row_count": self.source_row_count,
            "candidate_row_count": self.candidate_row_count,
            "unique_exact_edge_count": self.unique_exact_edge_count,
            "anchor_count": self.anchor_count,
            "crossing_unique_exact_edge_count": (self.crossing_unique_exact_edge_count),
            "evaluated_pair_count": self.evaluated_pair_count,
            "admissible_edge_count": self.admissible_edge_count,
            "largest_dp_segment_pair_count": self.largest_dp_segment_pair_count,
            "largest_dp_segment_cell_count": self.largest_dp_segment_cell_count,
            "segments": [segment.to_payload() for segment in self.segments],
        }


@dataclass(frozen=True, slots=True)
class StatementAlignmentResult:
    selected_edges: tuple[SelectedStatementEdge, ...]
    unlinked_rows: tuple[UnlinkedStatementRow, ...]
    order_disposition: OrderDisposition
    statistics: StatementAlignmentStatistics
    policy_id: str
    policy_digest: str
    algorithm_version: str = STATEMENT_ALIGNMENT_ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if self.algorithm_version != STATEMENT_ALIGNMENT_ALGORITHM_VERSION:
            raise ValueError("unsupported statement alignment result version")
        source_indices = [edge.source_sequence_index for edge in self.selected_edges]
        candidate_indices = [
            edge.candidate_sequence_index for edge in self.selected_edges
        ]
        if source_indices != sorted(set(source_indices)) or candidate_indices != sorted(
            set(candidate_indices)
        ):
            raise ValueError(
                "selected statement edges must be strictly monotonic and one-to-one"
            )
        if len({edge.source_id for edge in self.selected_edges}) != len(
            self.selected_edges
        ) or len({edge.candidate_id for edge in self.selected_edges}) != len(
            self.selected_edges
        ):
            raise ValueError("selected statement edge identities must be one-to-one")

    def to_payload(self) -> dict[str, object]:
        return {
            "algorithm_version": self.algorithm_version,
            "policy_id": self.policy_id,
            "policy_digest": self.policy_digest,
            "order_disposition": self.order_disposition,
            "selected_edges": [edge.to_payload() for edge in self.selected_edges],
            "unlinked_rows": [row.to_payload() for row in self.unlinked_rows],
            "statistics": self.statistics.to_payload(),
        }

    @property
    def digest(self) -> str:
        return _payload_digest(self.to_payload())


@dataclass(frozen=True, slots=True)
class _AggregateScore:
    """Constant-field DP state; selected paths live only in backpointers."""

    pair_count: int = 0
    exact_safe_count: int = 0
    source_recall_sum: float = 0.0
    candidate_precision_sum: float = 0.0
    ordered_similarity_sum: float = 0.0
    overlap_count_sum: int = 0
    first_edge_rank: int | None = None

    @property
    def objective(self) -> tuple[int | float, ...]:
        return (
            self.pair_count,
            self.exact_safe_count,
            self.source_recall_sum,
            self.candidate_precision_sum,
            self.ordered_similarity_sum,
            self.overlap_count_sum,
        )

    def prepend(
        self, evidence: StatementPairEvidence, edge_rank: int
    ) -> _AggregateScore:
        return _AggregateScore(
            pair_count=self.pair_count + 1,
            exact_safe_count=self.exact_safe_count + int(evidence.exact_safe_equal),
            source_recall_sum=evidence.source_recall + self.source_recall_sum,
            candidate_precision_sum=(
                evidence.candidate_precision + self.candidate_precision_sum
            ),
            ordered_similarity_sum=(
                evidence.ordered_similarity + self.ordered_similarity_sum
            ),
            overlap_count_sum=(
                evidence.multiset_overlap_count + self.overlap_count_sum
            ),
            first_edge_rank=edge_rank,
        )


_ZERO_SCORE = _AggregateScore()
_MOVE_NONE = 0
_MOVE_SKIP_SOURCE = 1
_MOVE_SKIP_CANDIDATE = 2
_MOVE_SELECT = 3


@dataclass(frozen=True, slots=True)
class _AdmissibleEdge:
    source_position: int
    candidate_position: int
    source: OrderedStatementRow
    candidate: OrderedStatementRow
    evidence: StatementPairEvidence

    @property
    def stable_edge_id(self) -> str:
        return f"{self.source.stable_id}|{self.candidate.stable_id}"


def _payload_digest(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _evidence_payload(evidence: StatementPairEvidence) -> dict[str, object]:
    return {
        "evidence_version": evidence.evidence_version,
        "exact_safe_equal": evidence.exact_safe_equal,
        "multiset_overlap_count": evidence.multiset_overlap_count,
        "source_recall": evidence.source_recall,
        "candidate_precision": evidence.candidate_precision,
        "ordered_similarity": evidence.ordered_similarity,
        "containment_direction": evidence.containment_direction,
        "shared_prefix_token_count": evidence.shared_prefix_token_count,
        "shared_suffix_token_count": evidence.shared_suffix_token_count,
        "command_evidence": evidence.command_evidence.to_payload(),
    }


def _ordered_rows(
    rows: Sequence[OrderedStatementRow], side: SequenceSide
) -> tuple[OrderedStatementRow, ...]:
    ordered = tuple(sorted(rows, key=lambda row: (row.sequence_index, row.stable_id)))
    if len({row.stable_id for row in ordered}) != len(ordered):
        raise ValueError(f"statement alignment requires unique {side} identities")
    if len({row.sequence_index for row in ordered}) != len(ordered):
        raise ValueError(f"statement alignment requires unique {side} sequence indices")
    return ordered


def _exact_positions(
    rows: Sequence[OrderedStatementRow],
) -> dict[object, list[int]]:
    positions: dict[object, list[int]] = {}
    for position, row in enumerate(rows):
        if row.content.exact_key is not None:
            positions.setdefault(row.content.exact_key, []).append(position)
    return positions


class _MaximumFenwickTree:
    def __init__(self, size: int) -> None:
        self._values = [0] * (size + 1)

    def update(self, position: int, value: int) -> None:
        while position < len(self._values):
            self._values[position] = max(self._values[position], value)
            position += position & -position

    def maximum(self, position: int) -> int:
        value = 0
        while position:
            value = max(value, self._values[position])
            position -= position & -position
        return value


def _longest_monotonic_exact_edges(
    edges: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Return the lexicographically smallest maximum increasing edge chain."""

    if not edges:
        return ()
    candidate_values = sorted({candidate for _, candidate in edges})
    tree = _MaximumFenwickTree(len(candidate_values))
    suffix_lengths = [0] * len(edges)
    for edge_index in range(len(edges) - 1, -1, -1):
        candidate = edges[edge_index][1]
        candidate_rank = bisect_left(candidate_values, candidate)
        reverse_rank = len(candidate_values) - candidate_rank
        suffix_lengths[edge_index] = 1 + tree.maximum(reverse_rank - 1)
        tree.update(reverse_rank, suffix_lengths[edge_index])

    remaining = max(suffix_lengths)
    selected: list[tuple[int, int]] = []
    previous_candidate = -1
    for edge, suffix_length in zip(edges, suffix_lengths, strict=True):
        if edge[1] > previous_candidate and suffix_length >= remaining:
            selected.append(edge)
            previous_candidate = edge[1]
            remaining -= 1
            if remaining == 0:
                break
    return tuple(selected)


def _collect_evidence(
    source: OrderedStatementRow,
    candidate: OrderedStatementRow,
    evidence_by_pair: StatementEvidenceByPair | None = None,
) -> StatementPairEvidence:
    if evidence_by_pair is not None:
        key = (source.stable_id, candidate.stable_id)
        try:
            evidence = evidence_by_pair[key]
        except KeyError as exc:
            raise ValueError(
                "precomputed statement evidence is missing pair "
                f"{source.stable_id!r}, {candidate.stable_id!r}"
            ) from exc
        if not isinstance(evidence, StatementPairEvidence):
            raise TypeError("precomputed statement evidence must be typed")
        return evidence
    return collect_statement_pair_evidence(
        source.content,
        candidate.content,
        command_source=source.command_content,
        raw_command_source=source.raw_command_content,
    )


def _better_score(
    left: _AggregateScore,
    right: _AggregateScore,
) -> bool:
    """Whether ``left`` is preferred to ``right`` under the pinned objective."""

    if left.objective != right.objective:
        return left.objective > right.objective
    if left.first_edge_rank is None:
        return right.first_edge_rank is not None
    if right.first_edge_rank is None:
        return False
    return left.first_edge_rank < right.first_edge_rank


def _align_dense_segment(
    sources: Sequence[OrderedStatementRow],
    candidates: Sequence[OrderedStatementRow],
    *,
    source_offset: int,
    candidate_offset: int,
    policy: StatementAlignmentPolicy,
    evidence_by_pair: StatementEvidenceByPair | None,
) -> tuple[
    tuple[_AdmissibleEdge, ...],
    AlignmentSegmentStatistics,
    dict[int, set[int]],
    dict[int, set[int]],
]:
    rows = len(sources)
    columns = len(candidates)
    edges: dict[tuple[int, int], _AdmissibleEdge] = {}
    source_options: dict[int, set[int]] = {}
    candidate_options: dict[int, set[int]] = {}
    for source_position, source in enumerate(sources):
        for candidate_position, candidate in enumerate(candidates):
            evidence = _collect_evidence(source, candidate, evidence_by_pair)
            if not policy.admits(evidence):
                continue
            edge = _AdmissibleEdge(
                source_position=source_offset + source_position,
                candidate_position=candidate_offset + candidate_position,
                source=source,
                candidate=candidate,
                evidence=evidence,
            )
            edges[(source_position, candidate_position)] = edge
            source_options.setdefault(edge.source_position, set()).add(
                edge.candidate_position
            )
            candidate_options.setdefault(edge.candidate_position, set()).add(
                edge.source_position
            )

    edge_ranks = {
        edge_id: rank
        for rank, edge_id in enumerate(
            sorted(edge.stable_edge_id for edge in edges.values())
        )
    }
    width = columns + 1
    backpointers = bytearray((rows + 1) * width)
    next_row = [_ZERO_SCORE] * width
    for source_position in range(rows - 1, -1, -1):
        current_row = [_ZERO_SCORE] * width
        for candidate_position in range(columns - 1, -1, -1):
            selected = next_row[candidate_position]
            move = _MOVE_SKIP_SOURCE
            skip_candidate = current_row[candidate_position + 1]
            if _better_score(skip_candidate, selected):
                selected = skip_candidate
                move = _MOVE_SKIP_CANDIDATE
            edge = edges.get((source_position, candidate_position))
            if edge is not None:
                with_edge = next_row[candidate_position + 1].prepend(
                    edge.evidence,
                    edge_ranks[edge.stable_edge_id],
                )
                if _better_score(with_edge, selected):
                    selected = with_edge
                    move = _MOVE_SELECT
            current_row[candidate_position] = selected
            backpointers[source_position * width + candidate_position] = move
        next_row = current_row

    selected_edges: list[_AdmissibleEdge] = []
    source_position = candidate_position = 0
    while source_position < rows and candidate_position < columns:
        move = backpointers[source_position * width + candidate_position]
        if move == _MOVE_SELECT:
            selected_edges.append(edges[(source_position, candidate_position)])
            source_position += 1
            candidate_position += 1
        elif move == _MOVE_SKIP_SOURCE:
            source_position += 1
        elif move == _MOVE_SKIP_CANDIDATE:
            candidate_position += 1
        else:
            raise AssertionError("dense alignment backpointer is incomplete")

    return (
        tuple(selected_edges),
        AlignmentSegmentStatistics(
            source_row_count=rows,
            candidate_row_count=columns,
            evaluated_pair_count=rows * columns,
            admissible_edge_count=len(edges),
        ),
        source_options,
        candidate_options,
    )


def _merge_options(target: dict[int, set[int]], source: dict[int, set[int]]) -> None:
    for position, options in source.items():
        target.setdefault(position, set()).update(options)


def _no_link_reason(
    *,
    position: int,
    options: Mapping[int, set[int]],
    selected_opposite_positions: set[int],
    duplicate_exact_positions: set[int],
    crossing_exact_positions: set[int],
) -> NoLinkReason:
    if position in crossing_exact_positions:
        return "crossing_exact_edge_excluded"
    if position in duplicate_exact_positions:
        return "duplicate_exact_key_ambiguous"
    row_options = options.get(position, set())
    if not row_options:
        return "no_admissible_pair"
    if row_options <= selected_opposite_positions:
        return "endpoint_assigned_elsewhere"
    return "monotonicity_excluded"


def align_ordered_statements(
    source_rows: Sequence[OrderedStatementRow],
    candidate_rows: Sequence[OrderedStatementRow],
    *,
    policy: StatementAlignmentPolicy = PINNED_DENSE_ALIGNMENT_POLICY,
    evidence_by_pair: StatementEvidenceByPair | None = None,
) -> StatementAlignmentResult:
    """Align ordered rows with unique exact anchors and dense local DP.

    Exact-key discovery is average ``O(T + L)`` and anchor selection is
    ``O(A log A)``.  Every non-anchor pair inside each anchor-bounded gap is
    evaluated.  DP uses two aggregate-score rows and one byte backpointer per
    cell, then reconstructs each selected segment once.
    """

    if not isinstance(policy, StatementAlignmentPolicy):
        raise TypeError("statement alignment policy must be typed")
    sources = _ordered_rows(source_rows, "source")
    candidates = _ordered_rows(candidate_rows, "candidate")
    source_exact = _exact_positions(sources)
    candidate_exact = _exact_positions(candidates)
    unique_exact_edges = tuple(
        sorted(
            (source_positions[0], candidate_exact[key][0])
            for key, source_positions in source_exact.items()
            if len(source_positions) == 1 and len(candidate_exact.get(key, ())) == 1
        )
    )
    anchors = _longest_monotonic_exact_edges(unique_exact_edges)
    anchor_set = set(anchors)
    crossing_exact_edges = set(unique_exact_edges) - anchor_set
    crossing_source_positions = {source for source, _ in crossing_exact_edges}
    crossing_candidate_positions = {candidate for _, candidate in crossing_exact_edges}

    duplicate_source_positions = {
        position
        for key, positions in source_exact.items()
        if len(positions) > 1 or len(candidate_exact.get(key, ())) > 1
        for position in positions
        if candidate_exact.get(key)
    }
    duplicate_candidate_positions = {
        position
        for key, positions in candidate_exact.items()
        if len(positions) > 1 or len(source_exact.get(key, ())) > 1
        for position in positions
        if source_exact.get(key)
    }

    selected: list[SelectedStatementEdge] = []
    segments: list[AlignmentSegmentStatistics] = []
    source_options: dict[int, set[int]] = {}
    candidate_options: dict[int, set[int]] = {}
    anchor_evidence_count = 0
    boundaries = [(-1, -1), *anchors, (len(sources), len(candidates))]
    for previous, current in zip(boundaries, boundaries[1:], strict=False):
        (
            segment_edges,
            segment_stats,
            segment_source_options,
            segment_candidate_options,
        ) = _align_dense_segment(
            sources[previous[0] + 1 : current[0]],
            candidates[previous[1] + 1 : current[1]],
            source_offset=previous[0] + 1,
            candidate_offset=previous[1] + 1,
            policy=policy,
            evidence_by_pair=evidence_by_pair,
        )
        segments.append(segment_stats)
        _merge_options(source_options, segment_source_options)
        _merge_options(candidate_options, segment_candidate_options)
        selected.extend(
            SelectedStatementEdge(
                source_id=edge.source.stable_id,
                candidate_id=edge.candidate.stable_id,
                source_sequence_index=edge.source.sequence_index,
                candidate_sequence_index=edge.candidate.sequence_index,
                evidence=edge.evidence,
                assignment_method="dense_monotonic_dp",
            )
            for edge in segment_edges
        )
        if current[0] >= len(sources):
            continue
        source = sources[current[0]]
        candidate = candidates[current[1]]
        evidence = _collect_evidence(source, candidate, evidence_by_pair)
        if not evidence.exact_safe_equal:
            raise AssertionError("selected exact anchor lost exact-safe equality")
        anchor_evidence_count += 1
        source_options.setdefault(current[0], set()).add(current[1])
        candidate_options.setdefault(current[1], set()).add(current[0])
        selected.append(
            SelectedStatementEdge(
                source_id=source.stable_id,
                candidate_id=candidate.stable_id,
                source_sequence_index=source.sequence_index,
                candidate_sequence_index=candidate.sequence_index,
                evidence=evidence,
                assignment_method="exact_anchor",
            )
        )

    selected.sort(key=lambda edge: (edge.source_sequence_index, edge.source_id))
    selected_source_positions = {
        position
        for position, source in enumerate(sources)
        if any(edge.source_id == source.stable_id for edge in selected)
    }
    selected_candidate_positions = {
        position
        for position, candidate in enumerate(candidates)
        if any(edge.candidate_id == candidate.stable_id for edge in selected)
    }
    unlinked: list[UnlinkedStatementRow] = []
    for position, source in enumerate(sources):
        if position in selected_source_positions:
            continue
        unlinked.append(
            UnlinkedStatementRow(
                side="source",
                stable_id=source.stable_id,
                sequence_index=source.sequence_index,
                reason=_no_link_reason(
                    position=position,
                    options=source_options,
                    selected_opposite_positions=selected_candidate_positions,
                    duplicate_exact_positions=duplicate_source_positions,
                    crossing_exact_positions=crossing_source_positions,
                ),
            )
        )
    for position, candidate in enumerate(candidates):
        if position in selected_candidate_positions:
            continue
        unlinked.append(
            UnlinkedStatementRow(
                side="candidate",
                stable_id=candidate.stable_id,
                sequence_index=candidate.sequence_index,
                reason=_no_link_reason(
                    position=position,
                    options=candidate_options,
                    selected_opposite_positions=selected_source_positions,
                    duplicate_exact_positions=duplicate_candidate_positions,
                    crossing_exact_positions=crossing_candidate_positions,
                ),
            )
        )

    evaluated_pair_count = anchor_evidence_count + sum(
        segment.evaluated_pair_count for segment in segments
    )
    admissible_edge_count = anchor_evidence_count + sum(
        segment.admissible_edge_count for segment in segments
    )
    statistics = StatementAlignmentStatistics(
        source_row_count=len(sources),
        candidate_row_count=len(candidates),
        unique_exact_edge_count=len(unique_exact_edges),
        anchor_count=len(anchors),
        crossing_unique_exact_edge_count=len(crossing_exact_edges),
        evaluated_pair_count=evaluated_pair_count,
        admissible_edge_count=admissible_edge_count,
        largest_dp_segment_cell_count=max(
            (segment.dp_cell_count for segment in segments), default=0
        ),
        largest_dp_segment_pair_count=max(
            (segment.pair_count for segment in segments), default=0
        ),
        segments=tuple(segments),
    )
    return StatementAlignmentResult(
        selected_edges=tuple(selected),
        unlinked_rows=tuple(unlinked),
        order_disposition=(
            "crossing_unique_exact_edges" if crossing_exact_edges else "monotonic"
        ),
        statistics=statistics,
        policy_id=policy.policy_id,
        policy_digest=policy.digest,
    )


__all__ = [
    "AssignmentMethod",
    "AlignmentSegmentStatistics",
    "NoLinkReason",
    "OrderedStatementRow",
    "OrderDisposition",
    "PINNED_DENSE_ALIGNMENT_POLICY",
    "STATEMENT_ALIGNMENT_ALGORITHM_VERSION",
    "SelectedStatementEdge",
    "SequenceSide",
    "StatementAlignmentPolicy",
    "StatementAlignmentResult",
    "StatementEvidenceByPair",
    "StatementAlignmentStatistics",
    "UnlinkedStatementRow",
    "align_ordered_statements",
]
