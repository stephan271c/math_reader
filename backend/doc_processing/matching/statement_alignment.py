"""Definitive sparse statement assignment for production and modern research.

The public matcher owns one policy, one result vocabulary, and one entry point.
Trusted inputs use exact anchors plus sparse monotonic assignment inside the
anchor-bounded gaps. Untrusted inputs, and trusted inputs whose unique exact
edges cross, use bounded order-independent component assignment. No all-pairs
dense solver or runtime parity oracle exists in this module.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
import hashlib
import json
from time import perf_counter
import tracemalloc
from typing import Literal

from .content import (
    STATEMENT_PREPARATION_VERSION,
    ContentGateThresholds,
    PreparedStatementContent,
    multiset_overlap_count,
)
from .statement_identity import (
    STATEMENT_PAIR_EVIDENCE_VERSION,
    StatementPairEvidence,
    collect_statement_pair_evidence,
)


STATEMENT_ALIGNMENT_ALGORITHM_VERSION = "definitive-sparse-statement-alignment-v5"

InputOrderContract = Literal["trusted", "untrusted"]
OrderDisposition = Literal[
    "trusted_monotonic",
    "untrusted_order_independent",
    "crossing_anchors_order_independent",
]
AssignmentMethod = Literal[
    "exact_anchor",
    "monotonic_assignment",
    "unordered_assignment",
]
SequenceSide = Literal["source", "candidate"]
NoLinkReason = Literal[
    "no_admissible_pair",
    "endpoint_assigned_elsewhere",
    "monotonicity_excluded",
    "unordered_component_oversized",
    "unordered_component_ambiguous",
]
AbstentionReason = Literal[
    "unordered_component_oversized",
    "unordered_component_ambiguous",
]
StatementEvidenceByPair = Mapping[tuple[str, str], StatementPairEvidence]
ExcludedStatementPairs = Set[tuple[str, str]]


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
    """Typed admission gates paired with the definitive assignment objective."""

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


DEFINITIVE_STATEMENT_ALIGNMENT_POLICY = StatementAlignmentPolicy(
    policy_id="statement-identity-definitive-objective-v2",
    admission_gates=(
        ContentGateThresholds(3, 0.80, 0.70, 0.70),
        ContentGateThresholds(6, 0.35, 0.82, 0.55),
    ),
)


@dataclass(frozen=True, slots=True)
class StatementAlignmentConfig:
    """Deterministic bounds for order-independent component assignment."""

    unordered_component_node_limit: int = 12
    unordered_component_edge_limit: int = 96

    def __post_init__(self) -> None:
        values = (
            self.unordered_component_node_limit,
            self.unordered_component_edge_limit,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in values
        ):
            raise ValueError("statement alignment limits must be positive integers")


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
            "evidence": self.evidence.to_payload(),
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
class StatementAlignmentPhaseTimings:
    anchor_seconds: float = 0.0
    retrieval_seconds: float = 0.0
    evidence_seconds: float = 0.0
    assignment_seconds: float = 0.0
    component_discovery_seconds: float = 0.0

    @property
    def elapsed_seconds(self) -> float:
        return (
            self.anchor_seconds
            + self.retrieval_seconds
            + self.evidence_seconds
            + self.assignment_seconds
            + self.component_discovery_seconds
        )

    def to_payload(self) -> dict[str, float]:
        return {
            "anchor_seconds": self.anchor_seconds,
            "retrieval_seconds": self.retrieval_seconds,
            "evidence_seconds": self.evidence_seconds,
            "assignment_seconds": self.assignment_seconds,
            "component_discovery_seconds": self.component_discovery_seconds,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class StatementAlignmentStatistics:
    source_row_count: int
    candidate_row_count: int
    unique_exact_edge_count: int
    anchor_count: int
    crossing_unique_exact_edge_count: int
    largest_work_unit_pair_count: int
    monotonic_segment_count: int
    unordered_component_count: int
    retrieved_pair_count: int
    evaluated_pair_count: int
    admissible_edge_count: int
    abstained_component_count: int
    peak_matcher_bytes: int
    phases: StatementAlignmentPhaseTimings
    abstention_reasons: tuple[AbstentionReason, ...]

    def to_payload(self) -> dict[str, object]:
        """Return deterministic semantic statistics, excluding measurements."""

        return {
            "source_row_count": self.source_row_count,
            "candidate_row_count": self.candidate_row_count,
            "unique_exact_edge_count": self.unique_exact_edge_count,
            "anchor_count": self.anchor_count,
            "crossing_unique_exact_edge_count": self.crossing_unique_exact_edge_count,
            "largest_work_unit_pair_count": self.largest_work_unit_pair_count,
            "monotonic_segment_count": self.monotonic_segment_count,
            "unordered_component_count": self.unordered_component_count,
            "retrieved_pair_count": self.retrieved_pair_count,
            "evaluated_pair_count": self.evaluated_pair_count,
            "admissible_edge_count": self.admissible_edge_count,
            "abstained_component_count": self.abstained_component_count,
            "abstention_reasons": list(self.abstention_reasons),
        }

    def measurement_payload(self) -> dict[str, object]:
        return {
            "peak_matcher_bytes": self.peak_matcher_bytes,
            "phases": self.phases.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class StatementAlignmentObservation:
    """Optional deterministic and measured detail for one alignment run."""

    statistics: StatementAlignmentStatistics
    policy_digest: str

    def to_payload(self) -> dict[str, object]:
        return {
            "policy_digest": self.policy_digest,
            "statistics": self.statistics.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class StatementAlignmentResult:
    selected_edges: tuple[SelectedStatementEdge, ...]
    unlinked_rows: tuple[UnlinkedStatementRow, ...]
    order_disposition: OrderDisposition
    policy_id: str
    observation: StatementAlignmentObservation | None = None
    algorithm_version: str = STATEMENT_ALIGNMENT_ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if self.algorithm_version != STATEMENT_ALIGNMENT_ALGORITHM_VERSION:
            raise ValueError("unsupported statement alignment result version")
        if len({edge.source_id for edge in self.selected_edges}) != len(
            self.selected_edges
        ) or len({edge.candidate_id for edge in self.selected_edges}) != len(
            self.selected_edges
        ):
            raise ValueError("selected statement edges must be one-to-one")
        if self.order_disposition == "trusted_monotonic":
            source_indices = [
                edge.source_sequence_index for edge in self.selected_edges
            ]
            candidate_indices = [
                edge.candidate_sequence_index for edge in self.selected_edges
            ]
            if source_indices != sorted(set(source_indices)) or (
                candidate_indices != sorted(set(candidate_indices))
            ):
                raise ValueError("trusted selected edges must be strictly monotonic")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "algorithm_version": self.algorithm_version,
            "policy_id": self.policy_id,
            "order_disposition": self.order_disposition,
            "selected_edges": [edge.to_payload() for edge in self.selected_edges],
            "unlinked_rows": [row.to_payload() for row in self.unlinked_rows],
        }
        if self.observation is not None:
            payload["observation"] = self.observation.to_payload()
        return payload

    @property
    def statistics(self) -> StatementAlignmentStatistics:
        return self._require_observation().statistics

    @property
    def policy_digest(self) -> str:
        return self._require_observation().policy_digest

    def _require_observation(self) -> StatementAlignmentObservation:
        if self.observation is None:
            raise RuntimeError("statement alignment diagnostics were not collected")
        return self.observation

    @property
    def digest(self) -> str:
        return _payload_digest(self.to_payload())


@dataclass(frozen=True, slots=True)
class _Objective:
    pair_count: int = 0
    exact_count: int = 0
    recall_sum: float = 0.0
    precision_sum: float = 0.0
    order_sum: float = 0.0
    overlap_sum: int = 0

    @property
    def value(self) -> tuple[int | float, ...]:
        return (
            self.pair_count,
            self.exact_count,
            self.recall_sum,
            self.precision_sum,
            self.order_sum,
            self.overlap_sum,
        )

    def add(self, evidence: StatementPairEvidence) -> _Objective:
        return _Objective(
            self.pair_count + 1,
            self.exact_count + int(evidence.exact_safe_equal),
            self.recall_sum + evidence.source_recall,
            self.precision_sum + evidence.candidate_precision,
            self.order_sum + evidence.ordered_similarity,
            self.overlap_sum + evidence.multiset_overlap_count,
        )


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


@dataclass(frozen=True, slots=True)
class _UnorderedComponent:
    edges: tuple[_AdmissibleEdge, ...]
    source_positions: frozenset[int]
    candidate_positions: frozenset[int]
    edge_count: int
    oversized: bool


@dataclass(frozen=True, slots=True)
class _ChainState:
    objective: _Objective = _Objective()
    tail_node: int | None = None


@dataclass(frozen=True, slots=True)
class _ChainNode:
    previous_node: int | None
    edge_index: int


def _payload_digest(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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


def _unique_exact_edges(
    sources: Sequence[OrderedStatementRow],
    candidates: Sequence[OrderedStatementRow],
    excluded_pairs: ExcludedStatementPairs,
) -> tuple[tuple[int, int], ...]:
    source_exact = _exact_positions(sources)
    candidate_exact = _exact_positions(candidates)
    return tuple(
        sorted(
            (source_positions[0], candidate_exact[key][0])
            for key, source_positions in source_exact.items()
            if len(source_positions) == 1
            and len(candidate_exact.get(key, ())) == 1
            and (
                sources[source_positions[0]].stable_id,
                candidates[candidate_exact[key][0]].stable_id,
            )
            not in excluded_pairs
        )
    )


def _collect_evidence(
    source: OrderedStatementRow,
    candidate: OrderedStatementRow,
    evidence_by_pair: StatementEvidenceByPair | None,
    *,
    overlap_count: int | None = None,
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
        overlap_count=overlap_count,
    )


def _passes_cheap_content_gate(
    source: OrderedStatementRow,
    candidate: OrderedStatementRow,
    policy: StatementAlignmentPolicy,
    *,
    overlap_count: int | None = None,
) -> bool:
    if (
        source.content.exact_key is not None
        and source.content.exact_key == candidate.content.exact_key
    ):
        return True
    if not source.content.tokens or not candidate.content.tokens:
        return False
    if overlap_count is None:
        overlap_count = multiset_overlap_count(source.content, candidate.content)
    recall = overlap_count / len(source.content.tokens)
    precision = overlap_count / len(candidate.content.tokens)
    return any(
        overlap_count >= gate.min_overlap
        and recall >= gate.min_recall
        and precision >= gate.min_precision
        for gate in policy.admission_gates
    )


def _complete_candidate_overlaps(
    sources: Sequence[OrderedStatementRow],
    candidates: Sequence[OrderedStatementRow],
    *,
    policy: StatementAlignmentPolicy,
) -> dict[tuple[int, int], int]:
    """Return every pair that can pass the exact or cheap content gates."""

    postings: dict[str, list[tuple[int, int]]] = {}
    exact_positions: dict[object, list[int]] = {}
    for candidate_position, candidate in enumerate(candidates):
        for token, count in candidate.content.token_counts.items():
            postings.setdefault(token, []).append((candidate_position, count))
        if candidate.content.exact_key is not None:
            exact_positions.setdefault(candidate.content.exact_key, []).append(
                candidate_position
            )

    minimum_overlap = min(gate.min_overlap for gate in policy.admission_gates)
    pairs: dict[tuple[int, int], int] = {}
    for source_position, source in enumerate(sources):
        overlap_by_candidate: dict[int, int] = {}
        for token, source_count in source.content.token_counts.items():
            for candidate_position, candidate_count in postings.get(token, ()):
                overlap_by_candidate[candidate_position] = overlap_by_candidate.get(
                    candidate_position, 0
                ) + min(source_count, candidate_count)
        positions = {
            candidate_position
            for candidate_position, overlap in overlap_by_candidate.items()
            if overlap >= minimum_overlap
        }
        if source.content.exact_key is not None:
            positions.update(exact_positions.get(source.content.exact_key, ()))
        for candidate_position in positions:
            overlap = overlap_by_candidate.get(candidate_position)
            if overlap is None:
                overlap = multiset_overlap_count(
                    source.content, candidates[candidate_position].content
                )
            if _passes_cheap_content_gate(
                source,
                candidates[candidate_position],
                policy,
                overlap_count=overlap,
            ):
                pairs[(source_position, candidate_position)] = overlap
    return pairs


def _retrieve_and_score(
    sources: Sequence[OrderedStatementRow],
    candidates: Sequence[OrderedStatementRow],
    *,
    source_offset: int,
    candidate_offset: int,
    policy: StatementAlignmentPolicy,
    evidence_by_pair: StatementEvidenceByPair | None,
    excluded_pairs: ExcludedStatementPairs,
    measure_timings: bool,
) -> tuple[
    tuple[_AdmissibleEdge, ...],
    int,
    float,
    float,
]:
    retrieval_started = perf_counter() if measure_timings else None
    local_pairs = _complete_candidate_overlaps(sources, candidates, policy=policy)
    retrieval_seconds = (
        perf_counter() - retrieval_started if retrieval_started is not None else 0.0
    )

    evidence_started = perf_counter() if measure_timings else None
    edges: list[_AdmissibleEdge] = []
    for (source_position, candidate_position), overlap in sorted(local_pairs.items()):
        source = sources[source_position]
        candidate = candidates[candidate_position]
        if (source.stable_id, candidate.stable_id) in excluded_pairs:
            continue
        evidence = _collect_evidence(
            source,
            candidate,
            evidence_by_pair,
            overlap_count=overlap,
        )
        if policy.admits(evidence):
            edges.append(
                _AdmissibleEdge(
                    source_offset + source_position,
                    candidate_offset + candidate_position,
                    source,
                    candidate,
                    evidence,
                )
            )
    evidence_seconds = (
        perf_counter() - evidence_started if evidence_started is not None else 0.0
    )
    return (
        tuple(edges),
        len(local_pairs),
        retrieval_seconds,
        evidence_seconds,
    )


def _chain_edge_indices(
    state: _ChainState, nodes: Sequence[_ChainNode]
) -> tuple[int, ...]:
    indices: list[int] = []
    node_index = state.tail_node
    while node_index is not None:
        node = nodes[node_index]
        indices.append(node.edge_index)
        node_index = node.previous_node
    indices.reverse()
    return tuple(indices)


def _edge_ids(
    state: _ChainState,
    edges: Sequence[_AdmissibleEdge],
    nodes: Sequence[_ChainNode],
) -> tuple[str, ...]:
    return tuple(
        edges[index].stable_edge_id for index in _chain_edge_indices(state, nodes)
    )


def _better_chain(
    left: _ChainState,
    right: _ChainState,
    edges: Sequence[_AdmissibleEdge],
    nodes: Sequence[_ChainNode],
) -> bool:
    if left.objective.value != right.objective.value:
        return left.objective.value > right.objective.value
    return _edge_ids(left, edges, nodes) < _edge_ids(right, edges, nodes)


class _ChainFenwickTree:
    def __init__(
        self,
        size: int,
        edges: Sequence[_AdmissibleEdge],
        nodes: Sequence[_ChainNode],
    ) -> None:
        self._states = [_ChainState()] * (size + 1)
        self._edges = edges
        self._nodes = nodes

    def update(self, position: int, state: _ChainState) -> None:
        while position < len(self._states):
            if _better_chain(state, self._states[position], self._edges, self._nodes):
                self._states[position] = state
            position += position & -position

    def best(self, position: int) -> _ChainState:
        state = _ChainState()
        while position:
            if _better_chain(self._states[position], state, self._edges, self._nodes):
                state = self._states[position]
            position -= position & -position
        return state


def _sparse_monotonic_assignment(
    edges: Sequence[_AdmissibleEdge], candidate_count: int
) -> tuple[_AdmissibleEdge, ...]:
    ordered = tuple(
        sorted(
            edges,
            key=lambda edge: (
                edge.source_position,
                edge.candidate_position,
                edge.stable_edge_id,
            ),
        )
    )
    nodes: list[_ChainNode] = []
    tree = _ChainFenwickTree(candidate_count, ordered, nodes)
    best = _ChainState()
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while (
            end < len(ordered)
            and ordered[end].source_position == ordered[cursor].source_position
        ):
            end += 1
        pending: list[tuple[int, _ChainState]] = []
        for edge_index in range(cursor, end):
            edge = ordered[edge_index]
            previous = tree.best(edge.candidate_position)
            node_index = len(nodes)
            nodes.append(_ChainNode(previous.tail_node, edge_index))
            state = _ChainState(previous.objective.add(edge.evidence), node_index)
            pending.append((edge.candidate_position + 1, state))
            if _better_chain(state, best, ordered, nodes):
                best = state
        for position, state in pending:
            tree.update(position, state)
        cursor = end
    return tuple(ordered[index] for index in _chain_edge_indices(best, nodes))


def _component_edges(
    edges: Sequence[_AdmissibleEdge],
    config: StatementAlignmentConfig,
) -> tuple[_UnorderedComponent, ...]:
    by_source: dict[int, list[int]] = {}
    by_candidate: dict[int, list[int]] = {}
    for index, edge in enumerate(edges):
        by_source.setdefault(edge.source_position, []).append(index)
        by_candidate.setdefault(edge.candidate_position, []).append(index)
    visited_edges: set[int] = set()
    expanded_sources: set[int] = set()
    expanded_candidates: set[int] = set()
    components: list[_UnorderedComponent] = []
    for seed_index, seed in enumerate(edges):
        if seed_index in visited_edges:
            continue
        source_positions = {seed.source_position}
        candidate_positions = {seed.candidate_position}
        queue: deque[tuple[SequenceSide, int]] = deque(
            (("source", seed.source_position), ("candidate", seed.candidate_position))
        )
        component_edge_indices: list[int] = []
        edge_count = 0
        oversized = False
        while queue:
            side, position = queue.popleft()
            if side == "source":
                if position in expanded_sources:
                    continue
                expanded_sources.add(position)
                adjacent = by_source[position]
            else:
                if position in expanded_candidates:
                    continue
                expanded_candidates.add(position)
                adjacent = by_candidate[position]
            for edge_index in adjacent:
                if edge_index in visited_edges:
                    continue
                visited_edges.add(edge_index)
                edge_count += 1
                edge = edges[edge_index]
                if edge.source_position not in source_positions:
                    source_positions.add(edge.source_position)
                    queue.append(("source", edge.source_position))
                if edge.candidate_position not in candidate_positions:
                    candidate_positions.add(edge.candidate_position)
                    queue.append(("candidate", edge.candidate_position))
                if not oversized:
                    component_edge_indices.append(edge_index)
                    oversized = (
                        len(source_positions) + len(candidate_positions)
                        > config.unordered_component_node_limit
                        or edge_count > config.unordered_component_edge_limit
                    )
                    if oversized:
                        component_edge_indices.clear()
        components.append(
            _UnorderedComponent(
                edges=tuple(edges[index] for index in component_edge_indices),
                source_positions=frozenset(source_positions),
                candidate_positions=frozenset(candidate_positions),
                edge_count=edge_count,
                oversized=oversized,
            )
        )
    return tuple(components)


def _unordered_component_assignment(
    edges: Sequence[_AdmissibleEdge],
) -> tuple[tuple[_AdmissibleEdge, ...], bool]:
    sources = sorted({edge.source_position for edge in edges})
    by_source = {
        source: tuple(
            sorted(
                (edge for edge in edges if edge.source_position == source),
                key=lambda edge: edge.stable_edge_id,
            )
        )
        for source in sources
    }
    best_objective = _Objective()
    best_edges: tuple[_AdmissibleEdge, ...] = ()
    best_ids: tuple[str, ...] = ()
    ambiguous = False

    def visit(
        source_cursor: int,
        used_candidates: frozenset[int],
        objective: _Objective,
        selected: tuple[_AdmissibleEdge, ...],
    ) -> None:
        nonlocal best_objective, best_edges, best_ids, ambiguous
        if source_cursor == len(sources):
            ids = tuple(sorted(edge.stable_edge_id for edge in selected))
            if objective.value > best_objective.value:
                best_objective = objective
                best_edges = selected
                best_ids = ids
                ambiguous = False
            elif objective.value == best_objective.value:
                if ids != best_ids:
                    ambiguous = True
                if ids < best_ids:
                    best_edges = selected
                    best_ids = ids
            return
        source = sources[source_cursor]
        visit(source_cursor + 1, used_candidates, objective, selected)
        for edge in by_source[source]:
            if edge.candidate_position in used_candidates:
                continue
            visit(
                source_cursor + 1,
                used_candidates | {edge.candidate_position},
                objective.add(edge.evidence),
                (*selected, edge),
            )

    visit(0, frozenset(), _Objective(), ())
    return tuple(sorted(best_edges, key=lambda edge: edge.source_position)), ambiguous


def _selected_edge(
    edge: _AdmissibleEdge, method: AssignmentMethod
) -> SelectedStatementEdge:
    return SelectedStatementEdge(
        source_id=edge.source.stable_id,
        candidate_id=edge.candidate.stable_id,
        source_sequence_index=edge.source.sequence_index,
        candidate_sequence_index=edge.candidate.sequence_index,
        evidence=edge.evidence,
        assignment_method=method,
    )


def _unlinked_rows(
    sources: Sequence[OrderedStatementRow],
    candidates: Sequence[OrderedStatementRow],
    selected: Sequence[SelectedStatementEdge],
    admitted_pairs: set[tuple[int, int]],
    *,
    order_independent: bool,
    source_abstentions: Mapping[int, AbstentionReason] | None = None,
    candidate_abstentions: Mapping[int, AbstentionReason] | None = None,
) -> tuple[UnlinkedStatementRow, ...]:
    source_position_by_id = {
        row.stable_id: position for position, row in enumerate(sources)
    }
    candidate_position_by_id = {
        row.stable_id: position for position, row in enumerate(candidates)
    }
    selected_source_positions = {
        source_position_by_id[edge.source_id] for edge in selected
    }
    selected_candidate_positions = {
        candidate_position_by_id[edge.candidate_id] for edge in selected
    }
    source_options: dict[int, set[int]] = {}
    candidate_options: dict[int, set[int]] = {}
    for source, candidate in admitted_pairs:
        source_options.setdefault(source, set()).add(candidate)
        candidate_options.setdefault(candidate, set()).add(source)

    def reason_for(
        position: int,
        options_by_position: Mapping[int, set[int]],
        selected_opposite_positions: set[int],
        abstentions: Mapping[int, AbstentionReason] | None,
    ) -> NoLinkReason:
        abstention = (abstentions or {}).get(position)
        if abstention is not None:
            return abstention
        options = options_by_position.get(position, set())
        if not options:
            return "no_admissible_pair"
        if options <= selected_opposite_positions:
            return "endpoint_assigned_elsewhere"
        if order_independent:
            raise AssertionError(
                "maximum-cardinality assignment left an unmatched admissible edge"
            )
        return "monotonicity_excluded"

    rows: list[UnlinkedStatementRow] = []
    for position, source in enumerate(sources):
        if position not in selected_source_positions:
            rows.append(
                UnlinkedStatementRow(
                    "source",
                    source.stable_id,
                    source.sequence_index,
                    reason_for(
                        position,
                        source_options,
                        selected_candidate_positions,
                        source_abstentions,
                    ),
                )
            )
    for position, candidate in enumerate(candidates):
        if position not in selected_candidate_positions:
            rows.append(
                UnlinkedStatementRow(
                    "candidate",
                    candidate.stable_id,
                    candidate.sequence_index,
                    reason_for(
                        position,
                        candidate_options,
                        selected_source_positions,
                        candidate_abstentions,
                    ),
                )
            )
    return tuple(rows)


def _trusted_alignment(
    sources: Sequence[OrderedStatementRow],
    candidates: Sequence[OrderedStatementRow],
    *,
    anchors: tuple[tuple[int, int], ...],
    policy: StatementAlignmentPolicy,
    evidence_by_pair: StatementEvidenceByPair | None,
    excluded_pairs: ExcludedStatementPairs,
    anchor_seconds: float,
    measure_timings: bool,
    collect_diagnostics: bool,
) -> StatementAlignmentResult:
    selected: list[SelectedStatementEdge] = []
    retrieved_pair_count = 0
    admitted_pairs: set[tuple[int, int]] = set()
    largest_gap_pair_count = 0
    monotonic_segment_count = 0
    retrieval_seconds = evidence_seconds = assignment_seconds = 0.0

    boundaries = [(-1, -1), *anchors, (len(sources), len(candidates))]
    for previous, current in zip(boundaries, boundaries[1:], strict=False):
        source_start = previous[0] + 1
        candidate_start = previous[1] + 1
        gap_sources = sources[source_start : current[0]]
        gap_candidates = candidates[candidate_start : current[1]]
        largest_gap_pair_count = max(
            largest_gap_pair_count, len(gap_sources) * len(gap_candidates)
        )
        if gap_sources and gap_candidates:
            monotonic_segment_count += 1
        (
            edges,
            gap_retrieved_pair_count,
            retrieval_elapsed,
            evidence_elapsed,
        ) = _retrieve_and_score(
            gap_sources,
            gap_candidates,
            source_offset=source_start,
            candidate_offset=candidate_start,
            policy=policy,
            evidence_by_pair=evidence_by_pair,
            excluded_pairs=excluded_pairs,
            measure_timings=measure_timings,
        )
        retrieved_pair_count += gap_retrieved_pair_count
        admitted_pairs.update(
            (edge.source_position, edge.candidate_position) for edge in edges
        )
        retrieval_seconds += retrieval_elapsed
        evidence_seconds += evidence_elapsed
        assignment_started = perf_counter() if measure_timings else None
        assigned = _sparse_monotonic_assignment(edges, len(candidates))
        if assignment_started is not None:
            assignment_seconds += perf_counter() - assignment_started
        selected.extend(
            _selected_edge(edge, "monotonic_assignment") for edge in assigned
        )

        if current[0] >= len(sources):
            continue
        source = sources[current[0]]
        candidate = candidates[current[1]]
        overlap = multiset_overlap_count(source.content, candidate.content)
        evidence_started = perf_counter() if measure_timings else None
        evidence = _collect_evidence(
            source,
            candidate,
            evidence_by_pair,
            overlap_count=overlap,
        )
        if evidence_started is not None:
            evidence_seconds += perf_counter() - evidence_started
        if not evidence.exact_safe_equal:
            raise AssertionError("exact anchor lost exact-safe equality")
        retrieved_pair_count += 1
        admitted_pairs.add(current)
        selected.append(
            SelectedStatementEdge(
                source.stable_id,
                candidate.stable_id,
                source.sequence_index,
                candidate.sequence_index,
                evidence,
                "exact_anchor",
            )
        )

    selected.sort(key=lambda edge: (edge.source_sequence_index, edge.source_id))
    observation = None
    if collect_diagnostics:
        statistics = StatementAlignmentStatistics(
            source_row_count=len(sources),
            candidate_row_count=len(candidates),
            unique_exact_edge_count=len(anchors),
            anchor_count=len(anchors),
            crossing_unique_exact_edge_count=0,
            largest_work_unit_pair_count=largest_gap_pair_count,
            monotonic_segment_count=monotonic_segment_count,
            unordered_component_count=0,
            retrieved_pair_count=retrieved_pair_count,
            evaluated_pair_count=retrieved_pair_count,
            admissible_edge_count=len(admitted_pairs),
            abstained_component_count=0,
            peak_matcher_bytes=0,
            phases=StatementAlignmentPhaseTimings(
                anchor_seconds,
                retrieval_seconds,
                evidence_seconds,
                assignment_seconds,
            ),
            abstention_reasons=(),
        )
        observation = StatementAlignmentObservation(
            statistics=statistics,
            policy_digest=policy.digest,
        )
    return StatementAlignmentResult(
        selected_edges=tuple(selected),
        unlinked_rows=_unlinked_rows(
            sources,
            candidates,
            selected,
            admitted_pairs,
            order_independent=False,
        ),
        order_disposition="trusted_monotonic",
        policy_id=policy.policy_id,
        observation=observation,
    )


def _order_independent_alignment(
    sources: Sequence[OrderedStatementRow],
    candidates: Sequence[OrderedStatementRow],
    *,
    unique_exact_edges: tuple[tuple[int, int], ...],
    crossing_count: int,
    crossing_order_contract: bool,
    policy: StatementAlignmentPolicy,
    config: StatementAlignmentConfig,
    evidence_by_pair: StatementEvidenceByPair | None,
    excluded_pairs: ExcludedStatementPairs,
    anchor_seconds: float,
    measure_timings: bool,
    collect_diagnostics: bool,
) -> StatementAlignmentResult:
    (
        edges,
        retrieved_pair_count,
        retrieval_seconds,
        evidence_seconds,
    ) = _retrieve_and_score(
        sources,
        candidates,
        source_offset=0,
        candidate_offset=0,
        policy=policy,
        evidence_by_pair=evidence_by_pair,
        excluded_pairs=excluded_pairs,
        measure_timings=measure_timings,
    )
    admitted_pairs = {(edge.source_position, edge.candidate_position) for edge in edges}
    component_started = perf_counter() if measure_timings else None
    components = _component_edges(edges, config)
    component_discovery_seconds = (
        perf_counter() - component_started if component_started is not None else 0.0
    )
    selected: list[SelectedStatementEdge] = []
    source_abstentions: dict[int, AbstentionReason] = {}
    candidate_abstentions: dict[int, AbstentionReason] = {}
    abstention_reasons: list[AbstentionReason] | None = (
        [] if collect_diagnostics else None
    )
    abstained_component_count = 0
    assignment_started = perf_counter() if measure_timings else None
    for component in components:
        component_sources = component.source_positions
        component_candidates = component.candidate_positions
        if component.oversized:
            abstained_component_count += 1
            if abstention_reasons is not None:
                abstention_reasons.append("unordered_component_oversized")
            source_abstentions.update(
                (position, "unordered_component_oversized")
                for position in component_sources
            )
            candidate_abstentions.update(
                (position, "unordered_component_oversized")
                for position in component_candidates
            )
            continue
        component_selected, ambiguous = _unordered_component_assignment(component.edges)
        if ambiguous:
            abstained_component_count += 1
            if abstention_reasons is not None:
                abstention_reasons.append("unordered_component_ambiguous")
            source_abstentions.update(
                (position, "unordered_component_ambiguous")
                for position in component_sources
            )
            candidate_abstentions.update(
                (position, "unordered_component_ambiguous")
                for position in component_candidates
            )
            continue
        selected.extend(
            _selected_edge(edge, "unordered_assignment") for edge in component_selected
        )
    assignment_seconds = (
        perf_counter() - assignment_started if assignment_started is not None else 0.0
    )
    selected.sort(key=lambda edge: (edge.source_sequence_index, edge.source_id))
    observation = None
    if collect_diagnostics:
        assert abstention_reasons is not None
        statistics = StatementAlignmentStatistics(
            source_row_count=len(sources),
            candidate_row_count=len(candidates),
            unique_exact_edge_count=len(unique_exact_edges),
            anchor_count=0,
            crossing_unique_exact_edge_count=crossing_count,
            largest_work_unit_pair_count=max(
                (component.edge_count for component in components), default=0
            ),
            monotonic_segment_count=0,
            unordered_component_count=len(components),
            retrieved_pair_count=retrieved_pair_count,
            evaluated_pair_count=retrieved_pair_count,
            admissible_edge_count=len(edges),
            abstained_component_count=abstained_component_count,
            peak_matcher_bytes=0,
            phases=StatementAlignmentPhaseTimings(
                anchor_seconds=anchor_seconds,
                retrieval_seconds=retrieval_seconds,
                evidence_seconds=evidence_seconds,
                assignment_seconds=assignment_seconds,
                component_discovery_seconds=component_discovery_seconds,
            ),
            abstention_reasons=tuple(abstention_reasons),
        )
        observation = StatementAlignmentObservation(
            statistics=statistics,
            policy_digest=policy.digest,
        )
    return StatementAlignmentResult(
        selected_edges=tuple(selected),
        unlinked_rows=_unlinked_rows(
            sources,
            candidates,
            selected,
            admitted_pairs,
            order_independent=True,
            source_abstentions=source_abstentions,
            candidate_abstentions=candidate_abstentions,
        ),
        order_disposition=(
            "crossing_anchors_order_independent"
            if crossing_order_contract
            else "untrusted_order_independent"
        ),
        policy_id=policy.policy_id,
        observation=observation,
    )


def align_statements(
    source_rows: Sequence[OrderedStatementRow],
    candidate_rows: Sequence[OrderedStatementRow],
    *,
    order_contract: InputOrderContract,
    policy: StatementAlignmentPolicy = DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    config: StatementAlignmentConfig = StatementAlignmentConfig(),
    evidence_by_pair: StatementEvidenceByPair | None = None,
    excluded_pairs: ExcludedStatementPairs = frozenset(),
    collect_diagnostics: bool = True,
    measure_memory: bool = True,
    measure_timings: bool = True,
) -> StatementAlignmentResult:
    """Run the definitive sparse matcher under an explicit order contract."""

    if order_contract not in ("trusted", "untrusted"):
        raise ValueError("statement alignment requires an explicit order contract")
    if not isinstance(policy, StatementAlignmentPolicy):
        raise TypeError("statement alignment policy must be typed")
    if not isinstance(config, StatementAlignmentConfig):
        raise TypeError("statement alignment config must be typed")
    if not isinstance(collect_diagnostics, bool):
        raise TypeError("statement alignment diagnostic collection must be boolean")
    if not isinstance(measure_memory, bool):
        raise TypeError("statement alignment memory measurement must be boolean")
    if not isinstance(measure_timings, bool):
        raise TypeError("statement alignment timing measurement must be boolean")
    if not isinstance(excluded_pairs, Set) or any(
        not isinstance(pair, tuple)
        or len(pair) != 2
        or any(not isinstance(identity, str) or not identity for identity in pair)
        for pair in excluded_pairs
    ):
        raise TypeError("excluded statement pairs must contain stable identity pairs")

    measure_memory = collect_diagnostics and measure_memory
    measure_timings = collect_diagnostics and measure_timings
    started_tracing = measure_memory and not tracemalloc.is_tracing()
    if started_tracing:
        tracemalloc.start()
    starting_current = tracemalloc.get_traced_memory()[0] if measure_memory else 0
    try:
        anchor_started = perf_counter() if measure_timings else None
        sources = _ordered_rows(source_rows, "source")
        candidates = _ordered_rows(candidate_rows, "candidate")
        unique_exact_edges = _unique_exact_edges(sources, candidates, excluded_pairs)
        monotonic_exact_edges = _longest_monotonic_exact_edges(unique_exact_edges)
        crossing_count = len(unique_exact_edges) - len(monotonic_exact_edges)
        anchor_seconds = (
            perf_counter() - anchor_started if anchor_started is not None else 0.0
        )
        if order_contract == "trusted" and crossing_count == 0:
            result = _trusted_alignment(
                sources,
                candidates,
                anchors=unique_exact_edges,
                policy=policy,
                evidence_by_pair=evidence_by_pair,
                excluded_pairs=excluded_pairs,
                anchor_seconds=anchor_seconds,
                measure_timings=measure_timings,
                collect_diagnostics=collect_diagnostics,
            )
        else:
            result = _order_independent_alignment(
                sources,
                candidates,
                unique_exact_edges=unique_exact_edges,
                crossing_count=crossing_count,
                crossing_order_contract=order_contract == "trusted",
                policy=policy,
                config=config,
                evidence_by_pair=evidence_by_pair,
                excluded_pairs=excluded_pairs,
                anchor_seconds=anchor_seconds,
                measure_timings=measure_timings,
                collect_diagnostics=collect_diagnostics,
            )
        if measure_memory:
            _, peak = tracemalloc.get_traced_memory()
            peak_bytes = max(0, peak - starting_current)
            observation = result._require_observation()
            result = replace(
                result,
                observation=replace(
                    observation,
                    statistics=replace(
                        observation.statistics, peak_matcher_bytes=peak_bytes
                    ),
                ),
            )
        return result
    finally:
        if started_tracing:
            tracemalloc.stop()


__all__ = [
    "AbstentionReason",
    "AssignmentMethod",
    "DEFINITIVE_STATEMENT_ALIGNMENT_POLICY",
    "ExcludedStatementPairs",
    "InputOrderContract",
    "NoLinkReason",
    "OrderDisposition",
    "OrderedStatementRow",
    "STATEMENT_ALIGNMENT_ALGORITHM_VERSION",
    "SelectedStatementEdge",
    "SequenceSide",
    "StatementAlignmentConfig",
    "StatementAlignmentPhaseTimings",
    "StatementAlignmentObservation",
    "StatementAlignmentPolicy",
    "StatementAlignmentResult",
    "StatementAlignmentStatistics",
    "StatementEvidenceByPair",
    "UnlinkedStatementRow",
    "align_statements",
]
