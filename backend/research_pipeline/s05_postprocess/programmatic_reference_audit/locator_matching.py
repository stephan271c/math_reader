"""Match comparable reference entries whose locator strings nearly agree.

Fuzzy matching is intentionally partitioned by comparable identity category:
statement references must share type, semantic locators must share citation
items, and equations only compare to equations. Ambiguous candidates are
reported instead of forced into a single mismatch.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, TypedDict

from rapidfuzz import fuzz

from .audit_config import (
    ReferenceFuzzyConfig,
    ReferenceFuzzyWeights,
)
from .comparable_entries import (
    ComparableReferenceEntryPayload,
    ReferenceMismatchRecordPayload,
    build_mismatch_record,
)


__all__ = [
    "LocatorCandidateEdge",
    "LocatorSimilarityScore",
    "build_locator_candidate_edges",
    "compatible_partition_key",
    "consume_exact_matches",
    "locator_segments",
    "locator_similarity",
    "ordered_fuzzy_match",
    "pair_same_locator_wrong_type",
]


class LocatorSimilarityScore(TypedDict):
    """Locator-only score features recorded in audit mismatch payloads."""

    edit_ratio: float
    partial_ratio: float
    effective_edit_ratio: float
    prefix_segment_ratio: float
    common_prefix_segments: int
    segment_count_match: bool
    tail_numeric_delta: int | None
    differing_segment_position: int | None
    differing_segment_delta: int | None
    single_segment_numeric_typo: bool
    composite: float


class LocatorCandidateEdge(TypedDict):
    structured_index: int
    programmatic_index: int
    structured_entry: ComparableReferenceEntryPayload
    programmatic_entry: ComparableReferenceEntryPayload
    score: LocatorSimilarityScore
    high_confidence: bool
    structured_best_alternative_margin: float
    programmatic_best_alternative_margin: float


class _LocatorCandidateEdgeDraft(TypedDict):
    structured_index: int
    programmatic_index: int
    structured_entry: ComparableReferenceEntryPayload
    programmatic_entry: ComparableReferenceEntryPayload
    score: LocatorSimilarityScore


LocatorScorePredicate = Callable[[LocatorSimilarityScore], bool]


def _required_locator(value: Any, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} locator must be a non-empty string")
    return value


def locator_segments(locator: str) -> list[str]:
    return [segment for segment in locator.split(".") if segment]


def _trailing_numeric_delta(left: str, right: str) -> int | None:
    left_segments = locator_segments(left)
    right_segments = locator_segments(right)
    if not left_segments or not right_segments:
        return None
    left_tail = left_segments[-1]
    right_tail = right_segments[-1]
    if left_tail.isdigit() and right_tail.isdigit():
        return abs(int(left_tail) - int(right_tail))
    return None


def _single_segment_numeric_typo(
    left_segments: list[str], right_segments: list[str]
) -> tuple[bool, int | None, int | None]:
    if len(left_segments) != len(right_segments) or not left_segments:
        return False, None, None
    differing_positions = [
        idx
        for idx, (left_segment, right_segment) in enumerate(
            zip(left_segments, right_segments)
        )
        if left_segment != right_segment
    ]
    if len(differing_positions) != 1:
        return False, None, None
    position = differing_positions[0]
    left_segment = left_segments[position]
    right_segment = right_segments[position]
    if not (left_segment.isdigit() and right_segment.isdigit()):
        return False, position, None
    return (
        abs(int(left_segment) - int(right_segment)) == 1,
        position,
        abs(int(left_segment) - int(right_segment)),
    )


def locator_similarity(
    left: str,
    right: str,
    composite_weights: ReferenceFuzzyWeights | None = None,
) -> LocatorSimilarityScore:
    """Score locator proximity using edit distance, partial overlap, and prefix."""
    composite_weights = composite_weights or ReferenceFuzzyWeights()
    left_text = _required_locator(left, context="left")
    right_text = _required_locator(right, context="right")
    edit_ratio = float(fuzz.ratio(left_text, right_text))
    partial_ratio = float(fuzz.partial_ratio(left_text, right_text))
    left_segments = locator_segments(left_text)
    right_segments = locator_segments(right_text)
    common_prefix = 0
    for left_segment, right_segment in zip(left_segments, right_segments):
        if left_segment != right_segment:
            break
        common_prefix += 1
    max_segment_count = max(len(left_segments), len(right_segments), 1)
    prefix_segment_ratio = (common_prefix / max_segment_count) * 100.0
    segment_count_match = len(left_segments) == len(right_segments)
    tail_numeric_delta = _trailing_numeric_delta(left_text, right_text)
    single_segment_numeric_typo, differing_segment_position, differing_segment_delta = (
        _single_segment_numeric_typo(
            left_segments,
            right_segments,
        )
    )

    composite = (
        composite_weights.edit * edit_ratio
        + composite_weights.partial * partial_ratio
        + composite_weights.prefix * prefix_segment_ratio
    )
    if not segment_count_match:
        composite -= 8.0
    if tail_numeric_delta is not None:
        composite -= min(tail_numeric_delta, 5) * 3.0
    if single_segment_numeric_typo:
        composite += 30.0
    effective_edit_ratio = max(edit_ratio, partial_ratio)

    return {
        "edit_ratio": round(edit_ratio, 4),
        "partial_ratio": round(partial_ratio, 4),
        "effective_edit_ratio": round(effective_edit_ratio, 4),
        "prefix_segment_ratio": round(prefix_segment_ratio, 4),
        "common_prefix_segments": common_prefix,
        "segment_count_match": segment_count_match,
        "tail_numeric_delta": tail_numeric_delta,
        "differing_segment_position": differing_segment_position,
        "differing_segment_delta": differing_segment_delta,
        "single_segment_numeric_typo": single_segment_numeric_typo,
        "composite": round(composite, 4),
    }


def compatible_partition_key(
    entry: ComparableReferenceEntryPayload,
) -> tuple[Any, ...] | None:
    """Return the fuzzy-match partition for entries that are safe to compare."""
    category = entry.get("category")
    if category == "statement":
        return ("statement", entry.get("statement_type"))
    if category == "semantic_locator":
        return (
            "semantic_locator",
            entry.get("statement_type"),
            tuple(entry.get("citation_items") or []),
        )
    if category == "equation":
        return ("equation",)
    return None


def _is_wrong_type_candidate(
    structured_entry: ComparableReferenceEntryPayload,
    programmatic_entry: ComparableReferenceEntryPayload,
) -> bool:
    return (
        structured_entry.get("category") == "statement"
        and programmatic_entry.get("category") == "statement"
        and structured_entry.get("locator") == programmatic_entry.get("locator")
        and structured_entry.get("statement_type")
        != programmatic_entry.get("statement_type")
    )


def pair_same_locator_wrong_type(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
) -> tuple[
    list[ComparableReferenceEntryPayload],
    list[ComparableReferenceEntryPayload],
    list[ReferenceMismatchRecordPayload],
]:
    remaining_programmatic = list(programmatic_entries)
    remaining_structured: list[ComparableReferenceEntryPayload] = []
    mismatches: list[ReferenceMismatchRecordPayload] = []

    for structured_entry in structured_entries:
        match_index = next(
            (
                idx
                for idx, programmatic_entry in enumerate(remaining_programmatic)
                if _is_wrong_type_candidate(structured_entry, programmatic_entry)
            ),
            None,
        )
        if match_index is None:
            remaining_structured.append(structured_entry)
            continue

        programmatic_entry = remaining_programmatic.pop(match_index)
        mismatches.append(
            build_mismatch_record(
                issue_type="same_locator_wrong_type",
                structured_entry=structured_entry,
                programmatic_entry=programmatic_entry,
            )
        )

    return remaining_structured, remaining_programmatic, mismatches


def _build_locator_edge(
    structured_index: int,
    programmatic_index: int,
    structured_entry: ComparableReferenceEntryPayload,
    programmatic_entry: ComparableReferenceEntryPayload,
    fuzzy_config: ReferenceFuzzyConfig,
    score_is_eligible: LocatorScorePredicate,
) -> _LocatorCandidateEdgeDraft | None:
    if compatible_partition_key(structured_entry) != compatible_partition_key(
        programmatic_entry
    ):
        return None
    if structured_entry.get("signature") == programmatic_entry.get("signature"):
        return None

    structured_locator = _required_locator(
        structured_entry.get("locator"),
        context=f"structured reference {structured_index}",
    )
    programmatic_locator = _required_locator(
        programmatic_entry.get("locator"),
        context=f"programmatic reference {programmatic_index}",
    )
    score = locator_similarity(
        structured_locator,
        programmatic_locator,
        fuzzy_config.composite_weights,
    )
    if not score_is_eligible(score):
        return None

    return {
        "structured_index": structured_index,
        "programmatic_index": programmatic_index,
        "structured_entry": structured_entry,
        "programmatic_entry": programmatic_entry,
        "score": score,
    }


def _score_meets_ambiguity_threshold(
    score: LocatorSimilarityScore,
    fuzzy_config: ReferenceFuzzyConfig,
) -> bool:
    return (
        score["composite"] >= fuzzy_config.ambig_min_composite
        and score["effective_edit_ratio"] >= fuzzy_config.ambig_min_edit
    )


def build_locator_candidate_edges(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
    *,
    score_is_eligible: LocatorScorePredicate | None = None,
) -> list[LocatorCandidateEdge]:
    """Build eligible fuzzy edges and annotate one-sided alternative margins."""
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    if score_is_eligible is None:

        def score_is_eligible(score: LocatorSimilarityScore) -> bool:
            return _score_meets_ambiguity_threshold(score, fuzzy_config)

    edge_drafts: list[_LocatorCandidateEdgeDraft] = []
    for structured_index, structured_entry in enumerate(structured_entries):
        for programmatic_index, programmatic_entry in enumerate(programmatic_entries):
            edge = _build_locator_edge(
                structured_index,
                programmatic_index,
                structured_entry,
                programmatic_entry,
                fuzzy_config,
                score_is_eligible,
            )
            if edge is not None:
                edge_drafts.append(edge)

    return _annotate_edge_confidence(edge_drafts, fuzzy_config)


def _build_locator_candidate_edge_views(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
    *,
    review_score_is_eligible: LocatorScorePredicate,
) -> tuple[list[LocatorCandidateEdge], list[LocatorCandidateEdge]]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()

    def score_is_eligible(score: LocatorSimilarityScore) -> bool:
        return _score_meets_ambiguity_threshold(
            score, fuzzy_config
        ) or review_score_is_eligible(score)

    edge_drafts: list[_LocatorCandidateEdgeDraft] = []
    for structured_index, structured_entry in enumerate(structured_entries):
        for programmatic_index, programmatic_entry in enumerate(programmatic_entries):
            edge = _build_locator_edge(
                structured_index,
                programmatic_index,
                structured_entry,
                programmatic_entry,
                fuzzy_config,
                score_is_eligible,
            )
            if edge is not None:
                edge_drafts.append(edge)

    audit_drafts = [
        edge
        for edge in edge_drafts
        if _score_meets_ambiguity_threshold(edge["score"], fuzzy_config)
    ]
    review_drafts = [
        edge for edge in edge_drafts if review_score_is_eligible(edge["score"])
    ]
    return (
        _annotate_edge_confidence(audit_drafts, fuzzy_config),
        _annotate_edge_confidence(review_drafts, fuzzy_config),
    )


def _annotate_edge_confidence(
    edges: list[_LocatorCandidateEdgeDraft],
    fuzzy_config: ReferenceFuzzyConfig,
) -> list[LocatorCandidateEdge]:
    by_structured: dict[int, list[_LocatorCandidateEdgeDraft]] = defaultdict(list)
    by_programmatic: dict[int, list[_LocatorCandidateEdgeDraft]] = defaultdict(list)
    for edge in edges:
        by_structured[edge["structured_index"]].append(edge)
        by_programmatic[edge["programmatic_index"]].append(edge)

    for bucket in list(by_structured.values()) + list(by_programmatic.values()):
        bucket.sort(key=lambda edge: edge["score"]["composite"], reverse=True)

    annotated_edges: list[LocatorCandidateEdge] = []
    for edge in edges:
        structured_bucket = by_structured[edge["structured_index"]]
        programmatic_bucket = by_programmatic[edge["programmatic_index"]]
        structured_runner_up = (
            structured_bucket[1]["score"]["composite"]
            if len(structured_bucket) > 1
            else None
        )
        programmatic_runner_up = (
            programmatic_bucket[1]["score"]["composite"]
            if len(programmatic_bucket) > 1
            else None
        )
        structured_margin = (
            edge["score"]["composite"] - structured_runner_up
            if structured_runner_up is not None
            else edge["score"]["composite"]
        )
        programmatic_margin = (
            edge["score"]["composite"] - programmatic_runner_up
            if programmatic_runner_up is not None
            else edge["score"]["composite"]
        )
        max_segment_count = max(
            len(locator_segments(edge["structured_entry"].get("locator"))),
            len(locator_segments(edge["programmatic_entry"].get("locator"))),
            1,
        )
        same_parent_context = (
            edge["score"]["common_prefix_segments"] >= max_segment_count - 1
        )
        annotated_edges.append(
            {
                "structured_index": edge["structured_index"],
                "programmatic_index": edge["programmatic_index"],
                "structured_entry": edge["structured_entry"],
                "programmatic_entry": edge["programmatic_entry"],
                "score": edge["score"],
                "high_confidence": (
                    edge["score"]["composite"] >= fuzzy_config.high_min_composite
                    and edge["score"]["effective_edit_ratio"]
                    >= fuzzy_config.high_min_edit
                    and structured_margin >= fuzzy_config.margin_min
                    and programmatic_margin >= fuzzy_config.margin_min
                    and same_parent_context
                ),
                "structured_best_alternative_margin": structured_margin,
                "programmatic_best_alternative_margin": programmatic_margin,
            }
        )
    return annotated_edges


def _run_ordered_match_dp(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    edge_lookup: dict[tuple[int, int], LocatorCandidateEdge],
) -> set[tuple[int, int]]:
    """Choose high-confidence pairs while preserving reference order on both sides."""
    rows = len(structured_entries)
    cols = len(programmatic_entries)
    dp = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    choice: list[list[tuple[str, int, int] | None]] = [
        [None] * (cols + 1) for _ in range(rows + 1)
    ]

    for i in range(rows - 1, -1, -1):
        for j in range(cols - 1, -1, -1):
            best_score = dp[i + 1][j]
            best_choice: tuple[str, int, int] | None = ("skip_structured", i + 1, j)

            if dp[i][j + 1] > best_score:
                best_score = dp[i][j + 1]
                best_choice = ("skip_programmatic", i, j + 1)

            edge = edge_lookup.get((i, j))
            if edge is not None:
                match_score = edge["score"]["composite"] + dp[i + 1][j + 1]
                if match_score > best_score:
                    best_score = match_score
                    best_choice = ("match", i + 1, j + 1)

            dp[i][j] = best_score
            choice[i][j] = best_choice

    matches: set[tuple[int, int]] = set()
    i = 0
    j = 0
    while i < rows and j < cols:
        next_choice = choice[i][j]
        if next_choice is None:
            break
        action, next_i, next_j = next_choice
        if action == "match":
            matches.add((i, j))
        i, j = next_i, next_j
    return matches


def _ambiguity_record(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    candidate_pairs: list[dict[str, Any]],
) -> ReferenceMismatchRecordPayload:
    return {
        "issue_type": "ambiguous",
        "structured_identities": [entry["signature"] for entry in structured_entries],
        "programmatic_identities": [
            entry["signature"] for entry in programmatic_entries
        ],
        "candidate_pairs": candidate_pairs,
    }


def _ordered_fuzzy_partition_match(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
    *,
    candidate_edges: list[LocatorCandidateEdge] | None = None,
) -> tuple[
    list[ComparableReferenceEntryPayload],
    list[ComparableReferenceEntryPayload],
    list[ReferenceMismatchRecordPayload],
    list[ReferenceMismatchRecordPayload],
]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    edges = (
        candidate_edges
        if candidate_edges is not None
        else build_locator_candidate_edges(
            structured_entries,
            programmatic_entries,
            fuzzy_config,
        )
    )

    if not edges:
        return structured_entries, programmatic_entries, [], []
    high_confidence_lookup = {
        (edge["structured_index"], edge["programmatic_index"]): edge
        for edge in edges
        if edge["high_confidence"]
    }
    matched_pairs = _run_ordered_match_dp(
        structured_entries, programmatic_entries, high_confidence_lookup
    )

    used_structured = {left for left, _ in matched_pairs}
    used_programmatic = {right for _, right in matched_pairs}
    mismatches = [
        build_mismatch_record(
            issue_type="same_type_wrong_locator",
            structured_entry=structured_entries[left],
            programmatic_entry=programmatic_entries[right],
            match_confidence="high",
            match_score=high_confidence_lookup[(left, right)]["score"],
            structured_best_alternative_margin=high_confidence_lookup[(left, right)][
                "structured_best_alternative_margin"
            ],
            programmatic_best_alternative_margin=high_confidence_lookup[(left, right)][
                "programmatic_best_alternative_margin"
            ],
        )
        for left, right in sorted(matched_pairs)
    ]

    leftover_structured = [
        entry
        for idx, entry in enumerate(structured_entries)
        if idx not in used_structured
    ]
    leftover_programmatic = [
        entry
        for idx, entry in enumerate(programmatic_entries)
        if idx not in used_programmatic
    ]

    leftover_structured_map = {
        idx: position
        for position, (idx, _) in enumerate(
            (
                item
                for item in enumerate(structured_entries)
                if item[0] not in used_structured
            )
        )
    }
    leftover_programmatic_map = {
        idx: position
        for position, (idx, _) in enumerate(
            (
                item
                for item in enumerate(programmatic_entries)
                if item[0] not in used_programmatic
            )
        )
    }

    eligible_edges = [
        edge
        for edge in edges
        if edge["structured_index"] not in used_structured
        and edge["programmatic_index"] not in used_programmatic
    ]

    if not eligible_edges:
        return leftover_structured, leftover_programmatic, mismatches, []

    graph: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    for edge in eligible_edges:
        left_node = ("s", edge["structured_index"])
        right_node = ("p", edge["programmatic_index"])
        graph[left_node].add(right_node)
        graph[right_node].add(left_node)

    visited: set[tuple[str, int]] = set()
    ambiguity_records: list[ReferenceMismatchRecordPayload] = []
    ambiguous_structured_indices: set[int] = set()
    ambiguous_programmatic_indices: set[int] = set()
    for node in list(graph):
        if node in visited:
            continue
        stack = [node]
        component_nodes: set[tuple[str, int]] = set()
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component_nodes.add(current)
            stack.extend(
                neighbor for neighbor in graph[current] if neighbor not in visited
            )

        structured_component_indices = sorted(
            idx for side, idx in component_nodes if side == "s"
        )
        programmatic_component_indices = sorted(
            idx for side, idx in component_nodes if side == "p"
        )
        if not structured_component_indices or not programmatic_component_indices:
            continue

        candidate_pairs: list[dict[str, Any]] = []
        for structured_index in structured_component_indices:
            for programmatic_index in programmatic_component_indices:
                edge = next(
                    (
                        eligible_edge
                        for eligible_edge in eligible_edges
                        if eligible_edge["structured_index"] == structured_index
                        and eligible_edge["programmatic_index"] == programmatic_index
                    ),
                    None,
                )
                if edge is None:
                    continue
                candidate_pairs.append(
                    {
                        "structured_identity": structured_entries[structured_index][
                            "signature"
                        ],
                        "programmatic_identity": programmatic_entries[
                            programmatic_index
                        ]["signature"],
                        "score": edge["score"],
                        "high_confidence": edge["high_confidence"],
                        "structured_best_alternative_margin": round(
                            edge["structured_best_alternative_margin"], 4
                        ),
                        "programmatic_best_alternative_margin": round(
                            edge["programmatic_best_alternative_margin"], 4
                        ),
                    }
                )

        ambiguity_records.append(
            _ambiguity_record(
                [structured_entries[idx] for idx in structured_component_indices],
                [programmatic_entries[idx] for idx in programmatic_component_indices],
                candidate_pairs,
            )
        )
        ambiguous_structured_indices.update(structured_component_indices)
        ambiguous_programmatic_indices.update(programmatic_component_indices)

    final_structured = [
        entry
        for idx, entry in enumerate(leftover_structured)
        if idx
        not in {
            leftover_structured_map[src_idx]
            for src_idx in ambiguous_structured_indices
            if src_idx in leftover_structured_map
        }
    ]
    final_programmatic = [
        entry
        for idx, entry in enumerate(leftover_programmatic)
        if idx
        not in {
            leftover_programmatic_map[src_idx]
            for src_idx in ambiguous_programmatic_indices
            if src_idx in leftover_programmatic_map
        }
    ]

    return final_structured, final_programmatic, mismatches, ambiguity_records


def _ordered_fuzzy_match(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
    *,
    candidate_edges: list[LocatorCandidateEdge] | None = None,
) -> tuple[
    list[ComparableReferenceEntryPayload],
    list[ComparableReferenceEntryPayload],
    list[ReferenceMismatchRecordPayload],
    list[ReferenceMismatchRecordPayload],
]:
    fuzzy_config = fuzzy_config or ReferenceFuzzyConfig()
    partitioned_structured: dict[
        tuple[Any, ...], list[ComparableReferenceEntryPayload]
    ] = defaultdict(list)
    partitioned_structured_indices: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    partitioned_programmatic: dict[
        tuple[Any, ...], list[ComparableReferenceEntryPayload]
    ] = defaultdict(list)
    partitioned_programmatic_indices: dict[tuple[Any, ...], list[int]] = defaultdict(
        list
    )
    remaining_structured: list[ComparableReferenceEntryPayload] = []
    remaining_programmatic: list[ComparableReferenceEntryPayload] = []

    for index, entry in enumerate(structured_entries):
        partition_key = compatible_partition_key(entry)
        if partition_key is None:
            remaining_structured.append(entry)
            continue
        partitioned_structured[partition_key].append(entry)
        partitioned_structured_indices[partition_key].append(index)

    for index, entry in enumerate(programmatic_entries):
        partition_key = compatible_partition_key(entry)
        if partition_key is None:
            remaining_programmatic.append(entry)
            continue
        partitioned_programmatic[partition_key].append(entry)
        partitioned_programmatic_indices[partition_key].append(index)

    mismatches: list[ReferenceMismatchRecordPayload] = []
    ambiguity_records: list[ReferenceMismatchRecordPayload] = []
    all_partition_keys = sorted(
        set(partitioned_structured) | set(partitioned_programmatic)
    )
    for partition_key in all_partition_keys:
        partition_structured = partitioned_structured.get(partition_key, [])
        partition_programmatic = partitioned_programmatic.get(partition_key, [])
        if not partition_structured:
            remaining_programmatic.extend(partition_programmatic)
            continue
        if not partition_programmatic:
            remaining_structured.extend(partition_structured)
            continue

        partition_candidate_edges: list[LocatorCandidateEdge] | None = None
        if candidate_edges is not None:
            structured_index_map = {
                global_index: local_index
                for local_index, global_index in enumerate(
                    partitioned_structured_indices.get(partition_key, [])
                )
            }
            programmatic_index_map = {
                global_index: local_index
                for local_index, global_index in enumerate(
                    partitioned_programmatic_indices.get(partition_key, [])
                )
            }
            partition_candidate_edges = []
            for edge in candidate_edges:
                structured_local_index = structured_index_map.get(
                    edge["structured_index"]
                )
                programmatic_local_index = programmatic_index_map.get(
                    edge["programmatic_index"]
                )
                if structured_local_index is None or programmatic_local_index is None:
                    continue
                partition_candidate_edges.append(
                    {
                        **edge,
                        "structured_index": structured_local_index,
                        "programmatic_index": programmatic_local_index,
                        "structured_entry": partition_structured[
                            structured_local_index
                        ],
                        "programmatic_entry": partition_programmatic[
                            programmatic_local_index
                        ],
                    }
                )

        (
            leftover_structured,
            leftover_programmatic,
            partition_mismatches,
            partition_ambiguities,
        ) = _ordered_fuzzy_partition_match(
            partition_structured,
            partition_programmatic,
            fuzzy_config,
            candidate_edges=partition_candidate_edges,
        )
        remaining_structured.extend(leftover_structured)
        remaining_programmatic.extend(leftover_programmatic)
        mismatches.extend(partition_mismatches)
        ambiguity_records.extend(partition_ambiguities)

    return remaining_structured, remaining_programmatic, mismatches, ambiguity_records


def ordered_fuzzy_match(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    fuzzy_config: ReferenceFuzzyConfig | None = None,
) -> tuple[
    list[ComparableReferenceEntryPayload],
    list[ComparableReferenceEntryPayload],
    list[ReferenceMismatchRecordPayload],
    list[ReferenceMismatchRecordPayload],
]:
    """Pair high-confidence wrong locators and return ambiguous leftovers."""
    return _ordered_fuzzy_match(
        structured_entries,
        programmatic_entries,
        fuzzy_config,
    )


def consume_exact_matches(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
) -> tuple[
    list[ComparableReferenceEntryPayload],
    list[ComparableReferenceEntryPayload],
    int,
]:
    """Remove one programmatic entry for each exact normalized signature match."""
    remaining_programmatic = list(programmatic_entries)
    exact_match_count = 0
    remaining_structured: list[ComparableReferenceEntryPayload] = []
    for structured_entry in structured_entries:
        match_index = next(
            (
                idx
                for idx, programmatic_entry in enumerate(remaining_programmatic)
                if programmatic_entry["signature"] == structured_entry["signature"]
            ),
            None,
        )
        if match_index is None:
            remaining_structured.append(structured_entry)
            continue
        exact_match_count += 1
        remaining_programmatic.pop(match_index)
    return remaining_structured, remaining_programmatic, exact_match_count


def _pair_statement_mismatches(
    structured_entries: list[ComparableReferenceEntryPayload],
    programmatic_entries: list[ComparableReferenceEntryPayload],
    *,
    issue_type: str,
) -> tuple[
    list[ComparableReferenceEntryPayload],
    list[ComparableReferenceEntryPayload],
    list[ReferenceMismatchRecordPayload],
]:
    remaining_programmatic = list(programmatic_entries)
    remaining_structured: list[ComparableReferenceEntryPayload] = []
    mismatches: list[ReferenceMismatchRecordPayload] = []

    for structured_entry in structured_entries:
        if structured_entry.get("category") != "statement":
            remaining_structured.append(structured_entry)
            continue

        match_index = None
        for idx, programmatic_entry in enumerate(remaining_programmatic):
            if programmatic_entry.get("category") != "statement":
                continue
            if issue_type == "same_type_wrong_locator":
                if programmatic_entry.get("statement_type") == structured_entry.get(
                    "statement_type"
                ) and programmatic_entry.get("locator") != structured_entry.get(
                    "locator"
                ):
                    match_index = idx
                    break
            elif issue_type == "same_locator_wrong_type":
                if programmatic_entry.get("locator") == structured_entry.get(
                    "locator"
                ) and programmatic_entry.get("statement_type") != structured_entry.get(
                    "statement_type"
                ):
                    match_index = idx
                    break

        if match_index is None:
            remaining_structured.append(structured_entry)
            continue

        programmatic_entry = remaining_programmatic.pop(match_index)
        mismatches.append(
            build_mismatch_record(
                issue_type=issue_type,
                structured_entry=structured_entry,
                programmatic_entry=programmatic_entry,
            )
        )

    return remaining_structured, remaining_programmatic, mismatches
