"""Small, score-free evidence primitives shared by matching domains."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenEditCounts:
    """Deterministic whole-sequence edit facts, not a confidence score."""

    insertions: int
    deletions: int
    substitutions: int


@dataclass(frozen=True, slots=True)
class TokenEvidence:
    """Multiset and ordered token facts for one source/candidate pair."""

    source_token_count: int
    candidate_token_count: int
    multiset_overlap_count: int
    ordered_match_count: int
    edits: TokenEditCounts

    @property
    def source_recall(self) -> float:
        return (
            self.multiset_overlap_count / self.source_token_count
            if self.source_token_count
            else 1.0
        )

    @property
    def candidate_precision(self) -> float:
        return (
            self.multiset_overlap_count / self.candidate_token_count
            if self.candidate_token_count
            else 1.0
        )


def _lcs_length(source: Sequence[str], candidate: Sequence[str]) -> int:
    previous = [0] * (len(candidate) + 1)
    for source_value in source:
        current = [0]
        for candidate_index, candidate_value in enumerate(candidate, start=1):
            if source_value == candidate_value:
                current.append(previous[candidate_index - 1] + 1)
            else:
                current.append(max(previous[candidate_index], current[-1]))
        previous = current
    return previous[-1]


def _edit_counts(source: Sequence[str], candidate: Sequence[str]) -> TokenEditCounts:
    """Return one stable minimum-edit decomposition.

    Ties prefer a diagonal substitution, then deletion, then insertion.  The
    total edit distance is invariant; the documented tie order keeps the
    component serialization deterministic.
    """

    rows = len(source) + 1
    columns = len(candidate) + 1
    distance = [[0] * columns for _ in range(rows)]
    for source_index in range(rows):
        distance[source_index][0] = source_index
    for candidate_index in range(columns):
        distance[0][candidate_index] = candidate_index

    for source_index in range(1, rows):
        for candidate_index in range(1, columns):
            cost = int(source[source_index - 1] != candidate[candidate_index - 1])
            distance[source_index][candidate_index] = min(
                distance[source_index - 1][candidate_index] + 1,
                distance[source_index][candidate_index - 1] + 1,
                distance[source_index - 1][candidate_index - 1] + cost,
            )

    insertions = deletions = substitutions = 0
    source_index = len(source)
    candidate_index = len(candidate)
    while source_index or candidate_index:
        if source_index and candidate_index:
            cost = int(source[source_index - 1] != candidate[candidate_index - 1])
            if (
                distance[source_index][candidate_index]
                == distance[source_index - 1][candidate_index - 1] + cost
            ):
                substitutions += cost
                source_index -= 1
                candidate_index -= 1
                continue
        if source_index and (
            distance[source_index][candidate_index]
            == distance[source_index - 1][candidate_index] + 1
        ):
            deletions += 1
            source_index -= 1
            continue
        insertions += 1
        candidate_index -= 1
    return TokenEditCounts(insertions, deletions, substitutions)


def collect_token_evidence(
    source: Sequence[str],
    candidate: Sequence[str],
) -> TokenEvidence:
    """Calculate repetition-preserving and ordered pair evidence."""
    source_values = tuple(source)
    candidate_values = tuple(candidate)
    overlap = sum((Counter(source_values) & Counter(candidate_values)).values())
    return TokenEvidence(
        source_token_count=len(source_values),
        candidate_token_count=len(candidate_values),
        multiset_overlap_count=overlap,
        ordered_match_count=_lcs_length(source_values, candidate_values),
        edits=_edit_counts(source_values, candidate_values),
    )


__all__ = [
    "TokenEditCounts",
    "TokenEvidence",
    "collect_token_evidence",
]
