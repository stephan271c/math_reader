"""Small, score-free evidence primitives shared by matching domains."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from doc_processing.matching.numba_dp import ordered_match_and_edit_counts_numba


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


_EDIT_DIAGONAL = 0
_EDIT_DELETION = 1
_EDIT_INSERTION = 2


def _ordered_match_and_edit_counts_python(
    source: Sequence[str],
    candidate: Sequence[str],
) -> tuple[int, TokenEditCounts]:
    """Return LCS length and one stable minimum-edit decomposition in one pass.

    Ties prefer a diagonal substitution, then deletion, then insertion.  The
    total edit distance is invariant; the documented tie order keeps the
    component serialization deterministic.
    """

    rows = len(source) + 1
    columns = len(candidate) + 1
    previous_distance = list(range(columns))
    previous_lcs = [0] * columns
    operations = [bytearray(columns) for _ in range(rows)]

    for source_index in range(1, rows):
        current_distance = [source_index] + [0] * (columns - 1)
        current_lcs = [0] * columns
        operations[source_index][0] = _EDIT_DELETION
        source_value = source[source_index - 1]
        for candidate_index in range(1, columns):
            candidate_value = candidate[candidate_index - 1]
            equal = source_value == candidate_value
            if equal:
                current_lcs[candidate_index] = previous_lcs[candidate_index - 1] + 1
            else:
                current_lcs[candidate_index] = max(
                    previous_lcs[candidate_index],
                    current_lcs[candidate_index - 1],
                )

            substitution_cost = int(not equal)
            diagonal = previous_distance[candidate_index - 1] + substitution_cost
            deletion = previous_distance[candidate_index] + 1
            insertion = current_distance[candidate_index - 1] + 1
            if diagonal <= deletion and diagonal <= insertion:
                current_distance[candidate_index] = diagonal
                operations[source_index][candidate_index] = _EDIT_DIAGONAL
            elif deletion <= insertion:
                current_distance[candidate_index] = deletion
                operations[source_index][candidate_index] = _EDIT_DELETION
            else:
                current_distance[candidate_index] = insertion
                operations[source_index][candidate_index] = _EDIT_INSERTION
        previous_distance = current_distance
        previous_lcs = current_lcs

    insertions = deletions = substitutions = 0
    source_index = len(source)
    candidate_index = len(candidate)
    while source_index or candidate_index:
        operation = (
            operations[source_index][candidate_index]
            if source_index and candidate_index
            else _EDIT_DELETION
            if source_index
            else _EDIT_INSERTION
        )
        if operation == _EDIT_DIAGONAL:
            substitutions += int(
                source[source_index - 1] != candidate[candidate_index - 1]
            )
            source_index -= 1
            candidate_index -= 1
        elif operation == _EDIT_DELETION:
            deletions += 1
            source_index -= 1
        else:
            insertions += 1
            candidate_index -= 1
    return previous_lcs[-1], TokenEditCounts(insertions, deletions, substitutions)


def _ordered_match_and_edit_counts(
    source: Sequence[str],
    candidate: Sequence[str],
) -> tuple[int, TokenEditCounts]:
    """Return exact evidence from the compiled production recurrence."""

    ordered, insertions, deletions, substitutions = ordered_match_and_edit_counts_numba(
        source, candidate
    )
    return ordered, TokenEditCounts(insertions, deletions, substitutions)


def collect_token_evidence(
    source: Sequence[str],
    candidate: Sequence[str],
) -> TokenEvidence:
    """Calculate repetition-preserving and ordered pair evidence."""
    source_values = tuple(source)
    candidate_values = tuple(candidate)
    overlap = sum((Counter(source_values) & Counter(candidate_values)).values())
    ordered_match_count, edits = _ordered_match_and_edit_counts(
        source_values,
        candidate_values,
    )
    return TokenEvidence(
        source_token_count=len(source_values),
        candidate_token_count=len(candidate_values),
        multiset_overlap_count=overlap,
        ordered_match_count=ordered_match_count,
        edits=edits,
    )


@dataclass(slots=True)
class TokenEvidenceMemo:
    """Request-local reuse for immutable token-pair evidence."""

    computations: int = 0
    cache_hits: int = 0
    _cache: dict[tuple[tuple[str, ...], tuple[str, ...]], TokenEvidence] = field(
        default_factory=dict,
        repr=False,
    )

    def collect(
        self,
        source: Sequence[str],
        candidate: Sequence[str],
    ) -> TokenEvidence:
        source_values = tuple(source)
        candidate_values = tuple(candidate)
        key = (source_values, candidate_values)
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        evidence = collect_token_evidence(source_values, candidate_values)
        self._cache[key] = evidence
        self.computations += 1
        return evidence


__all__ = [
    "TokenEditCounts",
    "TokenEvidence",
    "TokenEvidenceMemo",
    "collect_token_evidence",
]
