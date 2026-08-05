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
    if source_values == candidate_values:
        token_count = len(source_values)
        return TokenEvidence(
            source_token_count=token_count,
            candidate_token_count=token_count,
            multiset_overlap_count=token_count,
            ordered_match_count=token_count,
            edits=TokenEditCounts(0, 0, 0),
        )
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
