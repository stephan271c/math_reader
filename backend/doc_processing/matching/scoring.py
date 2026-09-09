"""Fuzzy statement scoring policy shared by extraction and verification."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

from rapidfuzz import fuzz

from doc_processing.matching.types import MatchScores


@dataclass(frozen=True, slots=True)
class CompositeWeights:
    """Normalized weights for combining RapidFuzz token and partial scores."""

    token_set: float = 0.50
    token_ratio: float = 0.25
    partial: float = 0.25

    def __post_init__(self) -> None:
        values = (self.token_set, self.token_ratio, self.partial)
        if any(not isfinite(value) for value in values):
            raise ValueError("Composite weights must be finite.")
        if any(value < 0 for value in values):
            raise ValueError("Composite weights must be non-negative.")
        if abs(sum(values) - 1.0) > 1e-9:
            raise ValueError("Composite weights must sum to 1.0.")

    @property
    def id(self) -> str:
        return (
            f"wts{_format_weight(self.token_set)}"
            f"_wtr{_format_weight(self.token_ratio)}"
            f"_wp{_format_weight(self.partial)}"
        )

    def composite(
        self, token_set_ratio: float, token_ratio: float, partial_ratio: float
    ) -> float:
        return (
            self.token_set * token_set_ratio
            + self.token_ratio * token_ratio
            + self.partial * partial_ratio
        )

    def upper_bound(self, token_set_ratio: float, token_ratio: float) -> float:
        return self.composite(token_set_ratio, token_ratio, 100.0)


DEFAULT_COMPOSITE_WEIGHTS = CompositeWeights()


def _format_weight(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def similarity_ratios(
    normalized_source: str, normalized_candidate: str, include_partial: bool
) -> tuple[float, float, float]:
    """Compute the three similarity ratios without retaining input strings."""
    token_set_ratio = float(
        fuzz.token_set_ratio(normalized_source, normalized_candidate)
    )
    token_ratio = float(fuzz.token_ratio(normalized_source, normalized_candidate))
    partial_ratio = (
        float(fuzz.partial_ratio(normalized_source, normalized_candidate))
        if include_partial
        else 0.0
    )
    return token_set_ratio, token_ratio, partial_ratio


@lru_cache(maxsize=500_000)
def _similarity_scores(
    normalized_source: str, normalized_candidate: str, include_partial: bool
) -> tuple[float, float, float]:
    return similarity_ratios(normalized_source, normalized_candidate, include_partial)


def score_statements(
    normalized_source: str,
    normalized_candidate: str,
    source_tokens: frozenset[str] | None = None,
    candidate_tokens: frozenset[str] | None = None,
    source_chars: int | None = None,
    candidate_chars: int | None = None,
    *,
    include_partial: bool = True,
    composite_weights: CompositeWeights | None = None,
) -> MatchScores:
    """Score normalized statements with recall/precision diagnostics."""

    weights = composite_weights or DEFAULT_COMPOSITE_WEIGHTS
    if not normalized_source and not normalized_candidate:
        return MatchScores.perfect()

    token_set_ratio, token_ratio, partial_ratio = _similarity_scores(
        normalized_source, normalized_candidate, include_partial
    )

    if source_chars is None:
        source_chars = len(normalized_source)
    if candidate_chars is None:
        candidate_chars = len(normalized_candidate)
    len_ratio = (candidate_chars / source_chars) if source_chars else 0.0

    if source_tokens is None:
        source_tokens = (
            frozenset(normalized_source.split()) if normalized_source else frozenset()
        )
    if candidate_tokens is None:
        candidate_tokens = (
            frozenset(normalized_candidate.split())
            if normalized_candidate
            else frozenset()
        )

    overlap = len(source_tokens & candidate_tokens)

    return MatchScores(
        token_set_ratio=token_set_ratio,
        token_ratio=token_ratio,
        partial_ratio=partial_ratio,
        composite=weights.composite(token_set_ratio, token_ratio, partial_ratio),
        len_ratio=len_ratio,
        token_recall=(overlap / len(source_tokens)) if source_tokens else 1.0,
        token_precision=(overlap / len(candidate_tokens)) if candidate_tokens else 1.0,
    )


def composite_upper_bound(
    scores: MatchScores,
    *,
    composite_weights: CompositeWeights | None = None,
) -> float:
    weights = composite_weights or DEFAULT_COMPOSITE_WEIGHTS
    return weights.upper_bound(scores.token_set_ratio, scores.token_ratio)
