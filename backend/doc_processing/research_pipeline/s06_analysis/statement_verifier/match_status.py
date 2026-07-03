"""Threshold policy for statement match result buckets."""

from __future__ import annotations

from doc_processing.matching.types import MatchScores
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    ThresholdConfig,
)


def is_full_match(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    """Return whether a candidate satisfies the strict statement match contract."""
    return (
        scores.composite >= cfg.min_composite
        and scores.token_set_ratio >= cfg.min_token_set
        and scores.partial_ratio >= cfg.min_partial
        and scores.len_ratio >= cfg.min_len_ratio
    )


def is_covered_match(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    """Return whether the candidate covers the gold text without strict precision."""
    return (
        scores.composite >= cfg.cov_min_composite
        and scores.token_set_ratio >= cfg.cov_min_token_set
        and scores.token_recall >= cfg.cov_min_recall
        and scores.len_ratio >= cfg.min_len_ratio
    )


def is_truncated_like(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    """Identify high-overlap candidates that are too short to count as matches."""
    return (
        scores.partial_ratio >= max(88.0, cfg.min_partial)
        and scores.len_ratio < cfg.min_len_ratio
    )


__all__ = [
    "is_covered_match",
    "is_full_match",
    "is_truncated_like",
]
