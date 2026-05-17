from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

from rapidfuzz import fuzz

from .types import Candidate, GoldStatement, MatchScores, ThresholdConfig


@dataclass(frozen=True, slots=True)
class CompositeWeights:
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


@lru_cache(maxsize=500_000)
def _similarity_scores(
    gold_norm: str, pred_norm: str, include_partial: bool
) -> tuple[float, float, float]:
    token_set_ratio = float(fuzz.token_set_ratio(gold_norm, pred_norm))
    token_ratio = float(fuzz.token_ratio(gold_norm, pred_norm))
    partial_ratio = (
        float(fuzz.partial_ratio(gold_norm, pred_norm)) if include_partial else 0.0
    )
    return token_set_ratio, token_ratio, partial_ratio


def score_statements(
    gold_norm: str,
    pred_norm: str,
    gold_tokens: frozenset[str] | None = None,
    pred_tokens: frozenset[str] | None = None,
    gold_len: int | None = None,
    pred_len: int | None = None,
    *,
    include_partial: bool = True,
    composite_weights: CompositeWeights | None = None,
) -> MatchScores:
    weights = composite_weights or DEFAULT_COMPOSITE_WEIGHTS
    if not gold_norm and not pred_norm:
        return MatchScores.perfect()

    token_set_ratio, token_ratio, partial_ratio = _similarity_scores(
        gold_norm, pred_norm, include_partial
    )

    if gold_len is None:
        gold_len = len(gold_norm)
    if pred_len is None:
        pred_len = len(pred_norm)
    len_ratio = (pred_len / gold_len) if gold_len else 0.0

    if gold_tokens is None:
        gold_tokens = frozenset(gold_norm.split()) if gold_norm else frozenset()
    if pred_tokens is None:
        pred_tokens = frozenset(pred_norm.split()) if pred_norm else frozenset()

    overlap = len(gold_tokens & pred_tokens)

    return MatchScores(
        token_set_ratio=token_set_ratio,
        token_ratio=token_ratio,
        partial_ratio=partial_ratio,
        composite=weights.composite(token_set_ratio, token_ratio, partial_ratio),
        len_ratio=len_ratio,
        token_recall=(overlap / len(gold_tokens)) if gold_tokens else 1.0,
        token_precision=(overlap / len(pred_tokens)) if pred_tokens else 1.0,
    )


def score_candidate(
    gold: GoldStatement,
    candidate: Candidate,
    *,
    composite_weights: CompositeWeights | None = None,
) -> MatchScores:
    return score_statements(
        gold.content_norm,
        candidate.statement_norm,
        gold_tokens=gold.tokens,
        pred_tokens=candidate.tokens,
        gold_len=gold.norm_len,
        pred_len=candidate.norm_len,
        composite_weights=composite_weights,
    )


def score_candidate_quick(
    gold: GoldStatement,
    candidate: Candidate,
    *,
    composite_weights: CompositeWeights | None = None,
) -> MatchScores:
    return score_statements(
        gold.content_norm,
        candidate.statement_norm,
        gold_tokens=gold.tokens,
        pred_tokens=candidate.tokens,
        gold_len=gold.norm_len,
        pred_len=candidate.norm_len,
        include_partial=False,
        composite_weights=composite_weights,
    )


def composite_upper_bound(
    scores: MatchScores,
    *,
    composite_weights: CompositeWeights | None = None,
) -> float:
    weights = composite_weights or DEFAULT_COMPOSITE_WEIGHTS
    return weights.upper_bound(scores.token_set_ratio, scores.token_ratio)


def is_full_match(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    return (
        scores.composite >= cfg.min_composite
        and scores.token_set_ratio >= cfg.min_token_set
        and scores.partial_ratio >= cfg.min_partial
        and scores.len_ratio >= cfg.min_len_ratio
    )


def is_covered_match(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    return (
        scores.composite >= cfg.cov_min_composite
        and scores.token_set_ratio >= cfg.cov_min_token_set
        and scores.token_recall >= cfg.cov_min_recall
        and scores.len_ratio >= cfg.min_len_ratio
    )


def is_truncated_like(scores: MatchScores, cfg: ThresholdConfig) -> bool:
    return (
        scores.partial_ratio >= max(88.0, cfg.min_partial)
        and scores.len_ratio < cfg.min_len_ratio
    )
