from __future__ import annotations

from rapidfuzz import fuzz

from .types import Candidate, GoldStatement, MatchScores, ThresholdConfig


def score_statements(
    gold_norm: str,
    pred_norm: str,
    gold_tokens: frozenset[str] | None = None,
    pred_tokens: frozenset[str] | None = None,
    gold_len: int | None = None,
    pred_len: int | None = None,
    *,
    include_partial: bool = True,
) -> MatchScores:
    if not gold_norm and not pred_norm:
        return MatchScores.perfect()

    token_set_ratio = float(fuzz.token_set_ratio(gold_norm, pred_norm))
    token_ratio = float(fuzz.token_ratio(gold_norm, pred_norm))
    partial_ratio = (
        float(fuzz.partial_ratio(gold_norm, pred_norm)) if include_partial else 0.0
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
        composite=0.50 * token_set_ratio + 0.25 * token_ratio + 0.25 * partial_ratio,
        len_ratio=len_ratio,
        token_recall=(overlap / len(gold_tokens)) if gold_tokens else 1.0,
        token_precision=(overlap / len(pred_tokens)) if pred_tokens else 1.0,
    )


def score_candidate(gold: GoldStatement, candidate: Candidate) -> MatchScores:
    return score_statements(
        gold.content_norm,
        candidate.statement_norm,
        gold_tokens=gold.tokens,
        pred_tokens=candidate.tokens,
        gold_len=gold.norm_len,
        pred_len=candidate.norm_len,
    )


def score_candidate_quick(gold: GoldStatement, candidate: Candidate) -> MatchScores:
    return score_statements(
        gold.content_norm,
        candidate.statement_norm,
        gold_tokens=gold.tokens,
        pred_tokens=candidate.tokens,
        gold_len=gold.norm_len,
        pred_len=candidate.norm_len,
        include_partial=False,
    )


def composite_upper_bound(scores: MatchScores) -> float:
    return 0.50 * scores.token_set_ratio + 0.25 * scores.token_ratio + 25.0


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
