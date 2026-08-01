from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from doc_processing.matching.scoring import score_statements

from .layout_region_types import LineSpanCandidate


@dataclass(frozen=True, slots=True)
class ScoreThresholds:
    token_set_ratio: float
    partial_ratio: float
    composite: float


def accepted_score_match(
    query_norm: str,
    candidate_norm: str,
    *,
    thresholds: ScoreThresholds,
) -> tuple[dict[str, float], float] | None:
    scores = score_statements(query_norm, candidate_norm).as_dict(precision=4)
    if not (
        scores["token_set_ratio"] >= thresholds.token_set_ratio
        or scores["partial_ratio"] >= thresholds.partial_ratio
        or scores["composite"] >= thresholds.composite
    ):
        return None
    return scores, scores["composite"]


def upsert_best_line_span_candidate(
    by_span: dict[tuple[int, int], LineSpanCandidate],
    candidate: LineSpanCandidate,
) -> None:
    key = (candidate.token_start, candidate.token_end)
    previous = by_span.get(key)
    if previous is None or candidate.score > previous.score:
        by_span[key] = candidate


def line_span_candidate_sort_key(
    candidate: LineSpanCandidate,
) -> tuple[float, int, int]:
    return (
        -candidate.score,
        candidate.token_end - candidate.token_start,
        candidate.token_start,
    )


def sorted_top_line_span_candidates(
    candidates: Iterable[LineSpanCandidate],
    *,
    limit: int = 8,
) -> list[LineSpanCandidate]:
    return sorted(
        candidates,
        key=line_span_candidate_sort_key,
    )[:limit]
