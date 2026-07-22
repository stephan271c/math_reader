"""Conservative statement scoring with multiset completeness gates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from rapidfuzz import fuzz

from doc_processing.latex_utils.statements.normalization import normalize_statement_text

from .contracts import ReconciliationScores


_MAX_WEIGHTED_RATIO_CHARS = 20_000


@dataclass(frozen=True, slots=True)
class NormalizedContent:
    text: str
    tokens: tuple[str, ...]

    @classmethod
    def from_text(cls, text: str) -> NormalizedContent:
        normalized = normalize_statement_text(text)
        return cls(normalized, tuple(normalized.split()))


def _multiset_overlap(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    return sum((Counter(left) & Counter(right)).values())


def score_content(
    source: NormalizedContent,
    candidate: NormalizedContent,
    *,
    order_proximity: float = 1.0,
) -> ReconciliationScores:
    """Score full content; repeated tokens contribute only up to their counts."""

    if not source.tokens or not candidate.tokens:
        return ReconciliationScores(0, 0, 0, 0, 0, 0, 0, 0, order_proximity)
    overlap = _multiset_overlap(source.tokens, candidate.tokens)
    recall = overlap / len(source.tokens)
    precision = overlap / len(candidate.tokens)
    ordered = float(fuzz.ratio(source.text, candidate.text)) / 100.0
    # WRatio's partial-alignment strategies become disproportionately expensive
    # on malformed corpus proofs with enormous bodies. For long pairs the full
    # ordered ratio is the more conservative character score and keeps this
    # untrusted-input boundary bounded without admitting a partial match.
    character = (
        ordered
        if len(source.text) + len(candidate.text) > _MAX_WEIGHTED_RATIO_CHARS
        else float(fuzz.WRatio(source.text, candidate.text)) / 100.0
    )
    edge_count = min(8, len(source.tokens), len(candidate.tokens))
    prefix = (
        float(fuzz.ratio(source.tokens[:edge_count], candidate.tokens[:edge_count]))
        / 100.0
    )
    suffix = (
        float(fuzz.ratio(source.tokens[-edge_count:], candidate.tokens[-edge_count:]))
        / 100.0
    )
    length_ratio = len(candidate.tokens) / len(source.tokens)
    # Recall and ordered similarity dominate. Precision and both edges ensure a
    # prefix/list-fragment cannot inherit an excellent partial score.
    composite = (
        0.28 * recall
        + 0.18 * precision
        + 0.22 * ordered
        + 0.12 * character
        + 0.08 * prefix
        + 0.08 * suffix
        + 0.04 * order_proximity
    )
    return ReconciliationScores(
        multiset_recall=recall,
        multiset_precision=precision,
        ordered_similarity=ordered,
        character_similarity=character,
        prefix_similarity=prefix,
        suffix_similarity=suffix,
        length_ratio=length_ratio,
        composite=composite,
        order_proximity=order_proximity,
    )


def passes_completeness_gate(
    scores: ReconciliationScores,
    *,
    min_composite: float,
    min_recall: float,
    min_precision: float,
    min_order: float,
    min_char: float,
    min_length_ratio: float,
    max_length_ratio: float,
) -> bool:
    return (
        scores.composite >= min_composite
        and scores.multiset_recall >= min_recall
        and scores.multiset_precision >= min_precision
        and scores.ordered_similarity >= min_order
        and scores.character_similarity >= min_char
        and min_length_ratio <= scores.length_ratio <= max_length_ratio
    )


__all__ = [
    "NormalizedContent",
    "passes_completeness_gate",
    "score_content",
]
