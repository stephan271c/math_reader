"""Score normalized gold/candidate statement pairs for verifier policy."""

from __future__ import annotations

from doc_processing.matching.scoring import (
    CompositeWeights,
    score_statements,
)
from doc_processing.matching.types import MatchScores

from .types import Candidate, GoldStatement


def score_candidate(
    gold: GoldStatement,
    candidate: Candidate,
    *,
    composite_weights: CompositeWeights | None = None,
) -> MatchScores:
    return score_statements(
        gold.content_norm,
        candidate.statement_norm,
        source_tokens=gold.tokens,
        candidate_tokens=candidate.tokens,
        source_chars=gold.normalized_char_count,
        candidate_chars=candidate.normalized_char_count,
        composite_weights=composite_weights,
    )


def score_candidate_quick(
    gold: GoldStatement,
    candidate: Candidate,
    *,
    composite_weights: CompositeWeights | None = None,
) -> MatchScores:
    """Score without partial-ratio work for pruning scans before full scoring."""
    return score_statements(
        gold.content_norm,
        candidate.statement_norm,
        source_tokens=gold.tokens,
        candidate_tokens=candidate.tokens,
        source_chars=gold.normalized_char_count,
        candidate_chars=candidate.normalized_char_count,
        include_partial=False,
        composite_weights=composite_weights,
    )
