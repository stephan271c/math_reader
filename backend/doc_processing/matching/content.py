"""Shared whole-statement content preparation and scoring contracts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import ClassVar

from rapidfuzz import fuzz

from doc_processing.latex_utils.statements.normalization import analyze_statement_text


STATEMENT_PREPARATION_VERSION = "statement-identity-preparation-v1"


@dataclass(frozen=True, slots=True)
class PreparedStatementContent:
    """One analyzed statement body with cached exact and token keys."""

    text: str
    lossy_commands: tuple[str, ...]
    unknown_commands: tuple[str, ...]
    exact_key: tuple[str, tuple[str, ...]] | None = field(init=False)
    tokens: tuple[str, ...] = field(init=False)
    token_counts: Mapping[str, int] = field(
        init=False,
        repr=False,
        compare=False,
        hash=False,
    )
    preparation_version: ClassVar[str] = STATEMENT_PREPARATION_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "exact_key",
            (
                (self.text, self.lossy_commands)
                if self.text and not self.unknown_commands
                else None
            ),
        )
        tokens = tuple(self.text.split())
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(
            self,
            "token_counts",
            MappingProxyType(dict(Counter(tokens))),
        )

    @classmethod
    def from_text(cls, text: str) -> PreparedStatementContent:
        body = analyze_statement_text(text)
        return cls(
            text=body.text,
            lossy_commands=body.lossy_commands,
            unknown_commands=body.unknown_commands,
        )


@dataclass(frozen=True, slots=True)
class ContentMatchScores:
    overlap_count: int
    multiset_recall: float
    multiset_precision: float
    ordered_similarity: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.overlap_count, bool)
            or not isinstance(self.overlap_count, int)
            or self.overlap_count < 0
        ):
            raise ValueError("token overlap count must be a non-negative integer")
        similarities = (
            self.multiset_recall,
            self.multiset_precision,
            self.ordered_similarity,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in similarities
        ):
            raise ValueError("content similarities must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class ContentGateThresholds:
    """The four content requirements that admit one content match."""

    min_overlap: int
    min_recall: float
    min_precision: float
    min_order: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_overlap, bool)
            or not isinstance(self.min_overlap, int)
            or self.min_overlap < 1
        ):
            raise ValueError("content gate overlap must be a positive integer")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in (self.min_recall, self.min_precision, self.min_order)
        ):
            raise ValueError("content gate similarities must be within [0, 1]")

    def accepts(self, scores: ContentMatchScores) -> bool:
        return (
            scores.overlap_count >= self.min_overlap
            and scores.multiset_recall >= self.min_recall
            and scores.multiset_precision >= self.min_precision
            and scores.ordered_similarity >= self.min_order
        )


def multiset_overlap_count(
    source: PreparedStatementContent,
    candidate: PreparedStatementContent,
) -> int:
    """Count shared tokens, retaining each token only up to its smaller count."""

    if not source.tokens or not candidate.tokens:
        return 0
    return sum(
        min(count, candidate.token_counts.get(token, 0))
        for token, count in source.token_counts.items()
    )


def score_content(
    source: PreparedStatementContent,
    candidate: PreparedStatementContent,
    *,
    overlap_count: int | None = None,
) -> ContentMatchScores:
    """Score complete bodies, optionally reusing an accumulated overlap count."""

    if overlap_count is None:
        overlap_count = multiset_overlap_count(source, candidate)
    if not source.tokens or not candidate.tokens:
        if overlap_count != 0:
            raise ValueError("empty statement content cannot have token overlap")
        return ContentMatchScores(0, 0, 0, 0)
    return ContentMatchScores(
        overlap_count=overlap_count,
        multiset_recall=overlap_count / len(source.tokens),
        multiset_precision=overlap_count / len(candidate.tokens),
        ordered_similarity=float(fuzz.ratio(source.text, candidate.text)) / 100.0,
    )


__all__ = [
    "ContentGateThresholds",
    "ContentMatchScores",
    "PreparedStatementContent",
    "STATEMENT_PREPARATION_VERSION",
    "multiset_overlap_count",
    "score_content",
]
