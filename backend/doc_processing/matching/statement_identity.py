"""Versioned, policy-free facts for comparing complete statement bodies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

from .command_evidence import CommandEvidence, classify_command_evidence
from .content import ContentMatchScores, PreparedStatementContent, score_content


STATEMENT_PAIR_EVIDENCE_VERSION = "statement-pair-evidence-v1"

ContainmentDirection = Literal[
    "equal",
    "candidate_contains_source",
    "source_contains_candidate",
    "neither",
]


def _common_prefix(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    count = 0
    for source, candidate in zip(left, right, strict=False):
        if source != candidate:
            break
        count += 1
    return count


def _common_suffix(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    return _common_prefix(tuple(reversed(left)), tuple(reversed(right)))


def _containment_direction(
    source: PreparedStatementContent,
    candidate: PreparedStatementContent,
) -> ContainmentDirection:
    if source.text == candidate.text:
        return "equal"
    if source.text and source.text in candidate.text:
        return "candidate_contains_source"
    if candidate.text and candidate.text in source.text:
        return "source_contains_candidate"
    return "neither"


@dataclass(frozen=True, slots=True)
class StatementPairEvidence:
    """Policy-free identity facts for one prepared source/candidate pair."""

    exact_safe_equal: bool
    scores: ContentMatchScores
    containment_direction: ContainmentDirection
    shared_prefix_token_count: int
    shared_suffix_token_count: int
    command_evidence: CommandEvidence
    evidence_version: ClassVar[str] = STATEMENT_PAIR_EVIDENCE_VERSION

    @property
    def multiset_overlap_count(self) -> int:
        return self.scores.overlap_count

    @property
    def source_recall(self) -> float:
        return self.scores.multiset_recall

    @property
    def candidate_precision(self) -> float:
        return self.scores.multiset_precision

    @property
    def ordered_similarity(self) -> float:
        return self.scores.ordered_similarity

    def to_payload(self) -> dict[str, object]:
        """Return the stable policy-free semantic representation."""

        return {
            "evidence_version": self.evidence_version,
            "exact_safe_equal": self.exact_safe_equal,
            "multiset_overlap_count": self.multiset_overlap_count,
            "source_recall": self.source_recall,
            "candidate_precision": self.candidate_precision,
            "ordered_similarity": self.ordered_similarity,
            "containment_direction": self.containment_direction,
            "shared_prefix_token_count": self.shared_prefix_token_count,
            "shared_suffix_token_count": self.shared_suffix_token_count,
            "command_evidence": self.command_evidence.to_payload(),
        }


def collect_statement_pair_evidence(
    source: PreparedStatementContent,
    candidate: PreparedStatementContent,
    *,
    command_source: PreparedStatementContent | None = None,
    raw_command_source: PreparedStatementContent | None = None,
    overlap_count: int | None = None,
) -> StatementPairEvidence:
    """Collect shared facts without applying an admission or assignment policy."""

    return StatementPairEvidence(
        exact_safe_equal=(
            source.exact_key is not None and source.exact_key == candidate.exact_key
        ),
        scores=score_content(source, candidate, overlap_count=overlap_count),
        containment_direction=_containment_direction(source, candidate),
        shared_prefix_token_count=_common_prefix(source.tokens, candidate.tokens),
        shared_suffix_token_count=_common_suffix(source.tokens, candidate.tokens),
        command_evidence=classify_command_evidence(
            command_source if command_source is not None else source,
            candidate,
            raw_source=raw_command_source,
        ),
    )


__all__ = [
    "ContainmentDirection",
    "STATEMENT_PAIR_EVIDENCE_VERSION",
    "StatementPairEvidence",
    "collect_statement_pair_evidence",
]
