"""Include-expanded TeX order bounds for high-precision OCR searches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from doc_processing.tex_source.contracts import TexDocumentPosition


SearchSubjectKind = Literal["statement", "proof"]
PairedLlmHintRelationship = Literal[
    "tex_contains_llm",
    "llm_contains_tex",
    "partial_overlap",
    "content_aligned",
]
SearchBoundKind = Literal[
    "two_sided",
    "preceding_only",
    "following_only",
    "global",
]
SearchBoundReason = Literal[
    "bounded",
    "no_anchors",
    "ambiguous_anchor",
    "order_conflict",
]


@dataclass(frozen=True, slots=True)
class SourceOrderAnchor:
    """One admitted TeX occurrence with an accepted canonical OCR span."""

    occurrence_id: str
    document_position: TexDocumentPosition
    markdown_start: int
    markdown_end: int

    def __post_init__(self) -> None:
        if not self.occurrence_id:
            raise ValueError("source-order anchor requires an occurrence identity")
        if self.markdown_start < 0 or self.markdown_end <= self.markdown_start:
            raise ValueError("source-order anchor requires a nonempty Markdown span")


@dataclass(frozen=True, slots=True)
class PairedLlmLocationHint:
    """Paired LLM geometry that may guide, but never anchor, strict TeX search."""

    subject_id: str
    markdown_start: int
    markdown_end: int
    relationship: PairedLlmHintRelationship

    def __post_init__(self) -> None:
        if not self.subject_id:
            raise ValueError("paired LLM hint requires a TeX subject identity")
        if self.markdown_start < 0 or self.markdown_end <= self.markdown_start:
            raise ValueError("paired LLM hint requires a nonempty Markdown span")


@dataclass(frozen=True, slots=True)
class SourceOrderSearchBound:
    """One bounded OCR interval and the anchors that justify it."""

    subject_kind: SearchSubjectKind
    subject_id: str
    lower_markdown_bound: int
    upper_markdown_bound: int
    kind: SearchBoundKind
    reason: SearchBoundReason
    preceding_anchor_id: str | None = None
    following_anchor_id: str | None = None
    global_candidate_lower_bound: int | None = None
    global_candidate_upper_bound: int | None = None

    def __post_init__(self) -> None:
        if self.subject_kind not in {"statement", "proof"} or not self.subject_id:
            raise ValueError("search bound requires a typed subject identity")
        if self.kind not in {
            "two_sided",
            "preceding_only",
            "following_only",
            "global",
        }:
            raise ValueError("unknown source-order search-bound kind")
        if self.reason not in {
            "bounded",
            "no_anchors",
            "ambiguous_anchor",
            "order_conflict",
        }:
            raise ValueError("unknown source-order search-bound reason")
        if (
            self.lower_markdown_bound < 0
            or self.upper_markdown_bound < self.lower_markdown_bound
        ):
            raise ValueError("search bounds must be ordered Markdown offsets")
        expected_anchors = {
            "two_sided": (True, True),
            "preceding_only": (True, False),
            "following_only": (False, True),
        }.get(self.kind)
        actual_anchors = (
            self.preceding_anchor_id is not None,
            self.following_anchor_id is not None,
        )
        if expected_anchors is not None and actual_anchors != expected_anchors:
            raise ValueError("search-bound kind disagrees with anchor provenance")
        if (self.kind == "global") != (self.reason != "bounded"):
            raise ValueError("global search and bounded-search reasons disagree")
        global_constraints = (
            self.global_candidate_lower_bound is not None,
            self.global_candidate_upper_bound is not None,
        )
        if self.kind != "global" and global_constraints != (False, False):
            raise ValueError("bounded searches cannot carry global constraints")
        if self.kind == "global" and actual_anchors != global_constraints:
            raise ValueError("global anchor provenance and constraints disagree")
        if self.global_candidate_lower_bound is not None and not (
            self.lower_markdown_bound
            <= self.global_candidate_lower_bound
            <= self.upper_markdown_bound
        ):
            raise ValueError("global lower constraint lies outside the document")
        if self.global_candidate_upper_bound is not None and not (
            self.lower_markdown_bound
            <= self.global_candidate_upper_bound
            <= self.upper_markdown_bound
        ):
            raise ValueError("global upper constraint lies outside the document")

    @property
    def hard_bounded(self) -> bool:
        return self.kind != "global"

    def preserves_trustworthy_order(self, start: int, end: int) -> bool:
        """Whether a global candidate respects every surviving one-sided fact."""

        return not (
            (
                self.global_candidate_lower_bound is not None
                and start < self.global_candidate_lower_bound
            )
            or (
                self.global_candidate_upper_bound is not None
                and end > self.global_candidate_upper_bound
            )
        )


@dataclass(frozen=True, slots=True)
class SourceOrderSearchDecision:
    """The bound used for one search and whether content admission succeeded."""

    bound: SourceOrderSearchBound
    accepted: bool
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.accepted == (self.failure_reason is not None):
            raise ValueError("search outcome and bounded failure reason disagree")


def plan_source_order_search_bound(
    *,
    subject_kind: SearchSubjectKind,
    subject_id: str,
    document_position: TexDocumentPosition,
    anchors: tuple[SourceOrderAnchor, ...],
    markdown_length: int,
) -> SourceOrderSearchBound:
    """Plan the smallest trustworthy bracket around one TeX occurrence."""

    if markdown_length < 0:
        raise ValueError("Markdown length must be non-negative")
    relevant = tuple(anchor for anchor in anchors if anchor.occurrence_id != subject_id)
    if not relevant:
        return SourceOrderSearchBound(
            subject_kind,
            subject_id,
            0,
            markdown_length,
            "global",
            "no_anchors",
        )

    identities = [anchor.occurrence_id for anchor in relevant]
    positions = [anchor.document_position for anchor in relevant]
    if len(set(identities)) != len(identities) or len(set(positions)) != len(positions):
        return SourceOrderSearchBound(
            subject_kind,
            subject_id,
            0,
            markdown_length,
            "global",
            "ambiguous_anchor",
        )

    ordered = tuple(sorted(relevant, key=lambda anchor: anchor.document_position))
    preceding = [
        anchor for anchor in ordered if anchor.document_position < document_position
    ]
    following = [
        anchor for anchor in ordered if anchor.document_position > document_position
    ]
    previous = preceding[-1] if preceding else None
    next_anchor = following[0] if following else None
    if previous is not None and next_anchor is not None:
        if previous.markdown_end > next_anchor.markdown_start:
            return SourceOrderSearchBound(
                subject_kind,
                subject_id,
                0,
                markdown_length,
                "global",
                "order_conflict",
                previous.occurrence_id,
                next_anchor.occurrence_id,
                previous.markdown_end,
                next_anchor.markdown_start,
            )
        return SourceOrderSearchBound(
            subject_kind,
            subject_id,
            previous.markdown_end,
            next_anchor.markdown_start,
            "two_sided",
            "bounded",
            previous.occurrence_id,
            next_anchor.occurrence_id,
        )
    if previous is not None:
        return SourceOrderSearchBound(
            subject_kind,
            subject_id,
            previous.markdown_end,
            markdown_length,
            "preceding_only",
            "bounded",
            previous.occurrence_id,
        )
    if next_anchor is not None:
        return SourceOrderSearchBound(
            subject_kind,
            subject_id,
            0,
            next_anchor.markdown_start,
            "following_only",
            "bounded",
            following_anchor_id=next_anchor.occurrence_id,
        )
    return SourceOrderSearchBound(
        subject_kind,
        subject_id,
        0,
        markdown_length,
        "global",
        "no_anchors",
    )


__all__ = [
    "PairedLlmHintRelationship",
    "PairedLlmLocationHint",
    "SearchBoundKind",
    "SearchBoundReason",
    "SearchSubjectKind",
    "SourceOrderAnchor",
    "SourceOrderSearchBound",
    "SourceOrderSearchDecision",
    "plan_source_order_search_bound",
]
