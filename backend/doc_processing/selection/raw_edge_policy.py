"""Directional policy for comparing raw PDF selections with aligned Markdown.

The raw PDF text is evidence for what the user selected; the aligned Markdown
is the richer candidate representation.  One monotonic token correspondence
therefore drives coverage, excess, and both raw-edge splice offsets.  The
legacy ``text_match_score`` remains a compatibility-only character ratio and
is never consulted by the decision policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Literal

from doc_processing.layout.alignment.ordered_alignment import ordered_token_pairs
from doc_processing.matching.normalization import (
    RENDERED_ALIGNMENT_PROFILE_ID,
    RenderedAlignmentTokens,
)

SELECTION_DIRECTIONAL_POLICY_ID = "selection-directional-evidence-v2"

# A Markdown candidate may add math/formatting tokens, but it may not grow
# without bound.  This is an explicit token budget rather than a second
# similarity score: at most twelve tokens or three tokens per selected token,
# whichever is larger, may be unexplained by raw selection evidence.
_MIN_CANDIDATE_EXTRA_TOKEN_BUDGET = 12
_CANDIDATE_EXTRA_TOKENS_PER_RAW_TOKEN = 3
_PARTIAL_WORD_MIN_CHARACTERS = 3
_WHITESPACE_RE = re.compile(r"\s+")

RawEdgeOutcomeReason = Literal[
    "empty_raw_kept_aligned",
    "empty_candidate_used_raw",
    "punctuation_exact_kept_aligned",
    "punctuation_only_used_raw",
    "raw_fully_explained",
    "raw_edges_spliced",
    "inpainted_markdown_preserved",
    "candidate_excess_used_raw",
    "raw_middle_missing_used_raw",
    "raw_coverage_too_low_used_raw",
]
CorrespondenceKind = Literal["exact", "partial_word"]
_SelectionPair = tuple[int, int, CorrespondenceKind]


@dataclass(frozen=True, slots=True)
class SelectionTokenCorrespondence:
    """One ordered raw/candidate token pair with half-open source spans."""

    raw_token_index: int
    candidate_token_index: int
    raw_span: tuple[int, int]
    candidate_span: tuple[int, int]
    raw_value: str
    candidate_value: str
    kind: CorrespondenceKind


@dataclass(frozen=True, slots=True)
class RawToMarkdownEvidence:
    """Canonical directional evidence for one raw/Markdown comparison.

    ``compare_raw_to_markdown`` is the only production constructor. The raw-edge
    policy consumes the object directly; resolver telemetry projects its
    properties. Exact derivatives deliberately live here
    so internal callers cannot construct contradictory flat metrics.
    """

    correspondences: tuple[SelectionTokenCorrespondence, ...]
    raw_token_count: int
    candidate_token_count: int
    raw_prefix: str
    raw_suffix: str

    @property
    def correspondence_count(self) -> int:
        return len(self.correspondences)

    @property
    def raw_coverage(self) -> float:
        return (
            self.correspondence_count / self.raw_token_count
            if self.raw_token_count
            else 1.0
        )

    @property
    def candidate_excess_token_count(self) -> int:
        return max(0, self.candidate_token_count - self.correspondence_count)

    @property
    def candidate_excess_ratio(self) -> float:
        return (
            self.candidate_excess_token_count / self.raw_token_count
            if self.raw_token_count
            else float(self.candidate_excess_token_count > 0)
        )

    @property
    def candidate_extra_token_budget(self) -> int:
        return max(
            _MIN_CANDIDATE_EXTRA_TOKEN_BUDGET,
            self.raw_token_count * _CANDIDATE_EXTRA_TOKENS_PER_RAW_TOKEN,
        )

    @property
    def unmatched_raw_only_at_edges(self) -> bool:
        if not self.correspondences:
            return False
        first_index = self.correspondences[0].raw_token_index
        last_index = self.correspondences[-1].raw_token_index
        matched = {item.raw_token_index for item in self.correspondences}
        return all(
            index < first_index or index > last_index
            for index in range(self.raw_token_count)
            if index not in matched
        )

    @property
    def raw_core_span(self) -> tuple[int, int] | None:
        if not self.correspondences:
            return None
        return (
            self.correspondences[0].raw_span[0],
            self.correspondences[-1].raw_span[1],
        )

    @property
    def candidate_core_span(self) -> tuple[int, int] | None:
        if not self.correspondences:
            return None
        return (
            self.correspondences[0].candidate_span[0],
            self.correspondences[-1].candidate_span[1],
        )

    @property
    def policy_id(self) -> str:
        return SELECTION_DIRECTIONAL_POLICY_ID

    @property
    def normalization_profile_id(self) -> str:
        return RENDERED_ALIGNMENT_PROFILE_ID

    @property
    def candidate_excess_within_budget(self) -> bool:
        return self.candidate_excess_token_count <= self.candidate_extra_token_budget


@dataclass(frozen=True, slots=True)
class RawEdgePolicyResult:
    """Resolved text plus the evidence and named policy outcome."""

    text: str
    text_match_score: float
    preserved_raw_edges: bool
    fell_back_to_raw: bool
    outcome_reason: RawEdgeOutcomeReason
    evidence: RawToMarkdownEvidence


def apply_raw_edge_policy(
    *,
    raw_text: str,
    result_text: str,
    preserve_inpainted_markdown: bool = False,
) -> RawEdgePolicyResult:
    """Choose aligned, mixed, or raw text from one monotonic correspondence.

    A trusted inpainted candidate owns the text between its mapped anchors, so
    this final comparison cannot replace that Markdown middle with raw PDF text.
    """

    evidence = compare_raw_to_markdown(raw_text=raw_text, candidate_text=result_text)

    if not raw_text.strip():
        return _result(
            text=result_text,
            raw_text=raw_text,
            evidence=evidence,
            reason="empty_raw_kept_aligned",
        )
    if not result_text.strip():
        return _result(
            text=raw_text,
            raw_text=raw_text,
            evidence=evidence,
            reason="empty_candidate_used_raw",
            fell_back_to_raw=True,
        )

    if preserve_inpainted_markdown:
        return _result(
            text=result_text,
            raw_text=raw_text,
            evidence=evidence,
            reason="inpainted_markdown_preserved",
        )

    if evidence.raw_token_count == 0:
        if raw_text.strip() == result_text.strip():
            return _result(
                text=result_text,
                raw_text=raw_text,
                evidence=evidence,
                reason="punctuation_exact_kept_aligned",
            )
        return _result(
            text=raw_text,
            raw_text=raw_text,
            evidence=evidence,
            reason="punctuation_only_used_raw",
            fell_back_to_raw=True,
        )

    if not evidence.candidate_excess_within_budget:
        return _result(
            text=raw_text,
            raw_text=raw_text,
            evidence=evidence,
            reason="candidate_excess_used_raw",
            fell_back_to_raw=True,
        )

    if evidence.raw_coverage == 1.0 and (evidence.raw_prefix or evidence.raw_suffix):
        return _result(
            text=_join_parts(
                evidence.raw_prefix,
                result_text,
                evidence.raw_suffix,
            ),
            raw_text=raw_text,
            evidence=evidence,
            reason="raw_edges_spliced",
            preserved_raw_edges=True,
        )

    if evidence.raw_coverage == 1.0:
        return _result(
            text=result_text,
            raw_text=raw_text,
            evidence=evidence,
            reason="raw_fully_explained",
        )

    if evidence.correspondences and evidence.unmatched_raw_only_at_edges:
        mixed_text = _join_parts(
            evidence.raw_prefix,
            result_text,
            evidence.raw_suffix,
        )
        if mixed_text != result_text.strip():
            return _result(
                text=mixed_text,
                raw_text=raw_text,
                evidence=evidence,
                reason="raw_edges_spliced",
                preserved_raw_edges=True,
            )

    if evidence.correspondences:
        reason: RawEdgeOutcomeReason = "raw_middle_missing_used_raw"
    else:
        reason = "raw_coverage_too_low_used_raw"
    return _result(
        text=raw_text,
        raw_text=raw_text,
        evidence=evidence,
        reason=reason,
        fell_back_to_raw=True,
    )


def compare_raw_to_markdown(
    *,
    raw_text: str,
    candidate_text: str,
) -> RawToMarkdownEvidence:
    """Build raw-coverage and candidate-excess facts from one alignment."""

    raw = RenderedAlignmentTokens.from_text(raw_text)
    candidate = RenderedAlignmentTokens.from_text(candidate_text)
    pairs = _with_partial_word_edges(
        tuple(
            (pair.source_index, pair.candidate_index, "exact")
            for pair in ordered_token_pairs(raw.values, candidate.values)
            if pair.kind == "exact"
        ),
        raw_values=raw.values,
        candidate_values=candidate.values,
    )
    correspondences = tuple(
        SelectionTokenCorrespondence(
            raw_token_index=pair[0],
            candidate_token_index=pair[1],
            raw_span=(
                raw.tokens[pair[0]].raw_start,
                raw.tokens[pair[0]].raw_end,
            ),
            candidate_span=(
                candidate.tokens[pair[1]].raw_start,
                candidate.tokens[pair[1]].raw_end,
            ),
            raw_value=raw.values[pair[0]],
            candidate_value=candidate.values[pair[1]],
            kind=pair[2],
        )
        for pair in pairs
    )
    raw_token_count = len(raw.tokens)
    candidate_token_count = len(candidate.tokens)
    raw_prefix = ""
    raw_suffix = ""
    if correspondences:
        first = correspondences[0]
        last = correspondences[-1]
        raw_indices = {item.raw_token_index for item in correspondences}
        unmatched_only_at_edges = all(
            index < first.raw_token_index or index > last.raw_token_index
            for index in range(raw_token_count)
            if index not in raw_indices
        )
        if unmatched_only_at_edges:
            if first.raw_token_index > 0 and first.candidate_token_index == 0:
                raw_prefix = raw_text[: first.raw_span[0]].strip()
            elif first.raw_token_index == 0 and first.candidate_token_index == 0:
                raw_prefix = _prefix_punctuation_delta(
                    raw_text[: first.raw_span[0]],
                    candidate_text[: first.candidate_span[0]],
                )
            if (
                last.raw_token_index < raw_token_count - 1
                and last.candidate_token_index == candidate_token_count - 1
            ):
                next_raw_token = raw.tokens[last.raw_token_index + 1]
                raw_suffix = raw_text[next_raw_token.raw_start :].strip()
            elif (
                last.raw_token_index == raw_token_count - 1
                and last.candidate_token_index == candidate_token_count - 1
            ):
                raw_suffix = _suffix_punctuation_delta(
                    raw_text[last.raw_span[1] :],
                    candidate_text[last.candidate_span[1] :],
                )

    return RawToMarkdownEvidence(
        correspondences=correspondences,
        raw_token_count=raw_token_count,
        candidate_token_count=candidate_token_count,
        raw_prefix=raw_prefix,
        raw_suffix=raw_suffix,
    )


def _with_partial_word_edges(
    pairs: tuple[_SelectionPair, ...],
    *,
    raw_values: tuple[str, ...],
    candidate_values: tuple[str, ...],
) -> tuple[_SelectionPair, ...]:
    """Add only monotonic first/last partial-word boundary correspondences."""

    if not raw_values or not candidate_values:
        return pairs
    output = list(pairs)
    raw_used = {pair[0] for pair in output}
    candidate_used = {pair[1] for pair in output}
    for raw_index in (0, len(raw_values) - 1):
        if raw_index < 0 or raw_index in raw_used:
            continue
        raw_value = raw_values[raw_index]
        if len(raw_value) < _PARTIAL_WORD_MIN_CHARACTERS:
            continue
        lower_candidate = output[-1][1] + 1 if output and raw_index else 0
        upper_candidate = (
            output[0][1] if output and raw_index == 0 else len(candidate_values)
        )
        candidates = [
            index
            for index in range(lower_candidate, upper_candidate)
            if index not in candidate_used
            and _is_partial_word(raw_value, candidate_values[index])
        ]
        if not candidates:
            continue
        candidate_index = candidates[-1] if raw_index else candidates[0]
        output.append((raw_index, candidate_index, "partial_word"))
        raw_used.add(raw_index)
        candidate_used.add(candidate_index)
    output.sort(key=lambda item: (item[0], item[1]))
    return tuple(output)


def _is_partial_word(raw_value: str, candidate_value: str) -> bool:
    shorter, longer = sorted((raw_value, candidate_value), key=len)
    return len(shorter) >= _PARTIAL_WORD_MIN_CHARACTERS and (
        longer.startswith(shorter) or longer.endswith(shorter)
    )


def _prefix_punctuation_delta(raw_prefix: str, candidate_prefix: str) -> str:
    if raw_prefix.strip() and raw_prefix.strip() in candidate_prefix:
        return ""
    common = 0
    while (
        common < len(raw_prefix)
        and common < len(candidate_prefix)
        and raw_prefix[-common - 1] == candidate_prefix[-common - 1]
    ):
        common += 1
    return raw_prefix[: len(raw_prefix) - common if common else None].strip()


def _suffix_punctuation_delta(raw_suffix: str, candidate_suffix: str) -> str:
    if raw_suffix.strip() and raw_suffix.strip() in candidate_suffix:
        return ""
    common = 0
    while (
        common < len(raw_suffix)
        and common < len(candidate_suffix)
        and raw_suffix[common] == candidate_suffix[common]
    ):
        common += 1
    return raw_suffix[common:].strip()


def _join_parts(*parts: str) -> str:
    return " ".join(part.strip() for part in parts if part.strip())


def _result(
    *,
    text: str,
    raw_text: str,
    evidence: RawToMarkdownEvidence,
    reason: RawEdgeOutcomeReason,
    preserved_raw_edges: bool = False,
    fell_back_to_raw: bool = False,
) -> RawEdgePolicyResult:
    compatibility_score = 0.0
    if raw_text.strip() and not fell_back_to_raw:
        compatibility_score = SequenceMatcher(
            None,
            _WHITESPACE_RE.sub(" ", raw_text).strip().lower(),
            _WHITESPACE_RE.sub(" ", text).strip().lower(),
        ).ratio()
    return RawEdgePolicyResult(
        text=text.strip(),
        text_match_score=compatibility_score,
        preserved_raw_edges=preserved_raw_edges,
        fell_back_to_raw=fell_back_to_raw,
        outcome_reason=reason,
        evidence=evidence,
    )


__all__ = [
    "SELECTION_DIRECTIONAL_POLICY_ID",
    "RawEdgeOutcomeReason",
    "RawEdgePolicyResult",
    "RawToMarkdownEvidence",
    "SelectionTokenCorrespondence",
    "apply_raw_edge_policy",
    "compare_raw_to_markdown",
]
