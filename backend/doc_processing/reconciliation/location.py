"""High-precision OCR Markdown location using structural and edge-token evidence."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import ceil, floor
import re
from typing import Literal

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.matching.tokens import TokenizedText

from .contracts import ReconciliationPolicy, ReconciliationScores
from .scoring import (
    NormalizedContent,
    passes_completeness_gate,
    score_content,
)


STATEMENT_TYPES = (
    "definition",
    "notation",
    "algorithm",
    "example",
    "remark",
    "assumption",
    "observation",
    "lemma",
    "proposition",
    "theorem",
    "corollary",
    "conjecture",
    "claim",
    "problem",
    "exercise",
)
_TYPE_PATTERN = "|".join(STATEMENT_TYPES)
_STATEMENT_HEADING_RE = re.compile(
    rf"^[ \t]*(?P<hash>\#{{1,6}}[ \t]+)?(?P<bold>\*\*|__)?[ \t]*"
    rf"(?P<type>{_TYPE_PATTERN})"
    r"(?:[ \t]+(?P<label>[A-Za-z]?\d+(?:\.\d+)*))?"
    r"[ \t]*(?:[.:)])?[ \t]*(?:\*\*|__)?[ \t]*",
    re.IGNORECASE,
)
_PROOF_HEADING_RE = re.compile(
    r"^[ \t]*(?P<hash>\#{1,6}[ \t]+)?(?P<bold>\*\*|__)?[ \t]*"
    r"Proof(?:[ \t]+of[ \t]+(?P<owner>[^\n.:]+))?"
    r"[ \t]*(?:[.:])?[ \t]*(?:\*\*|__)?[ \t]*",
    re.IGNORECASE,
)
_ATX_HEADING_RE = re.compile(r"^[ \t]*\#{1,6}[ \t]+")

CandidateKind = Literal["heading", "edge_tokens", "exact_tokens"]


@dataclass(frozen=True, slots=True)
class OcrLocationCandidate:
    start: int
    end: int
    method: CandidateKind
    heading_type: str | None = None
    heading_label: str | None = None


@dataclass(frozen=True, slots=True)
class ScoredOcrLocation:
    candidate: OcrLocationCandidate
    scores: ReconciliationScores


@dataclass(frozen=True, slots=True)
class OcrLocationDecision:
    accepted: ScoredOcrLocation | None
    best: ScoredOcrLocation | None
    runner_up: ScoredOcrLocation | None
    ambiguity_margin: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class _Heading:
    start: int
    line_end: int
    body_start: int
    kind: Literal["statement", "proof", "section"]
    statement_type: str | None = None
    label: str | None = None


@dataclass(frozen=True, slots=True)
class OcrLocationIndex:
    """Document-wide structures shared by all statement/proof location calls."""

    markdown_text: str
    tokenized: TokenizedText
    headings: tuple[_Heading, ...]
    heading_starts: tuple[int, ...]
    next_heading_starts: tuple[int, ...]
    token_raw_starts: tuple[int, ...]
    token_raw_ends: tuple[int, ...]

    def heading_range(self, start: int, end: int) -> range:
        return range(
            bisect_left(self.heading_starts, start),
            bisect_left(self.heading_starts, end),
        )

    def preceding_heading(self, offset: int) -> _Heading | None:
        index = bisect_right(self.heading_starts, offset) - 1
        return self.headings[index] if index >= 0 else None

    def crosses_heading(self, start: int, end: int) -> bool:
        index = bisect_right(self.heading_starts, start)
        return index < len(self.heading_starts) and self.heading_starts[index] < end

    def token_range_for_raw_bounds(self, start: int, end: int) -> tuple[int, int]:
        return (
            bisect_right(self.token_raw_ends, start),
            bisect_left(self.token_raw_starts, end),
        )


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _scan_headings(markdown_text: str) -> tuple[_Heading, ...]:
    headings: list[_Heading] = []
    offset = 0
    for line_with_ending in markdown_text.splitlines(keepends=True):
        line = line_with_ending.rstrip("\r\n")
        line_end = offset + len(line_with_ending)
        statement_match = _STATEMENT_HEADING_RE.match(line)
        if statement_match is not None:
            prefix_is_explicit = bool(
                statement_match.group("hash") or statement_match.group("bold")
            )
            label = statement_match.group("label")
            remainder = line[statement_match.end() :].strip()
            # A bare type word or a numbered/marked prefix is structure. Plain
            # prose beginning "theorem ..." is not admitted as a heading.
            if prefix_is_explicit or label is not None or not remainder:
                headings.append(
                    _Heading(
                        start=offset,
                        line_end=line_end,
                        body_start=(
                            offset + statement_match.end() if remainder else line_end
                        ),
                        kind="statement",
                        statement_type=statement_match.group("type").casefold(),
                        label=label,
                    )
                )
                offset = line_end
                continue
        proof_match = _PROOF_HEADING_RE.match(line)
        if proof_match is not None:
            prefix_is_explicit = bool(
                proof_match.group("hash") or proof_match.group("bold")
            )
            remainder = line[proof_match.end() :].strip()
            if prefix_is_explicit or proof_match.group("owner") or not remainder:
                headings.append(
                    _Heading(
                        start=offset,
                        line_end=line_end,
                        body_start=(
                            offset + proof_match.end() if remainder else line_end
                        ),
                        kind="proof",
                    )
                )
                offset = line_end
                continue
        if _ATX_HEADING_RE.match(line):
            headings.append(
                _Heading(
                    start=offset,
                    line_end=line_end,
                    body_start=line_end,
                    kind="section",
                )
            )
        offset = line_end
    if markdown_text and not markdown_text.endswith(("\n", "\r")):
        # splitlines(keepends=True) already advanced by the final line length.
        assert offset == len(markdown_text)
    return tuple(headings)


def build_ocr_location_index(markdown_text: str) -> OcrLocationIndex:
    """Normalize and scan one OCR document exactly once per reconciliation."""

    tokenized = TokenizedText.from_text(markdown_text, normalize_statement_text)
    headings = _scan_headings(markdown_text)
    heading_starts = tuple(heading.start for heading in headings)
    return OcrLocationIndex(
        markdown_text=markdown_text,
        tokenized=tokenized,
        headings=headings,
        heading_starts=heading_starts,
        next_heading_starts=(*heading_starts[1:], len(markdown_text)),
        token_raw_starts=tuple(token.raw_start for token in tokenized.tokens),
        token_raw_ends=tuple(token.raw_end for token in tokenized.tokens),
    )


def _structured_candidates(
    markdown_text: str,
    *,
    start: int,
    end: int,
    kind: Literal["statement", "proof"],
    canonical_type: str | None,
    display_number: str | None,
    location_index: OcrLocationIndex,
) -> list[OcrLocationCandidate]:
    candidates: list[OcrLocationCandidate] = []
    for index in location_index.heading_range(start, end):
        heading = location_index.headings[index]
        if heading.kind != kind:
            continue
        if (
            kind == "statement"
            and canonical_type is not None
            and heading.statement_type != canonical_type.casefold()
        ):
            continue
        if display_number and heading.label and heading.label != display_number:
            continue
        # Proof and statement bodies both stop at the next indexed structural
        # heading, bounded by the caller's search interval.
        boundary = min(end, location_index.next_heading_starts[index])
        span = _trim_span(markdown_text, max(start, heading.body_start), boundary)
        if span is None:
            continue
        candidates.append(
            OcrLocationCandidate(
                start=span[0],
                end=span[1],
                method="heading",
                heading_type=heading.statement_type,
                heading_label=heading.label,
            )
        )
    return candidates


def _token_range_for_raw_bounds(
    location_index: OcrLocationIndex, start: int, end: int
) -> tuple[int, int]:
    return location_index.token_range_for_raw_bounds(start, end)


def _edge_token_candidates(
    markdown_text: str,
    source: NormalizedContent,
    *,
    start: int,
    end: int,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> list[OcrLocationCandidate]:
    tokenized = location_index.tokenized
    range_start, range_end = _token_range_for_raw_bounds(location_index, start, end)
    window = tokenized.full_window.slice_absolute(range_start, range_end)
    if not source.tokens or not window.has_tokens:
        return []

    output: list[OcrLocationCandidate] = []
    seen: set[tuple[int, int]] = set()
    source_count = len(source.tokens)
    for count in policy.edge_ngram_sizes:
        if source_count < count:
            continue
        prefix = source.tokens[:count]
        suffix = source.tokens[-count:]
        prefix_matches = window.find_sequence_matches(prefix)
        suffix_matches = window.find_sequence_matches(suffix)
        suffix_ends = tuple(suffix_end for _, suffix_end in suffix_matches)
        minimum_count = policy.proof_min_length_ratio * 0.9 * source_count
        maximum_count = policy.proof_max_length_ratio * 1.1 * source_count
        for prefix_start, _ in prefix_matches:
            minimum_end = max(prefix_start + 1, ceil(prefix_start + minimum_count))
            maximum_end = floor(prefix_start + maximum_count)
            suffix_start = bisect_left(suffix_ends, minimum_end)
            suffix_stop = bisect_right(suffix_ends, maximum_end)
            for suffix_end in suffix_ends[suffix_start:suffix_stop]:
                candidate_count = suffix_end - prefix_start
                length_ratio = candidate_count / source_count
                if not (
                    policy.proof_min_length_ratio * 0.9
                    <= length_ratio
                    <= policy.proof_max_length_ratio * 1.1
                ):
                    continue
                raw_span = window.raw_span_for_absolute_strict(prefix_start, suffix_end)
                if raw_span is None or raw_span in seen:
                    continue
                if location_index.crosses_heading(*raw_span):
                    # Exact edge anchors must not turn an omitted boundary into
                    # a span that swallows another statement, proof, or section.
                    continue
                seen.add(raw_span)
                output.append(
                    OcrLocationCandidate(
                        start=raw_span[0],
                        end=raw_span[1],
                        method=(
                            "exact_tokens"
                            if candidate_count == source_count
                            else "edge_tokens"
                        ),
                    )
                )
                if len(output) >= 96:
                    return output
    return output


def locate_ocr_content(
    markdown_text: str,
    source_text: str,
    *,
    start: int = 0,
    end: int | None = None,
    kind: Literal["statement", "proof"] = "statement",
    canonical_type: str | None = None,
    display_number: str | None = None,
    policy: ReconciliationPolicy | None = None,
    location_index: OcrLocationIndex | None = None,
) -> OcrLocationDecision:
    """Locate a unique complete OCR slice inside a bounded raw interval."""

    selected_policy = policy or ReconciliationPolicy()
    if location_index is None:
        location_index = build_ocr_location_index(markdown_text)
    elif (
        location_index.markdown_text is not markdown_text
        and location_index.markdown_text != markdown_text
    ):
        raise ValueError("OCR location index belongs to a different Markdown document")
    end = len(markdown_text) if end is None else min(len(markdown_text), max(0, end))
    start = min(end, max(0, start))
    source = NormalizedContent.from_text(source_text)
    if not source.tokens:
        return OcrLocationDecision(None, None, None, None, "empty_normalized_source")

    candidates = _structured_candidates(
        markdown_text,
        start=start,
        end=end,
        kind=kind,
        canonical_type=canonical_type,
        display_number=display_number,
        location_index=location_index,
    )
    candidates.extend(
        _edge_token_candidates(
            markdown_text,
            source,
            start=start,
            end=end,
            policy=selected_policy,
            location_index=location_index,
        )
    )
    unique: dict[tuple[int, int], OcrLocationCandidate] = {}
    for candidate in candidates:
        existing = unique.get((candidate.start, candidate.end))
        if existing is None or candidate.method == "heading":
            unique[(candidate.start, candidate.end)] = candidate

    scored = [
        ScoredOcrLocation(
            candidate=candidate,
            scores=score_content(
                source,
                NormalizedContent.from_text(
                    markdown_text[candidate.start : candidate.end]
                ),
            ),
        )
        for candidate in unique.values()
    ]
    scored.sort(
        key=lambda item: (
            -item.scores.composite,
            0 if item.candidate.method == "heading" else 1,
            item.candidate.start,
            item.candidate.end,
        )
    )
    best = scored[0] if scored else None
    runner_up = scored[1] if len(scored) > 1 else None
    if best is None:
        return OcrLocationDecision(None, None, None, None, "no_boundary_candidate")

    if kind == "statement":
        accepted = passes_completeness_gate(
            best.scores,
            min_composite=selected_policy.location_min_composite,
            min_recall=selected_policy.location_min_recall,
            min_precision=selected_policy.location_min_precision,
            min_order=selected_policy.location_min_order,
            min_char=selected_policy.location_min_char,
            min_length_ratio=selected_policy.location_min_length_ratio,
            max_length_ratio=selected_policy.location_max_length_ratio,
        )
        required_margin = selected_policy.location_ambiguity_margin
    else:
        accepted = passes_completeness_gate(
            best.scores,
            min_composite=selected_policy.proof_min_composite,
            min_recall=selected_policy.proof_min_recall,
            min_precision=selected_policy.proof_min_precision,
            min_order=selected_policy.proof_min_order,
            min_char=selected_policy.proof_min_char,
            min_length_ratio=selected_policy.proof_min_length_ratio,
            max_length_ratio=selected_policy.proof_max_length_ratio,
        )
        required_margin = selected_policy.proof_ambiguity_margin
    if not accepted:
        return OcrLocationDecision(None, best, runner_up, None, "completeness_gate")

    margin = (
        best.scores.composite - runner_up.scores.composite
        if runner_up is not None
        else 1.0
    )
    if runner_up is not None and margin < required_margin:
        return OcrLocationDecision(None, best, runner_up, margin, "ambiguous_margin")
    return OcrLocationDecision(best, best, runner_up, margin, "accepted")


__all__ = [
    "OcrLocationCandidate",
    "OcrLocationDecision",
    "OcrLocationIndex",
    "ScoredOcrLocation",
    "build_ocr_location_index",
    "locate_ocr_content",
]
