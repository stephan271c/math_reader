"""High-precision OCR Markdown location using structural and edge-token evidence."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import ceil, floor
import re
from typing import Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.latex_utils.statements.types import STATEMENT_ENVIRONMENTS
from doc_processing.markdown.scanning import MarkdownLineRole, scan_markdown
from doc_processing.matching.content import (
    ContentMatchScores,
    PreparedStatementContent,
    score_content,
)
from doc_processing.matching.tokens import TokenizedText
from doc_processing.text_spans import trim_text_span

from .contracts import ReconciliationPolicy


_TYPE_PATTERN = "|".join(
    re.escape(name) for name in sorted(STATEMENT_ENVIRONMENTS, key=len, reverse=True)
)
_LABEL_PATTERN = (
    r"[A-Za-z]?\d+(?:\.\d+)*"
    r"(?=$|[ \t]|[:)\-]|\.(?!\d))"
)
_STATEMENT_PREFIX_RE = re.compile(
    rf"^(?P<type>{_TYPE_PATTERN})(?!\w)"
    rf"(?:[ \t]+(?P<label>{_LABEL_PATTERN}))?",
    re.IGNORECASE,
)
_PROOF_PREFIX_RE = re.compile(r"^Proof(?!\w)", re.IGNORECASE)
_PROOF_OWNER_RE = re.compile(
    rf"^[ \t]+of[ \t]+(?P<type>{_TYPE_PATTERN})(?!\w)"
    rf"[ \t]+(?P<label>{_LABEL_PATTERN})",
    re.IGNORECASE,
)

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
    scores: ContentMatchScores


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
    owner_type: str | None = None
    owner_label: str | None = None


@dataclass(frozen=True, slots=True)
class _HeadingContent:
    text: str
    start: int
    explicit: bool
    outer_suffix: str | None = None
    outer_suffix_start: int | None = None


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


def _heading_content(
    text: str,
    *,
    start: int,
    explicit: bool,
) -> _HeadingContent:
    leading = len(text) - len(text.lstrip(" \t"))
    content = text[leading:]
    content_start = start + leading
    marker = content[:2]
    if marker not in {"**", "__"}:
        return _HeadingContent(content, content_start, explicit)

    closing = content.find(marker, 2)
    if closing < 0:
        return _HeadingContent(content, content_start, explicit)
    suffix = content[closing + 2 :]
    suffix_text = suffix.lstrip(" \t")
    return _HeadingContent(
        content[2:closing],
        content_start + 2,
        True,
        suffix if suffix_text else None,
        content_start + closing + 2 if suffix_text else None,
    )


def _suffix_body_start(
    suffix: str,
    *,
    start: int,
    line_end: int,
    allow_unseparated_body: bool,
    explicit: bool,
) -> int | None:
    leading = len(suffix) - len(suffix.lstrip(" \t"))
    stripped = suffix[leading:]
    if not stripped:
        return line_end
    if stripped[0] in ".:)-":
        after_separator = stripped[1:]
        separator_space = len(after_separator) - len(after_separator.lstrip(" \t"))
        body = after_separator[separator_space:]
        return start + leading + 1 + separator_space if body else line_end
    if allow_unseparated_body:
        return start + leading
    return line_end if explicit else None


def _inline_body_start(
    content: _HeadingContent,
    *,
    prefix_end: int,
    line_end: int,
    plain_numbered: bool,
    force_next_line: bool,
) -> int | None:
    if force_next_line:
        return line_end
    if content.outer_suffix is not None and content.outer_suffix_start is not None:
        return _suffix_body_start(
            content.outer_suffix,
            start=content.outer_suffix_start,
            line_end=line_end,
            allow_unseparated_body=True,
            explicit=True,
        )

    remainder = content.text[prefix_end:]
    return _suffix_body_start(
        remainder,
        start=content.start + prefix_end,
        line_end=line_end,
        allow_unseparated_body=plain_numbered,
        explicit=content.explicit,
    )


def _parse_statement_heading(
    content: _HeadingContent,
    *,
    heading_start: int,
    line_end: int,
    force_next_line: bool,
) -> _Heading | None:
    match = _STATEMENT_PREFIX_RE.match(content.text)
    if match is None:
        return None
    label = match.group("label")
    body_start = _inline_body_start(
        content,
        prefix_end=match.end(),
        line_end=line_end,
        plain_numbered=label is not None and not content.explicit,
        force_next_line=force_next_line,
    )
    if body_start is None:
        return None
    statement_type = normalize_type(match.group("type"))
    if statement_type is None:
        return None
    return _Heading(
        start=heading_start,
        line_end=line_end,
        body_start=body_start,
        kind="statement",
        statement_type=statement_type,
        label=label,
    )


def _parse_proof_heading(
    content: _HeadingContent,
    *,
    heading_start: int,
    line_end: int,
    force_next_line: bool,
) -> _Heading | None:
    proof = _PROOF_PREFIX_RE.match(content.text)
    if proof is None:
        return None
    prefix_end = proof.end()
    owner_type: str | None = None
    owner_label: str | None = None
    owner = _PROOF_OWNER_RE.match(content.text[prefix_end:])
    if owner is not None:
        prefix_end += owner.end()
        owner_type = normalize_type(owner.group("type"))
        owner_label = owner.group("label")
    body_start = _inline_body_start(
        content,
        prefix_end=prefix_end,
        line_end=line_end,
        plain_numbered=False,
        force_next_line=force_next_line,
    )
    remainder = content.text[prefix_end:].strip()
    has_separator = bool(remainder and remainder[0] in ".:)-")
    if body_start is None or (
        not content.explicit and owner is None and remainder and not has_separator
    ):
        return None
    return _Heading(
        start=heading_start,
        line_end=line_end,
        body_start=body_start,
        kind="proof",
        owner_type=owner_type,
        owner_label=owner_label,
    )


def _scan_headings(markdown_text: str) -> tuple[_Heading, ...]:
    scan = scan_markdown(markdown_text)
    headings: list[_Heading] = []
    index = 0
    while index < len(scan.records):
        record = scan.records[index]
        if record.role in {
            MarkdownLineRole.ATX_HEADING,
            MarkdownLineRole.SETEXT_HEADING_TEXT,
        }:
            force_next_line = record.role == MarkdownLineRole.SETEXT_HEADING_TEXT
            if force_next_line:
                raw_line = record.line.text
                indent = len(raw_line) - len(raw_line.lstrip(" "))
                if indent > 3 or raw_line[indent:].startswith("\t"):
                    index += 2
                    continue
            heading_text = record.heading_text or ""
            text_offset = record.line.text.find(heading_text)
            content = _heading_content(
                heading_text,
                start=record.line.start + max(0, text_offset),
                explicit=True,
            )
            line_end = record.line.end
            if force_next_line and index + 1 < len(scan.records):
                underline = scan.records[index + 1]
                if underline.role == MarkdownLineRole.SETEXT_HEADING_UNDERLINE:
                    line_end = underline.line.end
            heading = _parse_statement_heading(
                content,
                heading_start=record.line.start,
                line_end=line_end,
                force_next_line=force_next_line,
            ) or _parse_proof_heading(
                content,
                heading_start=record.line.start,
                line_end=line_end,
                force_next_line=force_next_line,
            )
            headings.append(
                heading
                or _Heading(
                    start=record.line.start,
                    line_end=line_end,
                    body_start=line_end,
                    kind="section",
                )
            )
            index += 2 if force_next_line else 1
            continue

        if record.role == MarkdownLineRole.CONTENT:
            line = record.line.text
            indent = len(line) - len(line.lstrip(" "))
            if indent <= 3 and not line[indent:].startswith("\t"):
                content = _heading_content(
                    line,
                    start=record.line.start,
                    explicit=False,
                )
                heading = _parse_statement_heading(
                    content,
                    heading_start=record.line.start,
                    line_end=record.line.end,
                    force_next_line=False,
                ) or _parse_proof_heading(
                    content,
                    heading_start=record.line.start,
                    line_end=record.line.end,
                    force_next_line=False,
                )
                if heading is not None:
                    headings.append(heading)
        index += 1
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


def structured_location_candidates(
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
            and normalize_type(heading.statement_type) != normalize_type(canonical_type)
        ):
            continue
        if (
            display_number
            and heading.label
            and normalize_label_canonical(heading.label)
            != normalize_label_canonical(display_number)
        ):
            continue
        # Proof and statement bodies both stop at the next indexed structural
        # heading, bounded by the caller's search interval.
        boundary = min(end, location_index.next_heading_starts[index])
        trimmed = trim_text_span(
            markdown_text, max(start, heading.body_start), boundary
        )
        if trimmed is None:
            continue
        span = trimmed[0]
        candidates.append(
            OcrLocationCandidate(
                start=span.start,
                end=span.end,
                method="heading",
                heading_type=heading.statement_type,
                heading_label=heading.label,
            )
        )
    return candidates


def token_range_for_raw_bounds(
    location_index: OcrLocationIndex, start: int, end: int
) -> tuple[int, int]:
    return location_index.token_range_for_raw_bounds(start, end)


def _edge_token_candidates(
    markdown_text: str,
    source: PreparedStatementContent,
    *,
    start: int,
    end: int,
    kind: Literal["statement", "proof"],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> list[OcrLocationCandidate]:
    tokenized = location_index.tokenized
    range_start, range_end = token_range_for_raw_bounds(location_index, start, end)
    window = tokenized.full_window.slice_absolute(range_start, range_end)
    if not source.tokens or not window.has_tokens:
        return []

    output: list[OcrLocationCandidate] = []
    seen: set[tuple[int, int]] = set()
    source_count = len(source.tokens)
    if kind == "statement":
        minimum_ratio = policy.location_min_length_ratio
        maximum_ratio = policy.location_max_length_ratio
    else:
        minimum_ratio = policy.proof_min_length_ratio
        maximum_ratio = policy.proof_max_length_ratio
    for count in policy.edge_ngram_sizes:
        if source_count < count:
            continue
        prefix = source.tokens[:count]
        suffix = source.tokens[-count:]
        prefix_matches = window.find_sequence_matches(prefix)
        suffix_matches = window.find_sequence_matches(suffix)
        suffix_ends = tuple(suffix_end for _, suffix_end in suffix_matches)
        minimum_count = minimum_ratio * 0.9 * source_count
        maximum_count = maximum_ratio * 1.1 * source_count
        for prefix_start, _ in prefix_matches:
            minimum_end = max(prefix_start + 1, ceil(prefix_start + minimum_count))
            maximum_end = floor(prefix_start + maximum_count)
            suffix_start = bisect_left(suffix_ends, minimum_end)
            suffix_stop = bisect_right(suffix_ends, maximum_end)
            for suffix_end in suffix_ends[suffix_start:suffix_stop]:
                candidate_count = suffix_end - prefix_start
                length_ratio = candidate_count / source_count
                if not (minimum_ratio * 0.9 <= length_ratio <= maximum_ratio * 1.1):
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
    source = PreparedStatementContent.from_text(source_text)
    if not source.tokens:
        return OcrLocationDecision(None, None, None, None, "empty_normalized_source")

    candidates = structured_location_candidates(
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
            kind=kind,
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
                PreparedStatementContent.from_text(
                    markdown_text[candidate.start : candidate.end]
                ),
            ),
        )
        for candidate in unique.values()
    ]
    scored.sort(
        key=lambda item: (
            -item.scores.ordered_similarity,
            0 if item.candidate.method == "heading" else 1,
            item.candidate.start,
            item.candidate.end,
        )
    )
    best = scored[0] if scored else None
    runner_up = scored[1] if len(scored) > 1 else None
    if best is None:
        return OcrLocationDecision(None, None, None, None, "no_boundary_candidate")

    gate = (
        selected_policy.statement_location_gate
        if kind == "statement"
        else selected_policy.proof_gate
    )
    if not gate.accepts(best.scores):
        return OcrLocationDecision(None, best, runner_up, None, "completeness_gate")

    margin = (
        best.scores.ordered_similarity - runner_up.scores.ordered_similarity
        if runner_up is not None
        else 1.0
    )
    if runner_up is not None and margin == 0:
        return OcrLocationDecision(None, best, runner_up, margin, "ambiguous_tie")
    return OcrLocationDecision(best, best, runner_up, margin, "accepted")


__all__ = [
    "OcrLocationCandidate",
    "OcrLocationDecision",
    "OcrLocationIndex",
    "ScoredOcrLocation",
    "build_ocr_location_index",
    "locate_ocr_content",
]
