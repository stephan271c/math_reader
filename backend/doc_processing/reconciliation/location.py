"""High-precision OCR Markdown location using structural and edge-token evidence."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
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
from doc_processing.extraction.statement_location_contracts import (
    StatementLocationMethod,
)

from .contracts import ReconciliationPolicy
from .source_order import PairedLlmLocationHint, SourceOrderSearchBound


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

CandidateKind = (
    Literal[
        "heading",
        "edge_tokens",
        "exact_tokens",
        "internal_tokens",
    ]
    | StatementLocationMethod
)
OcrLocationEvidenceGrade = Literal["complete", "partial", "weak", "none"]

_MAX_INTERNAL_SEEDS = 64
_MAX_INTERNAL_CANDIDATES = 48
_MAX_INTERNAL_OCCURRENCES_PER_SEED = 128
_MIN_INTERNAL_SOURCE_RECALL = 0.05
_MIN_INTERNAL_ORDERED_SIMILARITY = 0.10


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
    evidence_grade: OcrLocationEvidenceGrade = "none"

    @property
    def geometry_candidate(self) -> ScoredOcrLocation | None:
        """Return evidence safe for geometry, never weak diagnostic evidence."""

        if self.evidence_grade not in {"complete", "partial"}:
            return None
        return self.best


@dataclass(frozen=True, slots=True)
class _Heading:
    start: int
    line_end: int
    body_start: int
    kind: Literal["statement", "section"]
    statement_type: str | None = None
    label: str | None = None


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
    token_positions: dict[str, tuple[int, ...]]

    def heading_range(self, start: int, end: int) -> range:
        return range(
            bisect_left(self.heading_starts, start),
            bisect_left(self.heading_starts, end),
        )

    def preceding_heading(self, offset: int) -> _Heading | None:
        index = bisect_right(self.heading_starts, offset) - 1
        return self.headings[index] if index >= 0 else None

    def enclosing_statement_heading(self, start: int, end: int) -> _Heading | None:
        """Return the statement heading whose bounded body contains this span."""

        index = bisect_right(self.heading_starts, start) - 1
        if index < 0:
            return None
        heading = self.headings[index]
        if (
            heading.kind != "statement"
            or start < heading.body_start
            or end > self.next_heading_starts[index]
        ):
            return None
        return heading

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
    mutable_positions: dict[str, list[int]] = {}
    for token_index, value in enumerate(tokenized.values):
        mutable_positions.setdefault(value, []).append(token_index)
    return OcrLocationIndex(
        markdown_text=markdown_text,
        tokenized=tokenized,
        headings=headings,
        heading_starts=heading_starts,
        next_heading_starts=(*heading_starts[1:], len(markdown_text)),
        token_raw_starts=tuple(token.raw_start for token in tokenized.tokens),
        token_raw_ends=tuple(token.raw_end for token in tokenized.tokens),
        token_positions={
            value: tuple(positions) for value, positions in mutable_positions.items()
        },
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
    if kind == "proof":
        # TeX has already established proof ownership. OCR contributes only a
        # content match, never a heading-derived candidate or boundary.
        return []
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
        # Statement bodies stop at the next indexed structural heading,
        # bounded by the caller's search interval.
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


def _edge_token_candidates(
    source: PreparedStatementContent,
    *,
    start: int,
    end: int,
    kind: Literal["statement", "proof"],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> list[OcrLocationCandidate]:
    tokenized = location_index.tokenized
    range_start, range_end = location_index.token_range_for_raw_bounds(start, end)
    window = tokenized.full_window.slice_absolute(range_start, range_end)
    if not source.tokens or not window.has_tokens:
        return []

    output: list[OcrLocationCandidate] = []
    seen: set[tuple[int, int]] = set()
    source_token_count = len(source.tokens)
    if kind == "statement":
        minimum_ratio = policy.location_min_length_ratio
        maximum_ratio = policy.location_max_length_ratio
    else:
        minimum_ratio = policy.proof_min_length_ratio
        maximum_ratio = policy.proof_max_length_ratio
    for count in policy.edge_ngram_sizes:
        if source_token_count < count:
            continue
        prefix = source.tokens[:count]
        suffix = source.tokens[-count:]
        prefix_matches = window.find_sequence_matches(prefix)
        suffix_matches = window.find_sequence_matches(suffix)
        suffix_ends = tuple(suffix_end for _, suffix_end in suffix_matches)
        minimum_count = minimum_ratio * 0.9 * source_token_count
        maximum_count = maximum_ratio * 1.1 * source_token_count
        for prefix_start, _ in prefix_matches:
            minimum_end = max(prefix_start + 1, ceil(prefix_start + minimum_count))
            maximum_end = floor(prefix_start + maximum_count)
            suffix_start = bisect_left(suffix_ends, minimum_end)
            suffix_stop = bisect_right(suffix_ends, maximum_end)
            for suffix_end in suffix_ends[suffix_start:suffix_stop]:
                candidate_token_count = suffix_end - prefix_start
                length_ratio = candidate_token_count / source_token_count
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
                            if candidate_token_count == source_token_count
                            else "edge_tokens"
                        ),
                    )
                )
                if len(output) >= 96:
                    return output
    return output


def _internal_paragraph_span(
    markdown_text: str,
    *,
    seed_start: int,
    seed_end: int,
    start: int,
    end: int,
    location_index: OcrLocationIndex,
) -> tuple[int, int] | None:
    """Bound an internal token seed to its local OCR paragraph and headings."""

    separator_start = markdown_text.rfind("\n\n", start, seed_start)
    paragraph_start = start if separator_start < 0 else separator_start + 2
    separator_end = markdown_text.find("\n\n", seed_end, end)
    paragraph_end = end if separator_end < 0 else separator_end

    preceding = location_index.preceding_heading(seed_start)
    if (
        preceding is not None
        and preceding.start >= paragraph_start
        and preceding.body_start <= seed_start
    ):
        paragraph_start = max(paragraph_start, preceding.body_start)
    next_heading_index = bisect_right(location_index.heading_starts, seed_start)
    if next_heading_index < len(location_index.heading_starts):
        paragraph_end = min(
            paragraph_end, location_index.heading_starts[next_heading_index]
        )

    trimmed = trim_text_span(markdown_text, paragraph_start, paragraph_end)
    if trimmed is None:
        return None
    span = trimmed[0]
    if not (span.start <= seed_start < seed_end <= span.end):
        return None
    if location_index.crosses_heading(span.start, span.end):
        return None
    return span.start, span.end


def _internal_fragment_candidates(
    markdown_text: str,
    source: PreparedStatementContent,
    *,
    start: int,
    end: int,
    kind: Literal["statement", "proof"],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> list[OcrLocationCandidate]:
    """Find bounded OCR paragraphs from distinctive internal TeX token seeds."""

    if kind != "statement" or not source.tokens:
        return []
    range_start, range_end = location_index.token_range_for_raw_bounds(start, end)
    if range_start >= range_end:
        return []

    seed_specs: list[tuple[int, int, int]] = []
    for size in policy.edge_ngram_sizes:
        if size > len(source.tokens):
            continue
        for source_start in range(len(source.tokens) - size + 1):
            positions = location_index.token_positions.get(
                source.tokens[source_start], ()
            )
            bounded_occurrences = bisect_left(positions, range_end) - bisect_left(
                positions, range_start
            )
            if bounded_occurrences:
                seed_specs.append((bounded_occurrences, -size, source_start))
    seed_specs.sort()

    token_values = location_index.tokenized.values
    tokens = location_index.tokenized.tokens
    candidates_by_paragraph: dict[tuple[int, int], OcrLocationCandidate] = {}
    score_cache: dict[tuple[int, int], ContentMatchScores] = {}

    def score_span(span: tuple[int, int]) -> ContentMatchScores:
        cached = score_cache.get(span)
        if cached is not None:
            return cached
        scored = score_content(
            source,
            PreparedStatementContent.from_text(markdown_text[span[0] : span[1]]),
        )
        score_cache[span] = scored
        return scored

    for _, negative_size, source_start in seed_specs[:_MAX_INTERNAL_SEEDS]:
        size = -negative_size
        needle = source.tokens[source_start : source_start + size]
        positions = location_index.token_positions.get(needle[0], ())
        position_start = bisect_left(positions, range_start)
        position_end = bisect_left(positions, range_end)
        occurrence_count = position_end - position_start
        if occurrence_count <= _MAX_INTERNAL_OCCURRENCES_PER_SEED:
            bounded_positions = positions[position_start:position_end]
        else:
            bounded_positions = tuple(
                positions[
                    position_start
                    + floor(
                        sample_index
                        * (occurrence_count - 1)
                        / (_MAX_INTERNAL_OCCURRENCES_PER_SEED - 1)
                    )
                ]
                for sample_index in range(_MAX_INTERNAL_OCCURRENCES_PER_SEED)
            )
        for token_start in bounded_positions:
            token_end = token_start + size
            if token_end > range_end or token_values[token_start:token_end] != needle:
                continue

            source_left = source_start
            token_left = token_start
            while (
                source_left > 0
                and token_left > range_start
                and source.tokens[source_left - 1] == token_values[token_left - 1]
            ):
                source_left -= 1
                token_left -= 1
            source_right = source_start + size
            token_right = token_end
            while (
                source_right < len(source.tokens)
                and token_right < range_end
                and source.tokens[source_right] == token_values[token_right]
            ):
                source_right += 1
                token_right += 1

            seed_raw_start = tokens[token_left].raw_start
            seed_raw_end = tokens[token_right - 1].raw_end
            paragraph_span = _internal_paragraph_span(
                markdown_text,
                seed_start=seed_raw_start,
                seed_end=seed_raw_end,
                start=start,
                end=end,
                location_index=location_index,
            )
            if paragraph_span is None:
                continue
            exact_span = (seed_raw_start, seed_raw_end)
            paragraph_score = score_span(paragraph_span)
            exact_score = score_span(exact_span)
            chosen_span = max(
                (paragraph_span, exact_span),
                key=lambda span: (
                    paragraph_score.ordered_similarity
                    if span == paragraph_span
                    else exact_score.ordered_similarity,
                    paragraph_score.multiset_recall
                    if span == paragraph_span
                    else exact_score.multiset_recall,
                    -(span[1] - span[0]),
                ),
            )
            candidate = OcrLocationCandidate(
                start=chosen_span[0],
                end=chosen_span[1],
                method="internal_tokens",
            )
            existing = candidates_by_paragraph.get(paragraph_span)
            if existing is None:
                candidates_by_paragraph[paragraph_span] = candidate
            else:
                existing_scores = score_span((existing.start, existing.end))
                chosen_scores = score_span((candidate.start, candidate.end))
                if (
                    chosen_scores.ordered_similarity,
                    chosen_scores.multiset_recall,
                    -candidate.start,
                    -candidate.end,
                ) > (
                    existing_scores.ordered_similarity,
                    existing_scores.multiset_recall,
                    -existing.start,
                    -existing.end,
                ):
                    candidates_by_paragraph[paragraph_span] = candidate
            if len(candidates_by_paragraph) >= _MAX_INTERNAL_CANDIDATES:
                return list(candidates_by_paragraph.values())
    return list(candidates_by_paragraph.values())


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
    search_bound: SourceOrderSearchBound | None = None,
    location_hint: PairedLlmLocationHint | None = None,
    allowed_intervals: Sequence[tuple[int, int]] | None = None,
) -> OcrLocationDecision:
    """Locate and grade the best OCR slice inside a bounded raw interval."""

    selected_policy = policy or ReconciliationPolicy()
    if location_index is None:
        location_index = build_ocr_location_index(markdown_text)
    elif (
        location_index.markdown_text is not markdown_text
        and location_index.markdown_text != markdown_text
    ):
        raise ValueError("OCR location index belongs to a different Markdown document")
    if search_bound is not None:
        if start != 0 or end is not None or allowed_intervals is not None:
            raise ValueError("typed search bounds cannot be mixed with raw offsets")
        start = search_bound.lower_markdown_bound
        end = search_bound.upper_markdown_bound
    if location_hint is not None:
        if kind != "statement":
            raise ValueError("paired LLM hints apply only to statement searches")
        if (
            search_bound is not None
            and location_hint.subject_id != search_bound.subject_id
        ):
            raise ValueError("paired LLM hint and search bound name different subjects")
        if location_hint.relationship == "llm_contains_tex":
            start = max(start, location_hint.markdown_start)
            end = min(
                len(markdown_text) if end is None else end,
                location_hint.markdown_end,
            )
    end = len(markdown_text) if end is None else min(len(markdown_text), max(0, end))
    start = min(end, max(0, start))
    intervals = (
        tuple(
            (max(start, interval_start), min(end, interval_end))
            for interval_start, interval_end in allowed_intervals
            if max(start, interval_start) < min(end, interval_end)
        )
        if allowed_intervals is not None
        else ((start, end),)
    )
    source = PreparedStatementContent.from_text(source_text)
    if not source.tokens:
        return OcrLocationDecision(None, None, None, None, "empty_normalized_source")

    candidates: list[OcrLocationCandidate] = []
    for interval_start, interval_end in intervals:
        candidates.extend(
            structured_location_candidates(
                markdown_text,
                start=interval_start,
                end=interval_end,
                kind=kind,
                canonical_type=canonical_type,
                display_number=display_number,
                location_index=location_index,
            )
        )
        candidates.extend(
            _edge_token_candidates(
                source,
                start=interval_start,
                end=interval_end,
                kind=kind,
                policy=selected_policy,
                location_index=location_index,
            )
        )
        candidates.extend(
            _internal_fragment_candidates(
                markdown_text,
                source,
                start=interval_start,
                end=interval_end,
                kind=kind,
                policy=selected_policy,
                location_index=location_index,
            )
        )
    if search_bound is not None:
        candidates = [
            candidate
            for candidate in candidates
            if search_bound.preserves_trustworthy_order(
                candidate.start,
                candidate.end,
            )
        ]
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

    def hint_rank(item: ScoredOcrLocation) -> int:
        if location_hint is None:
            return 0
        candidate = item.candidate
        if (
            location_hint.markdown_start <= candidate.start
            and candidate.end <= location_hint.markdown_end
        ):
            return 0
        if (
            candidate.start < location_hint.markdown_end
            and location_hint.markdown_start < candidate.end
        ):
            return 1
        return 2

    scored.sort(
        key=lambda item: (
            -item.scores.ordered_similarity,
            hint_rank(item),
            0 if item.candidate.method == "heading" else 1,
            item.candidate.start,
            item.candidate.end,
        )
    )
    best = scored[0] if scored else None
    if best is None:
        return OcrLocationDecision(
            None, None, None, None, "no_boundary_candidate", "none"
        )
    runner_up = next(
        (
            item
            for item in scored[1:]
            if hint_rank(item) == hint_rank(best)
            and (
                item.candidate.end <= best.candidate.start
                or item.candidate.start >= best.candidate.end
            )
        ),
        None,
    )

    gate = (
        selected_policy.statement_location_gate
        if kind == "statement"
        else selected_policy.proof_gate
    )
    if not gate.accepts(best.scores):
        margin = (
            best.scores.ordered_similarity - runner_up.scores.ordered_similarity
            if runner_up is not None
            else 1.0
        )
        complete_partial_gate = selected_policy.approximate_statement_gate.accepts(
            best.scores
        )
        exact_internal_anchor = (
            best.candidate.method == "internal_tokens"
            and best.scores.overlap_count
            >= selected_policy.approximate_statement_gate.min_overlap
            and best.scores.multiset_precision >= 0.90
            and best.scores.multiset_recall >= _MIN_INTERNAL_SOURCE_RECALL
            and best.scores.ordered_similarity >= _MIN_INTERNAL_ORDERED_SIMILARITY
        )
        partial = (
            kind == "statement"
            and (complete_partial_gate or exact_internal_anchor)
            and margin >= selected_policy.approximate_location_min_margin
        )
        return OcrLocationDecision(
            None,
            best,
            runner_up,
            margin,
            "completeness_gate",
            "partial" if partial else "weak",
        )

    margin = (
        best.scores.ordered_similarity - runner_up.scores.ordered_similarity
        if runner_up is not None
        else 1.0
    )
    if runner_up is not None and margin == 0:
        return OcrLocationDecision(
            None, best, runner_up, margin, "ambiguous_tie", "weak"
        )
    return OcrLocationDecision(best, best, runner_up, margin, "accepted", "complete")


__all__ = [
    "OcrLocationCandidate",
    "OcrLocationDecision",
    "OcrLocationEvidenceGrade",
    "OcrLocationIndex",
    "ScoredOcrLocation",
    "build_ocr_location_index",
    "locate_ocr_content",
]
