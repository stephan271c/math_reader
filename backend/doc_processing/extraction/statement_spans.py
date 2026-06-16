from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from doc_processing.layout.document_layout import DocumentLayoutContext
from doc_processing.layout.geometry import line_regions_within_page_ratio
from doc_processing.layout.pdf_line_index import normalize_geometry_match_text
from doc_processing.matching.tokens import (
    find_token_sequence_matches,
    normalize_tokens_with_spans,
    token_values,
)

from .extraction_runner import ExtractionPart
from .statement_offsets import find_text_span, find_text_span_match

_PARTIAL_STATEMENT_TOKEN_COVERAGE = 0.70
_FUZZY_FULL_SPAN_TOKEN_COVERAGE = 0.82
_FUZZY_FULL_SPAN_LENGTH_RATIO = 0.70
_MIN_FUZZY_FULL_SPAN_TOKENS = 8
_SUFFIX_ANCHOR_TOKEN_COUNTS = (16, 12, 8)
_MAX_STATEMENT_INFILL_PAGE_RATIO = 0.50

StatementSpanValidation = Literal[
    "exact",
    "compact_whitespace",
    "fuzzy",
    "prefix_only",
    "invalid",
    "unlocated",
]


@dataclass(slots=True, frozen=True)
class _NextStatementBoundary:
    has_later_statement: bool
    start: int | None


@dataclass(slots=True, frozen=True)
class LocatedSpan:
    source_span: tuple[int, int] | None
    document_span: tuple[int, int] | None
    is_prefix_fallback: bool = False
    suppress_region_fallback: bool = False


class ExtractionSpanMismatchError(ValueError):
    """Raised when part-scoped extracted text resolves outside its source chunk."""


def _offset_dict(span: tuple[int, int] | None) -> dict[str, int | None]:
    if span is None:
        return {"start": None, "end": None}
    return {"start": span[0], "end": span[1]}


def _optional_offset_dict(span: tuple[int, int] | None) -> dict[str, int] | None:
    if span is None:
        return None
    return {"start": span[0], "end": span[1]}


def _locate_text_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    text: str,
    text_kind: str,
    source_start_at: int = 0,
    document_start_at: int = 0,
) -> LocatedSpan:
    if not text.strip():
        return LocatedSpan(source_span=None, document_span=None)

    source_match = (
        find_text_span_match(
            extraction_part.source_text,
            text,
            start_at=source_start_at,
        )
        if extraction_part is not None
        else None
    )
    if extraction_part is not None and source_match is not None:
        source_span = source_match.span
        return LocatedSpan(
            source_span=source_span,
            document_span=(
                extraction_part.source_start + source_span[0],
                extraction_part.source_start + source_span[1],
            ),
            is_prefix_fallback=source_match.is_prefix_fallback,
        )

    if extraction_part is not None:
        document_match = (
            find_text_span_match(document_markdown, text, start_at=0)
            if document_markdown
            else None
        )
        if document_match is not None:
            preview = " ".join(text.strip().split())[:120]
            raise ExtractionSpanMismatchError(
                f"Extraction part {extraction_part.part_name} "
                f"({extraction_part.source_chunk_id}) {text_kind} text was not "
                "found in its source chunk but appears in the document at "
                f"{document_match.span}; preview={preview!r}"
            )
        return LocatedSpan(
            source_span=None,
            document_span=None,
            suppress_region_fallback=True,
        )

    document_match = (
        find_text_span_match(document_markdown, text, start_at=document_start_at)
        if document_markdown
        else None
    )
    document_span = document_match.span if document_match is not None else None
    return LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, document_span),
        document_span=document_span,
        is_prefix_fallback=(
            document_match.is_prefix_fallback if document_match is not None else False
        ),
    )


def _source_span_from_document_span(
    extraction_part: ExtractionPart | None,
    document_span: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if extraction_part is None or document_span is None:
        return None
    start, end = document_span
    if extraction_part.source_start <= start <= end <= extraction_part.source_end:
        return start - extraction_part.source_start, end - extraction_part.source_start
    return None


def _located_span_from_document_span(
    extraction_part: ExtractionPart | None,
    document_span: tuple[int, int] | None,
) -> LocatedSpan:
    return LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, document_span),
        document_span=document_span,
    )


def _normalized_token_values(text: str) -> list[str]:
    return token_values(
        normalize_tokens_with_spans(text, normalize_geometry_match_text)
    )


def _compact_whitespace(text: str) -> str:
    return " ".join(text.split())


def _token_match_coverage(
    statement_tokens: list[str],
    document_tokens: list[str],
) -> float:
    if not statement_tokens or not document_tokens:
        return 0.0

    matcher = SequenceMatcher(None, statement_tokens, document_tokens, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(statement_tokens)


def _is_guarded_fuzzy_full_span(
    *,
    statement_text: str,
    document_slice: str,
) -> bool:
    statement_tokens = _normalized_token_values(statement_text)
    document_tokens = _normalized_token_values(document_slice)
    longer = max(len(statement_tokens), len(document_tokens))
    shorter = min(len(statement_tokens), len(document_tokens))
    if longer < _MIN_FUZZY_FULL_SPAN_TOKENS or shorter == 0:
        return False

    length_ratio = shorter / longer
    if length_ratio < _FUZZY_FULL_SPAN_LENGTH_RATIO:
        return False

    coverage = _token_match_coverage(statement_tokens, document_tokens)
    return coverage >= _FUZZY_FULL_SPAN_TOKEN_COVERAGE


def validate_statement_span(
    *,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
) -> StatementSpanValidation:
    document_span = statement_span.document_span
    if document_span is None:
        return "unlocated"

    start, end = document_span
    if not (0 <= start < end <= len(document_markdown)):
        return "invalid"

    document_slice = document_markdown[start:end]
    if statement_text == document_slice:
        return "exact"
    if _compact_whitespace(statement_text) == _compact_whitespace(document_slice):
        return "compact_whitespace"
    if _is_guarded_fuzzy_full_span(
        statement_text=statement_text,
        document_slice=document_slice,
    ):
        return "fuzzy"
    if statement_span.is_prefix_fallback:
        return "prefix_only"
    return "invalid"


def statement_span_has_canonical_offsets(
    validation: StatementSpanValidation,
) -> bool:
    return validation in {"exact", "compact_whitespace", "fuzzy"}


def _is_partial_statement_span(
    *,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
) -> bool:
    document_span = statement_span.document_span
    if document_span is None:
        return False

    start, end = document_span
    if not (0 <= start < end <= len(document_markdown)):
        return False

    if statement_span.is_prefix_fallback:
        return True

    statement_tokens = _normalized_token_values(statement_text)
    if not statement_tokens:
        return False

    matched_tokens = _normalized_token_values(document_markdown[start:end])
    coverage = len(matched_tokens) / len(statement_tokens)
    return coverage < _PARTIAL_STATEMENT_TOKEN_COVERAGE


def _overlapped_suffix_search_start(
    *,
    document_markdown: str,
    span_start: int,
    span_end: int,
) -> int:
    if span_start >= span_end:
        return span_end

    matched_tokens = normalize_tokens_with_spans(
        document_markdown[span_start:span_end],
        normalize_geometry_match_text,
    )
    overlap_count = max(_SUFFIX_ANCHOR_TOKEN_COUNTS) - 1
    if not matched_tokens or len(matched_tokens) <= overlap_count:
        return span_start

    return span_start + matched_tokens[-overlap_count].raw_start


def _suffix_anchor_span(
    *,
    document_markdown: str,
    statement_text: str,
    search_start: int,
    search_end: int,
    min_anchor_end: int,
) -> tuple[int, int] | None:
    if search_start >= search_end:
        return None

    statement_tokens = normalize_tokens_with_spans(
        statement_text,
        normalize_geometry_match_text,
    )
    statement_values = token_values(statement_tokens)
    if len(statement_values) < min(_SUFFIX_ANCHOR_TOKEN_COUNTS):
        return None

    haystack = document_markdown[search_start:search_end]
    haystack_tokens = normalize_tokens_with_spans(
        haystack,
        normalize_geometry_match_text,
    )
    haystack_values = token_values(haystack_tokens)
    if not haystack_values:
        return None

    for count in _SUFFIX_ANCHOR_TOKEN_COUNTS:
        if len(statement_values) < count:
            continue
        suffix = statement_values[-count:]
        matches = find_token_sequence_matches(haystack_values, suffix)
        if not matches:
            continue
        for token_start, token_end in matches:
            anchor_end = search_start + haystack_tokens[token_end - 1].raw_end
            if anchor_end <= min_anchor_end:
                continue
            return (
                search_start + haystack_tokens[token_start].raw_start,
                anchor_end,
            )

    return None


def locate_statement_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    statement_text: str,
) -> LocatedSpan:
    return _locate_text_span(
        extraction_part=extraction_part,
        document_markdown=document_markdown,
        text=statement_text,
        text_kind="statement",
    )


def next_statement_boundary_after(
    *,
    statements: list[dict],
    current_index: int,
    document_markdown: str,
    start_at: int | None,
) -> _NextStatementBoundary:
    if start_at is None:
        return _NextStatementBoundary(has_later_statement=False, start=None)

    for candidate in statements[current_index + 1 :]:
        candidate_text = candidate.get("statement")
        if not isinstance(candidate_text, str) or not candidate_text.strip():
            continue
        candidate_span = find_text_span(
            document_markdown,
            candidate_text,
            start_at=start_at,
        )
        if candidate_span is None:
            return _NextStatementBoundary(has_later_statement=True, start=None)
        candidate_start, _candidate_end = candidate_span
        if candidate_start < start_at:
            return _NextStatementBoundary(has_later_statement=True, start=None)
        return _NextStatementBoundary(
            has_later_statement=True,
            start=candidate_start,
        )

    return _NextStatementBoundary(has_later_statement=False, start=None)


def recover_partial_statement_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
    proof_span: LocatedSpan,
    next_statement_boundary: _NextStatementBoundary,
    layout_context: DocumentLayoutContext,
) -> LocatedSpan:
    document_span = statement_span.document_span
    if not _is_partial_statement_span(
        document_markdown=document_markdown,
        statement_text=statement_text,
        statement_span=statement_span,
    ):
        return statement_span

    assert document_span is not None
    start, end = document_span
    proof_start = (
        proof_span.document_span[0] if proof_span.document_span is not None else None
    )
    if (
        next_statement_boundary.has_later_statement
        and next_statement_boundary.start is None
    ):
        return statement_span

    search_boundaries: list[int] = []
    if extraction_part is not None:
        search_boundaries.append(extraction_part.source_end)
    if proof_start is not None:
        search_boundaries.append(proof_start)
    if next_statement_boundary.start is not None:
        search_boundaries.append(next_statement_boundary.start)
    search_end = min(search_boundaries) if search_boundaries else len(document_markdown)
    if end >= search_end:
        return statement_span

    search_start = _overlapped_suffix_search_start(
        document_markdown=document_markdown,
        span_start=start,
        span_end=end,
    )
    anchor_span = _suffix_anchor_span(
        document_markdown=document_markdown,
        statement_text=statement_text,
        search_start=search_start,
        search_end=search_end,
        min_anchor_end=end,
    )
    if anchor_span is None:
        return statement_span

    _anchor_start, anchor_end = anchor_span
    if proof_start is not None and anchor_end > proof_start:
        return statement_span
    if (
        next_statement_boundary.start is not None
        and anchor_end > next_statement_boundary.start
    ):
        return statement_span
    if anchor_end <= end:
        return statement_span

    candidate_span = (start, anchor_end)
    if (
        extraction_part is not None
        and _source_span_from_document_span(extraction_part, candidate_span) is None
    ):
        return statement_span

    candidate_line_regions = layout_context.region_resolver.line_regions_for_span(
        start,
        anchor_end,
        fallback_text=document_markdown[start:anchor_end],
    )
    if not line_regions_within_page_ratio(
        pdf_line_index=layout_context.region_resolver.pdf_line_index,
        line_regions=candidate_line_regions,
        max_page_ratio=_MAX_STATEMENT_INFILL_PAGE_RATIO,
    ):
        return statement_span

    return _located_span_from_document_span(extraction_part, candidate_span)


def locate_proof_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    proof_text: str,
    statement_span: LocatedSpan,
) -> LocatedSpan:
    return _locate_text_span(
        extraction_part=extraction_part,
        document_markdown=document_markdown,
        text=proof_text,
        text_kind="proof",
        source_start_at=(
            statement_span.source_span[1]
            if statement_span.source_span is not None
            else 0
        ),
        document_start_at=(
            statement_span.document_span[1]
            if statement_span.document_span is not None
            else 0
        ),
    )
