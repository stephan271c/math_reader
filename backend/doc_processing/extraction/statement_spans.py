"""Locate canonical statement and proof offsets in OCR markdown.

Chunk-local spans are resolved first, then translated to zero-based half-open
document offsets. Region enrichment only consumes spans accepted by
statement-span validation; partial and prefix matches are recovery anchors, not
canonical locations until suffix recovery and validation accept them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.layout.geometry import line_regions_within_page_ratio
from doc_processing.layout.pdf_line_index import normalize_geometry_match_text
from doc_processing.matching.tokens import (
    find_token_sequence_matches,
    normalize_tokens_with_spans,
    token_values,
)
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)

from .extraction_runner import ExtractionPart
from .statement_offsets import (
    find_statement_recovery_span,
    find_statement_recovery_span_match,
)

_PARTIAL_STATEMENT_TOKEN_COVERAGE = 0.70
_SUFFIX_ANCHOR_TOKEN_COUNTS = (16, 12, 8)
_SUFFIX_ANCHOR_MIN_END_RATIO = 0.75
_SUFFIX_ANCHOR_MAX_END_RATIO = 1.30
_SUFFIX_ANCHOR_SEARCH_SLACK = 240
_TOLERANT_SUFFIX_MIN_TOKEN_RECALL = 0.85
_TOLERANT_SUFFIX_MIN_TOKEN_PRECISION = 0.85
_TOLERANT_SUFFIX_MIN_CHAR_SIMILARITY = 0.90
_TOLERANT_SUFFIX_MIN_LEN_RATIO = 0.75
_TOLERANT_SUFFIX_MAX_LEN_RATIO = 1.35
_TOLERANT_SUFFIX_MIN_WINDOW_FACTOR = 0.75
_TOLERANT_SUFFIX_MAX_WINDOW_FACTOR = 1.50
_MAX_TOLERANT_SUFFIX_CANDIDATES = 20000
_MAX_STATEMENT_INFILL_PAGE_RATIO = 0.50


@dataclass(slots=True, frozen=True)
class _NextStatementBoundary:
    has_later_statement: bool
    start: int | None


@dataclass(slots=True, frozen=True)
class NextStatementBoundaryIndex:
    """One reverse-pass index over final statement location boundaries."""

    boundaries: tuple[_NextStatementBoundary, ...]

    def after(
        self, current_index: int, *, start_at: int | None
    ) -> _NextStatementBoundary:
        if start_at is None:
            return _NextStatementBoundary(has_later_statement=False, start=None)
        boundary = self.boundaries[current_index]
        if boundary.start is not None and boundary.start < start_at:
            return _NextStatementBoundary(has_later_statement=True, start=None)
        return boundary


@dataclass(slots=True, frozen=True)
class LocatedSpan:
    """Source-chunk and document spans for one extracted text fragment."""

    source_span: tuple[int, int] | None
    document_span: tuple[int, int] | None
    is_prefix_fallback: bool = False
    suppress_region_fallback: bool = False


@dataclass(slots=True, frozen=True)
class _SuffixRecoveryWindow:
    search_start: int
    search_end: int
    expected_end: int
    min_plausible_end: int
    max_plausible_end: int


@dataclass(slots=True, frozen=True)
class _SuffixAnchorCandidate:
    span: tuple[int, int]
    suffix_token_count: int
    token_precision: float
    token_recall: float
    char_similarity: float
    len_ratio: float
    end_distance: int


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
    """Resolve text within its extraction chunk before falling back to document search."""

    if not text.strip():
        return LocatedSpan(source_span=None, document_span=None)

    source_match = (
        find_statement_recovery_span_match(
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
            find_statement_recovery_span_match(document_markdown, text, start_at=0)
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
        find_statement_recovery_span_match(
            document_markdown,
            text,
            start_at=document_start_at,
        )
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


def _normalized_token_values(text: str) -> list[str]:
    return token_values(
        normalize_tokens_with_spans(text, normalize_geometry_match_text)
    )


def _compact_whitespace(text: str) -> str:
    return " ".join(text.split())


def _compact_suffix_similarity_text(text: str) -> str:
    return "".join(_compact_whitespace(normalize_geometry_match_text(text)).split())


def validate_statement_span(
    *,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
) -> StatementSpanValidation:
    document_span = statement_span.document_span
    start = document_span[0] if document_span is not None else None
    end = document_span[1] if document_span is not None else None
    return classify_statement_span_offsets(
        document_markdown=document_markdown,
        statement_text=statement_text,
        start=start,
        end=end,
    )


def statement_span_has_canonical_offsets(
    validation: StatementSpanValidation,
) -> bool:
    return validation.accepted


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


def statement_span_needs_recovery(
    *,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
) -> bool:
    return _is_partial_statement_span(
        document_markdown=document_markdown,
        statement_text=statement_text,
        statement_span=statement_span,
    )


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


def _exact_suffix_anchor_candidates(
    *,
    document_markdown: str,
    statement_text: str,
    search_start: int,
    search_end: int,
    min_anchor_end: int,
    expected_end: int,
) -> list[_SuffixAnchorCandidate]:
    if search_start >= search_end:
        return []

    statement_tokens = normalize_tokens_with_spans(
        statement_text,
        normalize_geometry_match_text,
    )
    statement_values = token_values(statement_tokens)
    if len(statement_values) < min(_SUFFIX_ANCHOR_TOKEN_COUNTS):
        return []

    haystack = document_markdown[search_start:search_end]
    haystack_tokens = normalize_tokens_with_spans(
        haystack,
        normalize_geometry_match_text,
    )
    haystack_values = token_values(haystack_tokens)
    if not haystack_values:
        return []

    candidates: list[_SuffixAnchorCandidate] = []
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
            candidates.append(
                _SuffixAnchorCandidate(
                    span=(
                        search_start + haystack_tokens[token_start].raw_start,
                        anchor_end,
                    ),
                    suffix_token_count=count,
                    token_precision=1.0,
                    token_recall=1.0,
                    char_similarity=1.0,
                    len_ratio=1.0,
                    end_distance=abs(anchor_end - expected_end),
                )
            )

    return _ordered_suffix_anchor_candidates(candidates)


def _token_overlap_scores(
    candidate_values: list[str],
    suffix_values: list[str],
) -> tuple[float, float]:
    if not candidate_values or not suffix_values:
        return 0.0, 0.0

    candidate_counts = Counter(candidate_values)
    suffix_counts = Counter(suffix_values)
    overlap = sum((candidate_counts & suffix_counts).values())
    return overlap / len(candidate_values), overlap / len(suffix_values)


def _tolerant_suffix_window_sizes(suffix_token_count: int) -> range:
    min_count = max(
        1,
        int(suffix_token_count * _TOLERANT_SUFFIX_MIN_WINDOW_FACTOR),
    )
    max_count = max(
        min_count,
        int(suffix_token_count * _TOLERANT_SUFFIX_MAX_WINDOW_FACTOR),
    )
    return range(min_count, max_count + 1)


def _tolerant_suffix_anchor_candidates(
    *,
    document_markdown: str,
    statement_text: str,
    search_start: int,
    search_end: int,
    min_anchor_end: int,
    expected_end: int,
) -> list[_SuffixAnchorCandidate]:
    if search_start >= search_end:
        return []

    statement_tokens = normalize_tokens_with_spans(
        statement_text,
        normalize_geometry_match_text,
    )
    statement_values = token_values(statement_tokens)
    if len(statement_values) < min(_SUFFIX_ANCHOR_TOKEN_COUNTS):
        return []

    haystack = document_markdown[search_start:search_end]
    haystack_tokens = normalize_tokens_with_spans(
        haystack,
        normalize_geometry_match_text,
    )
    haystack_values = token_values(haystack_tokens)
    if not haystack_values:
        return []

    candidates: list[_SuffixAnchorCandidate] = []
    candidate_count = 0
    for suffix_token_count in _SUFFIX_ANCHOR_TOKEN_COUNTS:
        if len(statement_values) < suffix_token_count:
            continue

        suffix_tokens = statement_tokens[-suffix_token_count:]
        suffix_values = statement_values[-suffix_token_count:]
        suffix_text = statement_text[
            suffix_tokens[0].raw_start : suffix_tokens[-1].raw_end
        ]
        suffix_compact = _compact_suffix_similarity_text(suffix_text)
        if not suffix_compact:
            continue

        for window_size in _tolerant_suffix_window_sizes(suffix_token_count):
            if window_size > len(haystack_values):
                continue
            for token_start in range(0, len(haystack_values) - window_size + 1):
                token_end = token_start + window_size
                anchor_end = search_start + haystack_tokens[token_end - 1].raw_end
                if anchor_end <= min_anchor_end:
                    continue
                candidate_count += 1
                if candidate_count > _MAX_TOLERANT_SUFFIX_CANDIDATES:
                    break

                candidate_values = haystack_values[token_start:token_end]
                token_precision, token_recall = _token_overlap_scores(
                    candidate_values,
                    suffix_values,
                )
                if (
                    token_precision < _TOLERANT_SUFFIX_MIN_TOKEN_PRECISION
                    or token_recall < _TOLERANT_SUFFIX_MIN_TOKEN_RECALL
                ):
                    continue

                candidate_text = haystack[
                    haystack_tokens[token_start].raw_start : haystack_tokens[
                        token_end - 1
                    ].raw_end
                ]
                candidate_compact = _compact_suffix_similarity_text(candidate_text)
                len_ratio = (
                    len(candidate_compact) / len(suffix_compact)
                    if suffix_compact
                    else 0.0
                )
                if not (
                    _TOLERANT_SUFFIX_MIN_LEN_RATIO
                    <= len_ratio
                    <= _TOLERANT_SUFFIX_MAX_LEN_RATIO
                ):
                    continue

                char_similarity = SequenceMatcher(
                    None,
                    candidate_compact,
                    suffix_compact,
                ).ratio()
                if char_similarity < _TOLERANT_SUFFIX_MIN_CHAR_SIMILARITY:
                    continue

                candidates.append(
                    _SuffixAnchorCandidate(
                        span=(
                            search_start + haystack_tokens[token_start].raw_start,
                            anchor_end,
                        ),
                        suffix_token_count=suffix_token_count,
                        token_precision=token_precision,
                        token_recall=token_recall,
                        char_similarity=char_similarity,
                        len_ratio=len_ratio,
                        end_distance=abs(anchor_end - expected_end),
                    )
                )
            if candidate_count > _MAX_TOLERANT_SUFFIX_CANDIDATES:
                break
        if candidate_count > _MAX_TOLERANT_SUFFIX_CANDIDATES:
            break

    return _ordered_suffix_anchor_candidates(candidates)


def _suffix_anchor_candidate_key(
    candidate: _SuffixAnchorCandidate,
) -> tuple[int, float, float, float, float, float, int, int, int]:
    return (
        candidate.suffix_token_count,
        min(candidate.token_precision, candidate.token_recall),
        candidate.token_precision,
        candidate.token_recall,
        candidate.char_similarity,
        1.0 - abs(1.0 - candidate.len_ratio),
        -candidate.end_distance,
        -candidate.span[1],
        -candidate.span[0],
    )


def _ordered_suffix_anchor_candidates(
    candidates: list[_SuffixAnchorCandidate],
) -> list[_SuffixAnchorCandidate]:
    return sorted(candidates, key=_suffix_anchor_candidate_key, reverse=True)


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


def build_next_statement_boundary_index(
    *,
    statements: Sequence[Mapping[str, object]],
    statement_spans: Sequence[LocatedSpan],
) -> NextStatementBoundaryIndex:
    if len(statements) != len(statement_spans):
        raise ValueError("statement boundary inputs must have equal lengths")
    boundaries = [
        _NextStatementBoundary(has_later_statement=False, start=None)
        for _ in statements
    ]
    next_boundary = _NextStatementBoundary(
        has_later_statement=False,
        start=None,
    )
    for index in range(len(statements) - 1, -1, -1):
        boundaries[index] = next_boundary
        candidate_text = statements[index].get("statement")
        if not isinstance(candidate_text, str) or not candidate_text.strip():
            continue
        candidate_span = statement_spans[index].document_span
        next_boundary = _NextStatementBoundary(
            has_later_statement=True,
            start=candidate_span[0] if candidate_span is not None else None,
        )
    return NextStatementBoundaryIndex(tuple(boundaries))


def next_statement_boundary_after(
    *,
    statements: Sequence[Mapping[str, object]],
    current_index: int,
    document_markdown: str,
    start_at: int | None,
    boundary_index: NextStatementBoundaryIndex | None = None,
) -> _NextStatementBoundary:
    if boundary_index is not None:
        return boundary_index.after(current_index, start_at=start_at)
    if start_at is None:
        return _NextStatementBoundary(has_later_statement=False, start=None)

    for candidate in statements[current_index + 1 :]:
        candidate_text = candidate.get("statement")
        if not isinstance(candidate_text, str) or not candidate_text.strip():
            continue
        candidate_span = find_statement_recovery_span(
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


def _partial_statement_recovery_window(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    statement_text: str,
    start: int,
    end: int,
    proof_start: int | None,
    next_statement_boundary: _NextStatementBoundary,
) -> _SuffixRecoveryWindow | None:
    search_boundaries: list[int] = []
    if extraction_part is not None:
        search_boundaries.append(extraction_part.source_end)
    if proof_start is not None:
        search_boundaries.append(proof_start)
    if next_statement_boundary.start is not None:
        search_boundaries.append(next_statement_boundary.start)
    hard_search_end = (
        min(search_boundaries) if search_boundaries else len(document_markdown)
    )
    if end >= hard_search_end:
        return None

    overlapped_search_start = _overlapped_suffix_search_start(
        document_markdown=document_markdown,
        span_start=start,
        span_end=end,
    )
    expected_len = len(_compact_whitespace(statement_text))
    expected_end = start + expected_len
    min_plausible_end = start + int(expected_len * _SUFFIX_ANCHOR_MIN_END_RATIO)
    max_plausible_end = start + int(expected_len * _SUFFIX_ANCHOR_MAX_END_RATIO)
    search_start = max(
        0,
        overlapped_search_start,
        min_plausible_end - _SUFFIX_ANCHOR_SEARCH_SLACK,
    )
    search_end = min(
        len(document_markdown),
        hard_search_end,
        max_plausible_end + _SUFFIX_ANCHOR_SEARCH_SLACK,
    )
    if search_start >= search_end:
        return None

    return _SuffixRecoveryWindow(
        search_start=search_start,
        search_end=search_end,
        expected_end=expected_end,
        min_plausible_end=min_plausible_end,
        max_plausible_end=max_plausible_end,
    )


def recover_partial_statement_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
    proof_span: LocatedSpan,
    next_statement_boundary: _NextStatementBoundary,
    layout_context: PdfBackedDocumentLayoutContext,
) -> LocatedSpan:
    """Extend a prefix statement match to a validated canonical statement span."""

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

    recovery_window = _partial_statement_recovery_window(
        extraction_part=extraction_part,
        document_markdown=document_markdown,
        statement_text=statement_text,
        start=start,
        end=end,
        proof_start=proof_start,
        next_statement_boundary=next_statement_boundary,
    )
    if recovery_window is None:
        return statement_span

    def accept_first(candidates: list[_SuffixAnchorCandidate]) -> LocatedSpan | None:
        for candidate in candidates:
            recovered_span = _accepted_recovered_statement_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                statement_text=statement_text,
                start=start,
                end=end,
                anchor_end=candidate.span[1],
                proof_start=proof_start,
                next_statement_boundary=next_statement_boundary,
                layout_context=layout_context,
            )
            if recovered_span is not None:
                return recovered_span

        return None

    exact_candidates = _exact_suffix_anchor_candidates(
        document_markdown=document_markdown,
        statement_text=statement_text,
        search_start=recovery_window.search_start,
        search_end=recovery_window.search_end,
        min_anchor_end=end,
        expected_end=recovery_window.expected_end,
    )
    recovered_span = accept_first(exact_candidates)
    if recovered_span is not None:
        return recovered_span

    # Tolerant suffix matching is a last step for OCR/LLM normalization drift and
    # still must pass proof, next-statement, page-span, and canonical validation.
    tolerant_candidates = _tolerant_suffix_anchor_candidates(
        document_markdown=document_markdown,
        statement_text=statement_text,
        search_start=recovery_window.search_start,
        search_end=recovery_window.search_end,
        min_anchor_end=end,
        expected_end=recovery_window.expected_end,
    )
    recovered_span = accept_first(tolerant_candidates)
    if recovered_span is not None:
        return recovered_span

    return statement_span


def _accepted_recovered_statement_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    statement_text: str,
    start: int,
    end: int,
    anchor_end: int,
    proof_start: int | None,
    next_statement_boundary: _NextStatementBoundary,
    layout_context: PdfBackedDocumentLayoutContext,
) -> LocatedSpan | None:
    if proof_start is not None and anchor_end > proof_start:
        return None
    if (
        next_statement_boundary.start is not None
        and anchor_end > next_statement_boundary.start
    ):
        return None
    if anchor_end <= end:
        return None

    candidate_span = (start, anchor_end)
    if (
        extraction_part is not None
        and _source_span_from_document_span(extraction_part, candidate_span) is None
    ):
        return None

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
        return None

    candidate_located_span = LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, candidate_span),
        document_span=candidate_span,
    )
    validation = validate_statement_span(
        document_markdown=document_markdown,
        statement_text=statement_text,
        statement_span=candidate_located_span,
    )
    if not statement_span_has_canonical_offsets(validation):
        return None

    return candidate_located_span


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
