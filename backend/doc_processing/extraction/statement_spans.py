"""Locate statement/proof evidence and recover canonical OCR offsets.

Chunk-local spans are resolved first, then translated to zero-based half-open
document offsets. Strict validation still gates canonical offsets, while
structurally bounded partial spans remain available to best-effort highlight
consumers with explicit location and content-quality evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import Counter
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import re

from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.matching.normalization import StatementOffsetTokens
from doc_processing.matching.tokens import find_token_sequence_matches
from doc_processing.statement_location_contracts import (
    BoundaryEvidence,
    StatementLocationMethod,
)
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)

from .extraction_runner import ExtractionPart
from .prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
)
from .statement_location import (
    ExtractionSpanMismatchError,
    LocatedSpan,
    statement_location_is_canonical,
)
from .statement_offsets import (
    StatementRecoverySpanMatch,
    enumerate_prepared_statement_recovery_span_matches,
    find_prepared_statement_recovery_span_match,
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
_PRECEDING_PROOF_MAX_GAP_CHARS = 256
_PRECEDING_PROOF_MIN_WORDS = 4
_STATEMENT_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:\*\*|__)?(?:theorem|lemma|proposition|corollary|"
    r"definition|remark|claim|conjecture|observation|example|fact|axiom)\b"
    r"[^\n]*(?:\*\*|__)?$",
    re.IGNORECASE,
)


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
class _PreviousStatementBoundary:
    has_earlier_statement: bool
    end: int | None


@dataclass(slots=True, frozen=True)
class PreviousStatementBoundaryIndex:
    """One forward-pass index over final statement location boundaries."""

    boundaries: tuple[_PreviousStatementBoundary, ...]

    def before(
        self, current_index: int, *, start_at: int | None
    ) -> _PreviousStatementBoundary:
        if start_at is None:
            return _PreviousStatementBoundary(has_earlier_statement=False, end=None)
        boundary = self.boundaries[current_index]
        if boundary.end is not None and boundary.end > start_at:
            return _PreviousStatementBoundary(has_earlier_statement=True, end=None)
        return boundary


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


def _offset_dict(span: tuple[int, int] | None) -> dict[str, int | None]:
    if span is None:
        return {"start": None, "end": None}
    return {"start": span[0], "end": span[1]}


def _optional_offset_dict(span: tuple[int, int] | None) -> dict[str, int] | None:
    if span is None:
        return None
    return {"start": span[0], "end": span[1]}


def _match_location_fields(
    strategy: str, *, prefix: bool
) -> tuple[StatementLocationMethod, BoundaryEvidence, BoundaryEvidence]:
    if prefix:
        return "weak_interval", "prefix_anchor", "matched_interval"
    if strategy == "direct":
        return "exact_raw", "raw_exact", "raw_exact"
    if strategy == "case_insensitive_direct":
        evidence: BoundaryEvidence = "case_insensitive_exact"
    elif strategy == "compact_whitespace":
        evidence = "whitespace_exact"
    else:
        evidence = "normalized_token"
    return "exact_normalized", evidence, evidence


def _prepared_search_scope(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    context: PreparedStatementSearchContext,
) -> PreparedStatementSearchScope:
    if extraction_part is None:
        return context.prepare_scope(
            scope_id="document",
            raw_text=document_markdown,
            document_start=0,
        )
    return context.prepare_scope(
        scope_id=f"part:{extraction_part.part_name}:{extraction_part.source_chunk_id}",
        raw_text=extraction_part.source_text,
        document_start=extraction_part.source_start,
    )


def _locate_text_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    text: str,
    text_kind: str,
    source_start_at: int = 0,
    document_start_at: int = 0,
    search_context: PreparedStatementSearchContext | None = None,
    prepared_scope: PreparedStatementSearchScope | None = None,
    prepared_query: PreparedStatementSearchQuery | None = None,
) -> LocatedSpan:
    """Resolve text within its extraction chunk before falling back to document search."""

    if not text.strip():
        return LocatedSpan(source_span=None, document_span=None)

    context = search_context or PreparedStatementSearchContext()
    query = prepared_query or context.prepare_query(text)
    source_scope = prepared_scope or _prepared_search_scope(
        extraction_part=extraction_part,
        document_markdown=document_markdown,
        context=context,
    )

    source_match = (
        find_prepared_statement_recovery_span_match(
            source_scope,
            query,
            context=context,
            start_at=source_start_at,
        )
        if extraction_part is not None
        else None
    )
    if extraction_part is not None and source_match is not None:
        source_span = source_match.span
        location_method, start_evidence, end_evidence = _match_location_fields(
            source_match.strategy,
            prefix=source_match.is_prefix_fallback,
        )
        return LocatedSpan(
            source_span=source_span,
            document_span=(
                extraction_part.source_start + source_span[0],
                extraction_part.source_start + source_span[1],
            ),
            location_method=location_method,
            start_evidence=start_evidence,
            end_evidence=end_evidence,
        )

    if extraction_part is not None:
        document_scope = _prepared_search_scope(
            extraction_part=None,
            document_markdown=document_markdown,
            context=context,
        )
        document_match = (
            find_prepared_statement_recovery_span_match(
                document_scope,
                query,
                context=context,
                start_at=0,
            )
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
        )

    document_match = (
        find_prepared_statement_recovery_span_match(
            source_scope,
            query,
            context=context,
            start_at=document_start_at,
        )
        if document_markdown
        else None
    )
    document_span = document_match.span if document_match is not None else None
    if document_match is not None:
        location_method, start_evidence, end_evidence = _match_location_fields(
            document_match.strategy,
            prefix=document_match.is_prefix_fallback,
        )
    else:
        location_method, start_evidence, end_evidence = (
            "unlocated",
            "none",
            "none",
        )
    return LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, document_span),
        document_span=document_span,
        location_method=location_method,
        start_evidence=start_evidence,
        end_evidence=end_evidence,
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
    return list(StatementOffsetTokens.from_text(text).values)


def _compact_whitespace(text: str) -> str:
    return " ".join(text.split())


def _compact_suffix_similarity_text(text: str) -> str:
    return "".join(StatementOffsetTokens.from_text(text).values)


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


def statement_span_needs_recovery(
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

    matched_tokens = StatementOffsetTokens.from_text(
        document_markdown[span_start:span_end]
    ).tokens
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

    statement_tokens = StatementOffsetTokens.from_text(statement_text).tokens
    statement_values = [token.value for token in statement_tokens]
    if len(statement_values) < min(_SUFFIX_ANCHOR_TOKEN_COUNTS):
        return []

    haystack = document_markdown[search_start:search_end]
    haystack_tokens = StatementOffsetTokens.from_text(haystack).tokens
    haystack_values = [token.value for token in haystack_tokens]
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
) -> tuple[list[_SuffixAnchorCandidate], bool]:
    if search_start >= search_end:
        return [], False

    statement_tokens = StatementOffsetTokens.from_text(statement_text).tokens
    statement_values = [token.value for token in statement_tokens]
    if len(statement_values) < min(_SUFFIX_ANCHOR_TOKEN_COUNTS):
        return [], False

    haystack = document_markdown[search_start:search_end]
    haystack_tokens = StatementOffsetTokens.from_text(haystack).tokens
    haystack_values = [token.value for token in haystack_tokens]
    if not haystack_values:
        return [], False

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

    return (
        _ordered_suffix_anchor_candidates(candidates),
        candidate_count > _MAX_TOLERANT_SUFFIX_CANDIDATES,
    )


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
        if candidate_span is None:
            continue
        next_boundary = _NextStatementBoundary(
            has_later_statement=True,
            start=candidate_span[0],
        )
    return NextStatementBoundaryIndex(tuple(boundaries))


def build_previous_statement_boundary_index(
    *,
    statements: Sequence[Mapping[str, object]],
    statement_spans: Sequence[LocatedSpan],
) -> PreviousStatementBoundaryIndex:
    if len(statements) != len(statement_spans):
        raise ValueError("statement boundary inputs must have equal lengths")
    boundaries: list[_PreviousStatementBoundary] = []
    previous_boundary = _PreviousStatementBoundary(
        has_earlier_statement=False,
        end=None,
    )
    for statement, statement_span in zip(statements, statement_spans, strict=True):
        boundaries.append(previous_boundary)
        candidate_text = statement.get("statement")
        if not isinstance(candidate_text, str) or not candidate_text.strip():
            continue
        candidate_span = statement_span.document_span
        if candidate_span is None:
            continue
        previous_boundary = _PreviousStatementBoundary(
            has_earlier_statement=True,
            end=candidate_span[1],
        )
    return PreviousStatementBoundaryIndex(tuple(boundaries))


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
    if proof_start is not None and proof_start >= end:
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
    """Try suffix completion without discarding the bounded input evidence."""

    document_span = statement_span.document_span
    if not statement_span_needs_recovery(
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
    tolerant_candidates, tolerant_candidates_truncated = (
        _tolerant_suffix_anchor_candidates(
            document_markdown=document_markdown,
            statement_text=statement_text,
            search_start=recovery_window.search_start,
            search_end=recovery_window.search_end,
            min_anchor_end=end,
            expected_end=recovery_window.expected_end,
        )
    )
    recovered_span = accept_first(tolerant_candidates)
    if recovered_span is not None:
        return replace(
            recovered_span,
            candidate_truncated=(
                statement_span.candidate_truncated or tolerant_candidates_truncated
            ),
        )

    return replace(
        statement_span,
        candidate_truncated=(
            statement_span.candidate_truncated or tolerant_candidates_truncated
        ),
    )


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
) -> LocatedSpan | None:
    if proof_start is not None and proof_start >= end and anchor_end > proof_start:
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

    candidate_located_span = LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, candidate_span),
        document_span=candidate_span,
        location_method="aligned_two_sided",
        start_evidence="prefix_anchor",
        end_evidence="suffix_anchor",
    )
    validation = validate_statement_span(
        document_markdown=document_markdown,
        statement_text=statement_text,
        statement_span=candidate_located_span,
    )
    if not statement_location_is_canonical(candidate_located_span, validation):
        return None

    return candidate_located_span


def locate_proof_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    proof_text: str,
    statement_span: LocatedSpan,
    preceding_statement_end: int | None = None,
    search_context: PreparedStatementSearchContext | None = None,
    prepared_scope: PreparedStatementSearchScope | None = None,
) -> LocatedSpan:
    if not proof_text.strip():
        return LocatedSpan(source_span=None, document_span=None)
    context = search_context or PreparedStatementSearchContext()
    query = context.prepare_query(proof_text)
    scope = prepared_scope or _prepared_search_scope(
        extraction_part=extraction_part,
        document_markdown=document_markdown,
        context=context,
    )
    if extraction_part is None or statement_span.source_span is None:
        return _locate_text_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            text=proof_text,
            text_kind="proof",
            document_start_at=(
                statement_span.document_span[1]
                if statement_span.document_span is not None
                else 0
            ),
            search_context=context,
            prepared_scope=scope,
            prepared_query=query,
        )

    statement_source_start, statement_source_end = statement_span.source_span
    following = find_prepared_statement_recovery_span_match(
        scope,
        query,
        context=context,
        start_at=statement_source_end,
    )
    if following is not None:
        return _located_proof_match(
            extraction_part,
            following,
        )

    same_part_matches = _distinct_full_matches(
        enumerate_prepared_statement_recovery_span_matches(
            scope,
            query,
            context=context,
        )
    )
    structural_bounds = (extraction_part.source_start, extraction_part.source_end)
    if len(same_part_matches) != 1:
        if same_part_matches:
            return LocatedSpan(
                source_span=None,
                document_span=None,
                structural_bounds=structural_bounds,
                tie_count=len(same_part_matches),
                anomalies=("proof_preceding_ambiguous",),
            )
        document_scope = _prepared_search_scope(
            extraction_part=None,
            document_markdown=document_markdown,
            context=context,
        )
        global_matches = _distinct_full_matches(
            enumerate_prepared_statement_recovery_span_matches(
                document_scope,
                query,
                context=context,
            )
        )
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=len(global_matches),
            anomalies=(
                "proof_cross_part_mismatch" if global_matches else "proof_unlocated",
            ),
        )

    preceding = same_part_matches[0]
    proof_source_start, proof_source_end = preceding.span
    proof_document_start = extraction_part.source_start + proof_source_start
    if (
        preceding_statement_end is not None
        and proof_document_start < preceding_statement_end
    ):
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=1,
            anomalies=("proof_preceding_intervening_statement",),
        )
    if proof_source_end > statement_source_start:
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=1,
            anomalies=("proof_preceding_overlap",),
        )
    rejection = _preceding_proof_rejection(
        extraction_part.source_text,
        proof_text=proof_text,
        proof_end=proof_source_end,
        statement_start=statement_source_start,
    )
    if rejection is not None:
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=1,
            anomalies=(rejection,),
        )
    return _located_proof_match(
        extraction_part,
        preceding,
    )


def locate_proof_span_from_occurrences(
    *,
    extraction_part: ExtractionPart,
    proof_text: str,
    statement_span: LocatedSpan,
    occurrence_spans: Sequence[tuple[int, int]],
    preceding_statement_end: int | None = None,
) -> LocatedSpan:
    """Apply proof ownership rules to occurrences enumerated by the locator."""

    if not proof_text.strip() or statement_span.source_span is None:
        return LocatedSpan(source_span=None, document_span=None)
    matches: list[StatementRecoverySpanMatch] = []
    for document_start, document_end in occurrence_spans:
        if not (
            extraction_part.source_start
            <= document_start
            < document_end
            <= extraction_part.source_end
        ):
            raise ValueError("prepared proof occurrence is outside its extraction part")
        local_span = (
            document_start - extraction_part.source_start,
            document_end - extraction_part.source_start,
        )
        raw_slice = extraction_part.source_text[local_span[0] : local_span[1]]
        if raw_slice == proof_text:
            strategy = "direct"
        elif raw_slice.casefold() == proof_text.casefold():
            strategy = "case_insensitive_direct"
        elif (
            _compact_whitespace(raw_slice).casefold()
            == _compact_whitespace(proof_text).casefold()
        ):
            strategy = "compact_whitespace"
        else:
            strategy = "normalized_full"
        matches.append(
            StatementRecoverySpanMatch(
                span=local_span,
                strategy=strategy,
                is_prefix_fallback=False,
            )
        )

    statement_source_start, statement_source_end = statement_span.source_span
    following = next(
        (match for match in matches if match.span[0] >= statement_source_end),
        None,
    )
    if following is not None:
        return _located_proof_match(extraction_part, following)

    structural_bounds = (extraction_part.source_start, extraction_part.source_end)
    if len(matches) != 1:
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=len(matches),
            anomalies=("proof_preceding_ambiguous" if matches else "proof_unlocated",),
        )

    preceding = matches[0]
    proof_source_start, proof_source_end = preceding.span
    proof_document_start = extraction_part.source_start + proof_source_start
    if (
        preceding_statement_end is not None
        and proof_document_start < preceding_statement_end
    ):
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=1,
            anomalies=("proof_preceding_intervening_statement",),
        )
    if proof_source_end > statement_source_start:
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=1,
            anomalies=("proof_preceding_overlap",),
        )
    rejection = _preceding_proof_rejection(
        extraction_part.source_text,
        proof_text=proof_text,
        proof_end=proof_source_end,
        statement_start=statement_source_start,
    )
    if rejection is not None:
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            tie_count=1,
            anomalies=(rejection,),
        )
    return _located_proof_match(extraction_part, preceding)


def _located_proof_match(
    extraction_part: ExtractionPart,
    match: StatementRecoverySpanMatch,
) -> LocatedSpan:
    source_span = match.span
    location_method, start_evidence, end_evidence = _match_location_fields(
        match.strategy,
        prefix=match.is_prefix_fallback,
    )
    return LocatedSpan(
        source_span=source_span,
        document_span=(
            extraction_part.source_start + source_span[0],
            extraction_part.source_start + source_span[1],
        ),
        location_method=location_method,
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        structural_bounds=(extraction_part.source_start, extraction_part.source_end),
        tie_count=1,
    )


def _distinct_full_matches(
    matches: Sequence[StatementRecoverySpanMatch],
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Collapse strategy variants that identify the same source occurrence."""

    by_start: dict[int, StatementRecoverySpanMatch] = {}
    for match in matches:
        if match.is_prefix_fallback:
            continue
        by_start.setdefault(match.span[0], match)
    return tuple(by_start[start] for start in sorted(by_start))


def _preceding_proof_rejection(
    source_text: str,
    *,
    proof_text: str,
    proof_end: int,
    statement_start: int,
) -> str | None:
    words = re.findall(r"[A-Za-z0-9]+", proof_text)
    if len(words) < _PRECEDING_PROOF_MIN_WORDS:
        return "proof_preceding_generic"
    gap = source_text[proof_end:statement_start]
    if len(gap) > _PRECEDING_PROOF_MAX_GAP_CHARS:
        return "proof_preceding_remote"
    content_lines = [line.strip() for line in gap.splitlines() if line.strip()]
    if not content_lines:
        return None
    if len(content_lines) == 1 and _STATEMENT_HEADING_RE.fullmatch(content_lines[0]):
        return None
    if any(_STATEMENT_HEADING_RE.match(line) for line in content_lines[:-1]):
        return "proof_preceding_intervening_statement"
    return "proof_preceding_nonadjacent"
