"""Build persisted RAG chunk payloads from markdown, statements, and layout.

Chunk dictionaries are the handoff to the app retrieval layer. They preserve
zero-based half-open markdown offsets for citations, expose one-based markdown
line numbers for UI citation metadata, and carry normalized text used by
PostgreSQL FTS or explicit dev/test fallbacks downstream.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from app.statement_index.schemas import RAGStatementSourceRecord, StatementIndexRecord
from .contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagSkippedStatementSpanExample,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.layout.layout_region_types import (
    PdfRegion,
    merge_pdf_regions,
)
from doc_processing.markdown.planning import (
    DEFAULT_BOUNDARY_PRIORITY,
    ProtectedSpan,
    build_chunk_plan,
)
from doc_processing.retrieval.parsed_statement_metadata import (
    ParsedStatementMetadata,
    parse_statement_metadata_from_records,
    statement_record_source_offsets,
)
from doc_processing.retrieval.region_normalization import (
    normalize_regions,
    page_indices_from_regions,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from doc_processing.statement_span_validation import STATEMENT_SPAN_MATCH_KINDS
from doc_processing.text_spans import (
    SupportsSpanBounds,
    TextSpan,
    half_open_span_line_numbers,
    line_start_offsets,
    spans_overlap,
)

CHUNKER_VERSION = "2"
_BOUNDARY_PRIORITY = DEFAULT_BOUNDARY_PRIORITY
_SKIPPED_EXAMPLE_LIMIT = 10
_IntervalT = TypeVar("_IntervalT")


@dataclass(frozen=True, slots=True)
class StatementInterval:
    """Accepted statement/proof span protected from chunk boundary splitting."""

    statement_index: int
    statement_span: TextSpan
    proof_span: TextSpan | None
    protected_span: TextSpan


@dataclass(frozen=True, slots=True)
class RAGChunkBuildResult:
    """Versioned chunker snapshot, chunks, and run diagnostics."""

    chunker: RagChunkerSnapshot
    chunks: tuple[dict[str, Any], ...]
    statement_span_validation: RagStatementSpanValidationSnapshot


def _is_tex_statement_without_ocr_span(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
) -> bool:
    """Return whether a rendered TeX statement has no canonical OCR location."""

    markdown_start_offset, markdown_end_offset = statement_record_source_offsets(
        statement
    )
    return (
        getattr(statement, "statement_text_origin", "llm") == "tex"
        and markdown_start_offset is None
        and markdown_end_offset is None
    )


def _tex_statement_chunks(
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    *,
    max_chars: int,
) -> list[dict[str, Any]]:
    """Build searchable, deliberately geometry-free chunks for TeX statements."""

    tex_records = sorted(
        (
            statement
            for statement in statement_records
            if _is_tex_statement_without_ocr_span(statement)
        ),
        key=lambda statement: statement.statement_index,
    )
    return [
        {
            "chunk_id": f"statement_tex_{statement.statement_index:06d}",
            "source_offsets": None,
            "text": statement.statement_text,
            "search_text": normalize_search_text(statement.statement_text),
            "markdown_start_offset": None,
            "markdown_end_offset": None,
            "markdown_start_line": None,
            "markdown_end_line": None,
            "page_start_index": None,
            "page_end_index": None,
            "page_indices": [],
            "pdf_regions": [],
            "line_regions": [],
            "statement_indices": [statement.statement_index],
            "math_spans": [],
            "oversized": len(statement.statement_text) > max_chars,
        }
        for statement in tex_records
    ]


def _statement_span_validation_manifest(
    statement_metadata: Sequence[ParsedStatementMetadata],
) -> RagStatementSpanValidationSnapshot:
    match_kind_counts = {kind: 0 for kind in STATEMENT_SPAN_MATCH_KINDS}
    skipped_examples: list[RagSkippedStatementSpanExample] = []

    for metadata in statement_metadata:
        match = metadata.statement_span_validation
        match_kind_counts[match.kind] += 1
        match match.kind:
            case "exact" | "compact_whitespace" | "fuzzy":
                continue
            case "partial" | "mismatch" | "invalid_offsets":
                rejected_kind = match.kind
        skipped_examples.append(
            RagSkippedStatementSpanExample(
                statement_index=metadata.index,
                name=metadata.name,
                kind=rejected_kind,
                span_length=match.span_length,
                statement_length=match.statement_length,
                reason=match.reason,
                len_ratio=(
                    round(match.len_ratio, 4) if match.len_ratio is not None else None
                ),
                char_similarity=(
                    round(match.char_similarity, 4)
                    if match.char_similarity is not None
                    else None
                ),
                token_precision=(
                    round(match.token_precision, 4)
                    if match.token_precision is not None
                    else None
                ),
                token_recall=(
                    round(match.token_recall, 4)
                    if match.token_recall is not None
                    else None
                ),
            )
        )

    skipped_examples.sort(key=lambda example: (example.statement_index, example.name))
    return RagStatementSpanValidationSnapshot(
        match_kind_counts=RagStatementSpanMatchCounts(**match_kind_counts),
        skipped_examples=tuple(skipped_examples[:_SKIPPED_EXAMPLE_LIMIT]),
    )


def _statement_intervals(
    statement_metadata: Sequence[ParsedStatementMetadata],
) -> list[StatementInterval]:
    intervals: list[StatementInterval] = []

    for metadata in statement_metadata:
        span_validation = metadata.statement_span_validation
        if not span_validation.accepted:
            continue

        statement_span = metadata.statement_span
        assert statement_span is not None

        proof_span = metadata.proof_span
        protected_span = statement_span
        if proof_span is not None:
            # The chunker may split around a statement/proof pair, but not inside it.
            protected_span = TextSpan(
                min(statement_span.start, proof_span.start),
                max(statement_span.end, proof_span.end),
            )

        intervals.append(
            StatementInterval(
                statement_index=metadata.index,
                statement_span=statement_span,
                proof_span=proof_span,
                protected_span=protected_span,
            )
        )

    return intervals


def _sweep_overlaps(
    spans: Sequence[SupportsSpanBounds],
    intervals: Sequence[_IntervalT],
    *,
    span_for_interval: Callable[[_IntervalT], SupportsSpanBounds],
) -> list[list[_IntervalT]]:
    """Return half-open overlaps for ordered output spans in bounded passes."""

    ordered = sorted(
        ((span_for_interval(interval), interval) for interval in intervals),
        key=lambda item: (item[0].start, item[0].end),
    )
    active: list[tuple[SupportsSpanBounds, _IntervalT]] = []
    cursor = 0
    overlaps_by_span: list[list[_IntervalT]] = []
    for span in spans:
        active = [item for item in active if item[0].end > span.start]
        while cursor < len(ordered):
            interval_span, interval = ordered[cursor]
            if interval_span.start >= span.end:
                break
            if interval_span.end > span.start:
                active.append((interval_span, interval))
            cursor += 1
        overlaps_by_span.append(
            [
                interval
                for interval_span, interval in active
                if interval_span.start < span.end and interval_span.end > span.start
            ]
        )
    return overlaps_by_span


def run_rag_chunking(
    *,
    markdown_text: str,
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    layout_context: PdfBackedDocumentLayoutContext,
    config: RAGChunkingConfig,
) -> RAGChunkBuildResult:
    """Build one focused processing result from validated chunker inputs."""

    text = markdown_text
    chunker = RagChunkerSnapshot(version=CHUNKER_VERSION, config=config)
    tex_statement_chunks = _tex_statement_chunks(
        statement_records,
        max_chars=config.max_chars,
    )
    ocr_statement_records = [
        statement
        for statement in statement_records
        if not _is_tex_statement_without_ocr_span(statement)
    ]
    statement_metadata = parse_statement_metadata_from_records(
        ocr_statement_records,
        document_markdown=text,
    )
    statement_intervals = _statement_intervals(statement_metadata)
    statement_intervals.sort(
        key=lambda interval: (
            interval.protected_span.start,
            interval.protected_span.end,
            interval.statement_index,
        )
    )
    statement_span_validation = _statement_span_validation_manifest(statement_metadata)
    if not text.strip():
        return RAGChunkBuildResult(
            chunker=chunker,
            chunks=tuple(tex_statement_chunks),
            statement_span_validation=statement_span_validation,
        )

    statement_protected_spans = [
        ProtectedSpan(
            interval.protected_span.start,
            interval.protected_span.end,
            "statement_proof" if interval.proof_span is not None else "statement",
            {
                "statement_index": interval.statement_index,
            },
        )
        for interval in statement_intervals
    ]
    chunk_plan = build_chunk_plan(
        text,
        max_chars=config.max_chars,
        min_chunk_chars=config.min_chunk_chars,
        boundary_priority=_BOUNDARY_PRIORITY,
        extra_protected_spans=statement_protected_spans,
    )
    spans = chunk_plan.spans
    math_intervals = [
        interval
        for interval in chunk_plan.protected_spans
        if interval.kind in {"inline_math", "display_math"}
    ]
    line_starts = line_start_offsets(text)
    statement_overlaps_by_chunk = _sweep_overlaps(
        spans,
        statement_intervals,
        span_for_interval=lambda interval: interval.protected_span,
    )
    math_overlaps_by_chunk = _sweep_overlaps(
        spans,
        math_intervals,
        span_for_interval=lambda interval: interval,
    )

    chunks: list[dict[str, Any]] = []
    statement_regions_by_index: dict[int, list[PdfRegion]] = {}
    proof_regions_by_index: dict[int, list[PdfRegion]] = {}
    for metadata in statement_metadata:
        index = metadata.index
        statement_regions_by_index[index] = list(metadata.pdf_regions)
        proof_regions_by_index[index] = list(metadata.proof_pdf_regions)

    for idx, (
        span,
        overlapping_statement_intervals,
        overlapping_math_intervals,
    ) in enumerate(
        zip(spans, statement_overlaps_by_chunk, math_overlaps_by_chunk, strict=True),
        start=1,
    ):
        chunk_text = text[span.start : span.end]
        markdown_start_line, markdown_end_line = half_open_span_line_numbers(
            line_starts,
            start=span.start,
            end=span.end,
        )
        overlapping_math = [interval.kind for interval in overlapping_math_intervals]
        statement_indices = sorted(
            {interval.statement_index for interval in overlapping_statement_intervals}
        )
        fallback_region_groups: list[list[PdfRegion]] = []
        for interval in overlapping_statement_intervals:
            if spans_overlap(interval.statement_span, span):
                fallback_region_groups.append(
                    statement_regions_by_index.get(interval.statement_index, [])
                )
            if interval.proof_span is not None and spans_overlap(
                interval.proof_span, span
            ):
                fallback_region_groups.append(
                    proof_regions_by_index.get(interval.statement_index, [])
                )
        fallback_pdf_regions = merge_pdf_regions(
            region_group for region_group in fallback_region_groups
        )
        resolved_regions = layout_context.region_resolver.resolve_regions_for_span(
            span.start,
            span.end,
            fallback_text=chunk_text,
            max_block_span=max(1, len(statement_indices) or 1),
            topk=1,
            fallback_pdf_regions=fallback_pdf_regions,
        )
        pdf_regions_for_chunk = list(resolved_regions.pdf_regions)
        line_regions = list(resolved_regions.line_regions)
        pdf_region_source = resolved_regions.pdf_region_source or "ocr_block"
        pdf_regions = normalize_regions(pdf_regions_for_chunk, source=pdf_region_source)
        normalized_line_regions = normalize_regions(line_regions, source="alignment")
        page_indices = page_indices_from_regions(pdf_regions, normalized_line_regions)
        oversized = span.oversized or (span.end - span.start) > config.max_chars
        chunks.append(
            {
                "chunk_id": f"chunk_{idx:03d}",
                "source_offsets": {"start": span.start, "end": span.end},
                "text": chunk_text,
                "search_text": normalize_search_text(chunk_text),
                "markdown_start_offset": span.start,
                "markdown_end_offset": span.end,
                "markdown_start_line": markdown_start_line,
                "markdown_end_line": markdown_end_line,
                "page_start_index": page_indices[0] if page_indices else None,
                "page_end_index": page_indices[-1] if page_indices else None,
                "page_indices": page_indices,
                "pdf_regions": pdf_regions,
                "line_regions": normalized_line_regions,
                "statement_indices": statement_indices,
                "math_spans": overlapping_math,
                "oversized": oversized,
            }
        )
    chunks.extend(tex_statement_chunks)
    return RAGChunkBuildResult(
        chunker=chunker,
        chunks=tuple(chunks),
        statement_span_validation=statement_span_validation,
    )


def build_rag_chunks(
    text: str,
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    *,
    layout_context: PdfBackedDocumentLayoutContext,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> list[dict[str, Any]]:
    """Build chunk payloads without the run manifest or persistence identity.

    This is the lightweight contract used by callers that do not persist a
    chunking run. Ranking is intentionally absent; database search and fallback
    ranking operate on the emitted payloads later.
    """
    config = RAGChunkingConfig(max_chars=max_chars, min_chunk_chars=min_chunk_chars)
    result = run_rag_chunking(
        markdown_text=text,
        statement_records=statement_records,
        layout_context=layout_context,
        config=config,
    )
    return list(result.chunks)
