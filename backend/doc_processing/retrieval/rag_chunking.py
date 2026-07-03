"""Build persisted RAG chunk payloads from markdown, statements, and layout.

Chunk dictionaries are the handoff to the app retrieval layer. They preserve
zero-based half-open markdown offsets for citations, expose one-based markdown
line numbers for UI citation metadata, and carry normalized text used by
PostgreSQL FTS or explicit dev/test fallbacks downstream.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.statement_index.schemas import StatementIndexRecord
from .contracts import RAGChunkingConfig
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    resolve_span_regions,
)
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
)
from doc_processing.retrieval.region_normalization import (
    normalize_regions,
    page_indices_from_regions,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from doc_processing.statement_span_validation import STATEMENT_SPAN_MATCH_KINDS
from doc_processing.text_spans import SupportsSpanBounds, TextSpan, spans_overlap

CHUNKER_VERSION = "1"
_BOUNDARY_PRIORITY = DEFAULT_BOUNDARY_PRIORITY
_SKIPPED_EXAMPLE_LIMIT = 10


@dataclass(frozen=True, slots=True)
class StatementInterval:
    """Accepted statement/proof span protected from chunk boundary splitting."""

    statement_index: int
    statement_span: TextSpan
    proof_span: TextSpan | None
    protected_span: TextSpan


@dataclass(frozen=True, slots=True)
class RAGChunkBuildResult:
    """Chunks plus diagnostics that are recorded in the RAG manifest."""

    chunks: list[dict[str, Any]]
    statement_span_validation: dict[str, Any]


def _statement_context_from_payload(
    metadata: ParsedStatementMetadata,
    *,
    line_starts: list[int] | None = None,
) -> dict[str, Any]:
    """Return the citation metadata embedded in each overlapping chunk."""

    statement_span = metadata.statement_span
    proof_span = metadata.proof_span
    statement_start_line = metadata.markdown_start_line
    statement_end_line = metadata.markdown_end_line
    proof_start_line = metadata.proof_markdown_start_line
    proof_end_line = metadata.proof_markdown_end_line
    if line_starts is not None and statement_span is not None:
        if statement_start_line is None:
            statement_start_line = _line_number_for_offset(
                line_starts, statement_span.start
            )
        if statement_end_line is None:
            statement_end_line = _line_number_for_offset(
                line_starts, max(statement_span.start, statement_span.end - 1)
            )
    if line_starts is not None and proof_span is not None:
        if proof_start_line is None:
            proof_start_line = _line_number_for_offset(line_starts, proof_span.start)
        if proof_end_line is None:
            proof_end_line = _line_number_for_offset(
                line_starts, max(proof_span.start, proof_span.end - 1)
            )
    return {
        "statement_index": metadata.index,
        "name": metadata.name,
        "statement_type": metadata.statement_type,
        "author_label": metadata.author_label,
        "system_number": metadata.system_number,
        "labels": list(metadata.labels),
        "references": list(metadata.references),
        "used_by": list(metadata.used_by),
        "statement": metadata.statement_text,
        "markdown_start_offset": statement_span.start if statement_span else None,
        "markdown_end_offset": statement_span.end if statement_span else None,
        "markdown_start_line": statement_start_line,
        "markdown_end_line": statement_end_line,
        "page_indices": list(metadata.page_indices),
        "pdf_regions": list(metadata.pdf_regions),
        "line_regions": list(metadata.line_regions),
        "proof": metadata.proof_text,
        "proof_markdown_start_offset": proof_span.start if proof_span else None,
        "proof_markdown_end_offset": proof_span.end if proof_span else None,
        "proof_markdown_start_line": proof_start_line,
        "proof_markdown_end_line": proof_end_line,
        "proof_page_indices": list(metadata.proof_page_indices),
        "proof_pdf_regions": list(metadata.proof_pdf_regions),
        "proof_line_regions": list(metadata.proof_line_regions),
    }


def _line_starts(text: str) -> list[int]:
    # Markdown citation line numbers are 1-based. Offsets remain 0-based.
    return [0] + [match.end() for match in re.finditer(r"\n", text)]


def _line_number_for_offset(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, max(0, offset)) or 1


def _span_line_numbers(
    line_starts: list[int], span: SupportsSpanBounds
) -> tuple[int, int]:
    """Convert half-open character offsets into inclusive citation lines."""

    start_line = _line_number_for_offset(line_starts, span.start)
    end_line = _line_number_for_offset(line_starts, max(span.start, span.end - 1))
    return start_line, end_line


def _statement_span_validation_manifest(
    statement_metadata: Sequence[ParsedStatementMetadata],
) -> dict[str, Any]:
    match_kind_counts = {kind: 0 for kind in STATEMENT_SPAN_MATCH_KINDS}
    accepted_count = 0
    skipped_examples: list[dict[str, Any]] = []

    for metadata in statement_metadata:
        match = metadata.statement_span_validation
        match_kind_counts[match.kind] += 1
        if match.accepted:
            accepted_count += 1
            continue
        if len(skipped_examples) >= _SKIPPED_EXAMPLE_LIMIT:
            continue

        example: dict[str, Any] = {
            "statement_index": metadata.index,
            "name": metadata.name,
            "kind": match.kind,
            "span_length": match.span_length,
            "statement_length": match.statement_length,
            "reason": match.reason,
        }
        if match.len_ratio is not None:
            example["len_ratio"] = round(match.len_ratio, 4)
        if match.char_similarity is not None:
            example["char_similarity"] = round(match.char_similarity, 4)
        if match.token_precision is not None:
            example["token_precision"] = round(match.token_precision, 4)
        if match.token_recall is not None:
            example["token_recall"] = round(match.token_recall, 4)
        skipped_examples.append(example)

    return {
        "accepted_count": accepted_count,
        "skipped_count": len(statement_metadata) - accepted_count,
        "match_kind_counts": match_kind_counts,
        "skipped_examples": skipped_examples,
    }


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


def _build_rag_chunks_with_diagnostics(
    text: str,
    statement_records: Sequence[StatementIndexRecord],
    *,
    layout_context: PdfBackedDocumentLayoutContext,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    chunker_version: str = CHUNKER_VERSION,
    chunker_config: dict[str, Any] | None = None,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> RAGChunkBuildResult:
    """Build chunk payloads and manifest diagnostics from validated inputs."""

    statement_metadata = parse_statement_metadata_from_records(
        statement_records,
        document_markdown=text,
    )
    statement_intervals = _statement_intervals(statement_metadata)
    statement_span_validation = _statement_span_validation_manifest(statement_metadata)
    if not text.strip():
        return RAGChunkBuildResult(
            chunks=[],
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
        max_chars=max_chars,
        min_chunk_chars=min_chunk_chars,
        boundary_priority=_BOUNDARY_PRIORITY,
        extra_protected_spans=statement_protected_spans,
    )
    spans = chunk_plan.spans
    math_intervals = [
        interval
        for interval in chunk_plan.protected_spans
        if interval.kind in {"inline_math", "display_math"}
    ]
    line_starts = _line_starts(text)

    chunks: list[dict[str, Any]] = []
    statement_regions_by_index: dict[int, list[PdfRegion]] = {}
    proof_regions_by_index: dict[int, list[PdfRegion]] = {}
    statement_context_by_index: dict[int, dict[str, Any]] = {}
    for metadata in statement_metadata:
        index = metadata.index
        statement_context_by_index[index] = _statement_context_from_payload(
            metadata,
            line_starts=line_starts,
        )
        statement_regions_by_index[index] = list(metadata.pdf_regions)
        proof_regions_by_index[index] = list(metadata.proof_pdf_regions)

    for idx, span in enumerate(spans, start=1):
        chunk_text = text[span.start : span.end]
        markdown_start_line, markdown_end_line = _span_line_numbers(line_starts, span)
        overlapping_statement_intervals = [
            interval
            for interval in statement_intervals
            if spans_overlap(interval.protected_span, span)
            or spans_overlap(interval.statement_span, span)
            or (
                interval.proof_span is not None
                and spans_overlap(interval.proof_span, span)
            )
        ]
        overlapping_math = [
            interval.kind
            for interval in math_intervals
            if spans_overlap(interval, span)
        ]
        statement_indices = sorted(
            {interval.statement_index for interval in overlapping_statement_intervals}
        )
        bbox_regions = layout_context.region_resolver.regions_for_span(
            span.start,
            span.end,
            fallback_text=chunk_text,
            max_block_span=max(1, len(statement_indices) or 1),
            topk=1,
        )
        pdf_region_source = "ocr_block"
        if not bbox_regions:
            # Statement highlights are an explicit geometry fallback for chunks
            # that cannot be resolved through OCR block/alignment span lookup.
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
            pdf_regions_for_chunk = merge_pdf_regions(
                region_group for region_group in fallback_region_groups
            )
            pdf_region_source = "statement_highlight"
        else:
            pdf_regions_for_chunk = bbox_regions
        pdf_regions_for_chunk, line_regions = resolve_span_regions(
            layout_context,
            start=span.start,
            end=span.end,
            fallback_text=chunk_text,
            max_block_span=max(1, len(statement_indices) or 1),
            topk=1,
            bbox_regions=pdf_regions_for_chunk,
        )
        pdf_regions = normalize_regions(pdf_regions_for_chunk, source=pdf_region_source)
        normalized_line_regions = normalize_regions(line_regions, source="alignment")
        page_indices = page_indices_from_regions(pdf_regions, normalized_line_regions)
        oversized = span.oversized or (span.end - span.start) > max_chars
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
                "statements": [
                    statement_context_by_index[index]
                    for index in statement_indices
                    if index in statement_context_by_index
                ],
                "math_spans": overlapping_math,
                "oversized": oversized,
                "source_ocr_markdown_sha256": source_ocr_markdown_sha256,
                "source_ocr_blocks_sha256": source_ocr_blocks_sha256,
                "source_pdf_sha256": source_pdf_sha256,
                "chunker_version": chunker_version,
                "chunker_config": chunker_config,
            }
        )
    return RAGChunkBuildResult(
        chunks=chunks,
        statement_span_validation=statement_span_validation,
    )


def build_rag_chunks(
    text: str,
    statement_records: Sequence[StatementIndexRecord],
    *,
    layout_context: PdfBackedDocumentLayoutContext,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    chunker_version: str = CHUNKER_VERSION,
    chunker_config: dict[str, Any] | None = None,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> list[dict[str, Any]]:
    """Build chunk payloads without the run manifest or persistence identity.

    This is the lightweight contract used by callers that do not persist a
    chunking run. Ranking is intentionally absent; database search and fallback
    ranking operate on the emitted payloads later.
    """
    config = RAGChunkingConfig(max_chars=max_chars, min_chunk_chars=min_chunk_chars)
    return _build_rag_chunks_with_diagnostics(
        text,
        statement_records,
        layout_context=layout_context,
        source_ocr_markdown_sha256=source_ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_ocr_blocks_sha256,
        source_pdf_sha256=source_pdf_sha256,
        chunker_version=chunker_version,
        chunker_config=chunker_config,
        max_chars=config.max_chars,
        min_chunk_chars=config.min_chunk_chars,
    ).chunks


def run_rag_chunking(
    *,
    document_id: str,
    markdown_text: str,
    statement_records: Sequence[StatementIndexRecord],
    layout_context: PdfBackedDocumentLayoutContext,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    config: RAGChunkingConfig,
) -> dict[str, Any]:
    """Build chunks and the manifest persisted with a document RAG index."""

    chunker_config = config.to_manifest_config()
    chunking_result = _build_rag_chunks_with_diagnostics(
        markdown_text,
        statement_records,
        layout_context=layout_context,
        source_ocr_markdown_sha256=source_ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_ocr_blocks_sha256,
        source_pdf_sha256=source_pdf_sha256,
        chunker_version=CHUNKER_VERSION,
        chunker_config=chunker_config,
        max_chars=config.max_chars,
        min_chunk_chars=config.min_chunk_chars,
    )
    chunks = chunking_result.chunks

    manifest = {
        "document_id": document_id,
        "chunker_version": CHUNKER_VERSION,
        "chunker_config": chunker_config,
        "chunk_count": len(chunks),
        "oversized_chunk_count": sum(1 for chunk in chunks if chunk["oversized"]),
        "statement_span_validation": chunking_result.statement_span_validation,
        "source_hashes": {
            "ocr_markdown_sha256": source_ocr_markdown_sha256,
            "ocr_blocks_sha256": source_ocr_blocks_sha256,
            "source_pdf_sha256": source_pdf_sha256,
        },
    }
    return {
        "chunk_count": manifest["chunk_count"],
        "oversized_chunk_count": manifest["oversized_chunk_count"],
        "chunks": chunks,
        "rag_manifest": manifest,
    }
