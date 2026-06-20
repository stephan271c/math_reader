from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

from .contracts import RAGChunkingConfig
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    resolve_span_regions,
)
from doc_processing.layout.layout_region_types import (
    LineRegion,
    PdfRegion,
    merge_pdf_regions,
)
from doc_processing.layout.region_payloads import (
    line_region_list_from_payload,
    pdf_region_list_from_payload,
)
from doc_processing.markdown.planning import (
    DEFAULT_BOUNDARY_PRIORITY,
    ProtectedSpan,
    build_chunk_plan,
)
from doc_processing.retrieval.region_normalization import (
    normalize_regions,
    page_indices_from_regions,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from doc_processing.statement_span_validation import (
    STATEMENT_SPAN_MATCH_KINDS,
    StatementSpanValidation,
    classify_statement_span_offsets,
)
from doc_processing.text_spans import SupportsSpanBounds, TextSpan, spans_overlap

CHUNKER_VERSION = "1"
_BOUNDARY_PRIORITY = DEFAULT_BOUNDARY_PRIORITY
_SKIPPED_EXAMPLE_LIMIT = 10


@dataclass(frozen=True, slots=True)
class StatementInterval:
    statement_index: int
    statement_span: TextSpan
    proof_span: TextSpan | None
    protected_span: TextSpan
    part_file: str | None


@dataclass(frozen=True, slots=True)
class StatementPayloadItem:
    position: int
    index: int
    statement: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ParsedStatementMetadata:
    item: StatementPayloadItem
    references: list[int]
    used_by: list[int]
    page_indices: list[int]
    proof_page_indices: list[int]
    proof_span: TextSpan | None


@dataclass(frozen=True, slots=True)
class StatementSpanValidationRecord:
    statement_index: int
    name: str
    match: StatementSpanValidation


@dataclass(frozen=True, slots=True)
class StatementIntervalResult:
    intervals: list[StatementInterval]
    validations: list[StatementSpanValidationRecord]


@dataclass(frozen=True, slots=True)
class RAGChunkBuildResult:
    chunks: list[dict[str, Any]]
    statement_span_validation: dict[str, Any]


def _required_statement_index(
    statement: dict[str, Any],
    *,
    position: int,
    context: str,
) -> int:
    index = statement.get("index")
    if isinstance(index, bool):
        raise ValueError(
            f"{context} statement at position {position} has invalid bool index"
        )
    if not isinstance(index, int):
        raise ValueError(
            f"{context} statement at position {position} is missing integer index"
        )
    return index


def _validated_statement_items(
    resolved_payload: dict[str, Any],
) -> list[StatementPayloadItem]:
    if "statements" not in resolved_payload:
        return []
    raw_statements = resolved_payload["statements"]
    if not isinstance(raw_statements, list):
        raise ValueError("RAG statements payload must be a list")

    items: list[StatementPayloadItem] = []
    seen: set[int] = set()
    for position, statement in enumerate(raw_statements):
        if not isinstance(statement, dict):
            raise ValueError(f"RAG statement at position {position} is not an object")
        index = _required_statement_index(statement, position=position, context="RAG")
        if index in seen:
            raise ValueError(f"RAG statement index {index} appears more than once")
        seen.add(index)
        items.append(
            StatementPayloadItem(position=position, index=index, statement=statement)
        )
    return items


def _optional_strict_int_list(
    value: Any, *, field_name: str, statement_index: int
) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"RAG statement {statement_index} {field_name} must be a list")
    output: list[int] = []
    seen: set[int] = set()
    for item_index, item in enumerate(value):
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError(
                f"RAG statement {statement_index} "
                f"{field_name}[{item_index}] must be an integer"
            )
        if item in seen:
            raise ValueError(
                f"RAG statement {statement_index} {field_name} contains "
                f"duplicate value {item}"
            )
        seen.add(item)
        output.append(item)
    return output


def _list_field(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _pdf_region_list(value: Any, *, field_name: str) -> list[PdfRegion]:
    return pdf_region_list_from_payload(
        value,
        field_name=field_name,
        context="RAG statement",
    )


def _line_region_list(value: Any, *, field_name: str) -> list[LineRegion]:
    return line_region_list_from_payload(
        value,
        field_name=field_name,
        context="RAG statement",
    )


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _valid_span_from_offsets(
    text: str,
    start_value: Any,
    end_value: Any,
) -> TextSpan | None:
    start = _strict_int_or_none(start_value)
    end = _strict_int_or_none(end_value)
    if start is None or end is None or not (0 <= start < end <= len(text)):
        return None
    return TextSpan(start, end)


def _bounded_span_or_none(
    start: int | None,
    end: int | None,
    text_length: int | None,
) -> TextSpan | None:
    if start is None or end is None or start >= end:
        return None
    if text_length is not None and not (0 <= start < end <= text_length):
        return None
    return TextSpan(start, end)


def _optional_proof_span_from_payload(
    statement: dict[str, Any],
    *,
    statement_index: int,
    text_length: int | None,
) -> TextSpan | None:
    start_field = "proof_markdown_start_offset"
    end_field = "proof_markdown_end_offset"
    start_present = start_field in statement
    end_present = end_field in statement
    if not start_present and not end_present:
        return None
    if start_present != end_present:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must include both "
            f"{start_field} and {end_field}"
        )
    start_value = statement.get(start_field)
    end_value = statement.get(end_field)
    if start_value is None and end_value is None:
        return None
    if start_value is None or end_value is None:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must include both "
            f"{start_field} and {end_field}"
        )
    if not isinstance(start_value, int) or isinstance(start_value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {start_field} must be an integer"
        )
    if not isinstance(end_value, int) or isinstance(end_value, bool):
        raise ValueError(
            f"RAG statement {statement_index} {end_field} must be an integer"
        )
    if start_value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {start_field} must be non-negative"
        )
    if end_value < 0:
        raise ValueError(
            f"RAG statement {statement_index} {end_field} must be non-negative"
        )
    if start_value >= end_value:
        raise ValueError(
            f"RAG statement {statement_index} proof offsets must satisfy "
            f"{start_field} < {end_field}"
        )
    if text_length is not None and end_value > text_length:
        raise ValueError(f"RAG statement {statement_index} {end_field} is out of range")
    return TextSpan(start_value, end_value)


def _statement_display_name(statement: dict[str, Any], fallback_index: int) -> str:
    statement_type = statement.get("type")
    label = statement.get("author_label") or statement.get("system_number")
    if isinstance(statement_type, str) and statement_type and isinstance(label, str):
        return f"{statement_type} {label}"
    if isinstance(statement_type, str) and statement_type:
        return f"{statement_type} {fallback_index}"
    return f"Statement {fallback_index}"


def _statement_context_from_payload(
    metadata: ParsedStatementMetadata,
    *,
    line_starts: list[int] | None = None,
    text_length: int | None = None,
) -> dict[str, Any]:
    statement = metadata.item.statement
    statement_index = metadata.item.index
    statement_start = _strict_int_or_none(statement.get("markdown_start_offset"))
    statement_end = _strict_int_or_none(statement.get("markdown_end_offset"))
    statement_span = _bounded_span_or_none(statement_start, statement_end, text_length)
    proof_span = metadata.proof_span
    statement_start_line = _strict_int_or_none(statement.get("markdown_start_line"))
    statement_end_line = _strict_int_or_none(statement.get("markdown_end_line"))
    proof_start_line = _strict_int_or_none(statement.get("proof_markdown_start_line"))
    proof_end_line = _strict_int_or_none(statement.get("proof_markdown_end_line"))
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
        "statement_index": statement_index,
        "name": _statement_display_name(statement, statement_index),
        "statement_type": statement.get("type"),
        "author_label": statement.get("author_label"),
        "system_number": statement.get("system_number"),
        "labels": _list_field(statement.get("labels")),
        "references": metadata.references,
        "used_by": metadata.used_by,
        "statement": statement.get("statement"),
        "markdown_start_offset": statement_span.start if statement_span else None,
        "markdown_end_offset": statement_span.end if statement_span else None,
        "markdown_start_line": statement_start_line,
        "markdown_end_line": statement_end_line,
        "page_indices": metadata.page_indices,
        "pdf_regions": _pdf_region_list(
            statement.get("pdf_regions"),
            field_name="pdf_regions",
        ),
        "line_regions": _line_region_list(
            statement.get("line_regions"),
            field_name="line_regions",
        ),
        "proof": statement.get("proof"),
        "proof_markdown_start_offset": proof_span.start if proof_span else None,
        "proof_markdown_end_offset": proof_span.end if proof_span else None,
        "proof_markdown_start_line": proof_start_line,
        "proof_markdown_end_line": proof_end_line,
        "proof_page_indices": metadata.proof_page_indices,
        "proof_pdf_regions": _pdf_region_list(
            statement.get("proof_pdf_regions"),
            field_name="proof_pdf_regions",
        ),
        "proof_line_regions": _line_region_list(
            statement.get("proof_line_regions"),
            field_name="proof_line_regions",
        ),
    }


def _parse_statement_metadata(
    statement_items: list[StatementPayloadItem],
    *,
    text_length: int,
) -> list[ParsedStatementMetadata]:
    parsed: list[ParsedStatementMetadata] = []
    for item in statement_items:
        statement = item.statement
        parsed.append(
            ParsedStatementMetadata(
                item=item,
                references=_optional_strict_int_list(
                    statement.get("references"),
                    field_name="references",
                    statement_index=item.index,
                ),
                used_by=_optional_strict_int_list(
                    statement.get("used_by"),
                    field_name="used_by",
                    statement_index=item.index,
                ),
                page_indices=_optional_strict_int_list(
                    statement.get("page_indices"),
                    field_name="page_indices",
                    statement_index=item.index,
                ),
                proof_page_indices=_optional_strict_int_list(
                    statement.get("proof_page_indices"),
                    field_name="proof_page_indices",
                    statement_index=item.index,
                ),
                proof_span=_optional_proof_span_from_payload(
                    statement,
                    statement_index=item.index,
                    text_length=text_length,
                ),
            )
        )
    return parsed


def _line_starts(text: str) -> list[int]:
    # Markdown citation line numbers are 1-based. Offsets remain 0-based.
    return [0] + [match.end() for match in re.finditer(r"\n", text)]


def _line_number_for_offset(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, max(0, offset)) or 1


def _span_line_numbers(
    line_starts: list[int], span: SupportsSpanBounds
) -> tuple[int, int]:
    start_line = _line_number_for_offset(line_starts, span.start)
    end_line = _line_number_for_offset(line_starts, max(span.start, span.end - 1))
    return start_line, end_line


def _chunker_config(config: RAGChunkingConfig) -> dict[str, Any]:
    return {
        "max_chars": config.max_chars,
        "min_chunk_chars": config.min_chunk_chars,
    }


def _statement_span_validation_manifest(
    validations: list[StatementSpanValidationRecord],
) -> dict[str, Any]:
    match_kind_counts = {kind: 0 for kind in STATEMENT_SPAN_MATCH_KINDS}
    accepted_count = 0
    skipped_examples: list[dict[str, Any]] = []

    for validation in validations:
        match = validation.match
        match_kind_counts[match.kind] += 1
        if match.accepted:
            accepted_count += 1
            continue
        if len(skipped_examples) >= _SKIPPED_EXAMPLE_LIMIT:
            continue

        example: dict[str, Any] = {
            "statement_index": validation.statement_index,
            "name": validation.name,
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
        "skipped_count": len(validations) - accepted_count,
        "match_kind_counts": match_kind_counts,
        "skipped_examples": skipped_examples,
    }


def _statement_intervals(
    text: str, statement_metadata: list[ParsedStatementMetadata]
) -> StatementIntervalResult:
    intervals: list[StatementInterval] = []
    validations: list[StatementSpanValidationRecord] = []

    for metadata in statement_metadata:
        item = metadata.item
        statement = item.statement
        statement_text = statement.get("statement")
        if not isinstance(statement_text, str) or not statement_text.strip():
            raise ValueError(
                f"RAG statement index {item.index} is missing non-empty statement text"
            )

        name = _statement_display_name(statement, item.index)
        span_validation = classify_statement_span_offsets(
            document_markdown=text,
            statement_text=statement_text,
            start=statement.get("markdown_start_offset"),
            end=statement.get("markdown_end_offset"),
        )
        validations.append(
            StatementSpanValidationRecord(
                statement_index=item.index,
                name=name,
                match=span_validation,
            )
        )
        if not span_validation.accepted:
            continue

        statement_span = _valid_span_from_offsets(
            text,
            statement.get("markdown_start_offset"),
            statement.get("markdown_end_offset"),
        )
        assert statement_span is not None

        proof_span = metadata.proof_span
        protected_span = statement_span
        if proof_span is not None:
            protected_span = TextSpan(
                min(statement_span.start, proof_span.start),
                max(statement_span.end, proof_span.end),
            )

        intervals.append(
            StatementInterval(
                statement_index=item.index,
                statement_span=statement_span,
                proof_span=proof_span,
                protected_span=protected_span,
                part_file=statement.get("part_file")
                if isinstance(statement.get("part_file"), str)
                else None,
            )
        )

    return StatementIntervalResult(intervals=intervals, validations=validations)


def _build_rag_chunks_with_diagnostics(
    text: str,
    resolved_payload: dict[str, Any],
    *,
    document_id: str | None = None,
    layout_context: PdfBackedDocumentLayoutContext,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    chunker_version: str = CHUNKER_VERSION,
    chunker_config: dict[str, Any] | None = None,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> RAGChunkBuildResult:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if min_chunk_chars < 0:
        raise ValueError("min_chunk_chars must be non-negative")
    statement_items = _validated_statement_items(resolved_payload)
    statement_metadata = _parse_statement_metadata(
        statement_items,
        text_length=len(text),
    )
    interval_result = _statement_intervals(text, statement_metadata)
    statement_intervals = interval_result.intervals
    statement_span_validation = _statement_span_validation_manifest(
        interval_result.validations
    )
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
                "part_file": interval.part_file,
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
        statement = metadata.item.statement
        index = metadata.item.index
        statement_context_by_index[index] = _statement_context_from_payload(
            metadata,
            line_starts=line_starts,
            text_length=len(text),
        )
        statement_regions_by_index[index] = _pdf_region_list(
            statement.get("pdf_regions"),
            field_name="pdf_regions",
        )
        proof_regions_by_index[index] = _pdf_region_list(
            statement.get("proof_pdf_regions"),
            field_name="proof_pdf_regions",
        )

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
    resolved_payload: dict[str, Any],
    *,
    document_id: str | None = None,
    layout_context: PdfBackedDocumentLayoutContext,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    chunker_version: str = CHUNKER_VERSION,
    chunker_config: dict[str, Any] | None = None,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> list[dict[str, Any]]:
    return _build_rag_chunks_with_diagnostics(
        text,
        resolved_payload,
        document_id=document_id,
        layout_context=layout_context,
        source_ocr_markdown_sha256=source_ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_ocr_blocks_sha256,
        source_pdf_sha256=source_pdf_sha256,
        chunker_version=chunker_version,
        chunker_config=chunker_config,
        max_chars=max_chars,
        min_chunk_chars=min_chunk_chars,
    ).chunks


def run_rag_chunking(
    *,
    document_id: str,
    markdown_text: str,
    resolved_payload: dict[str, Any],
    layout_context: PdfBackedDocumentLayoutContext,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    config: RAGChunkingConfig,
) -> dict[str, Any]:
    chunking_result = _build_rag_chunks_with_diagnostics(
        markdown_text,
        resolved_payload,
        document_id=document_id,
        layout_context=layout_context,
        source_ocr_markdown_sha256=source_ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_ocr_blocks_sha256,
        source_pdf_sha256=source_pdf_sha256,
        chunker_version=CHUNKER_VERSION,
        chunker_config=_chunker_config(config),
        max_chars=config.max_chars,
        min_chunk_chars=config.min_chunk_chars,
    )
    chunks = chunking_result.chunks

    manifest = {
        "document_id": document_id,
        "chunker_version": CHUNKER_VERSION,
        "chunker_config": _chunker_config(config),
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
