from __future__ import annotations

import logging
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any

from .contracts import RAGChunkingConfig
from doc_processing.layout.document_layout import (
    DocumentLayoutContext,
    build_document_layout_context,
    resolve_span_regions,
)
from doc_processing.layout.layout_region_types import merge_regions
from doc_processing.markdown.parsing import (
    SENTENCE_BREAK_RE,
    is_closing_fence,
    iter_lines,
    normalize_fence_probe,
    opening_fence,
)
from doc_processing.extraction.statement_offsets import find_statement_start_offset
from doc_processing.retrieval.region_normalization import (
    normalize_regions,
    page_indices_from_regions,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from doc_processing.text_spans import TextSpan, spans_overlap, trim_text_span

logger = logging.getLogger(__name__)

CHUNKER_VERSION = "1"
_ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*(?:#+\s*)?$")
_SETEXT_H1_RE = re.compile(r"^=+\s*$")
_SETEXT_H2_RE = re.compile(r"^-+\s*$")
_BOUNDARY_PRIORITY = ("heading", "paragraph", "line", "sentence")


@dataclass(frozen=True, slots=True)
class Interval:
    start: int
    end: int
    kind: str
    payload: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class StatementInterval:
    statement_index: int
    statement_span: TextSpan
    proof_span: TextSpan | None
    protected_span: TextSpan
    part_file: str | None


def _collect_fence_intervals(text: str) -> list[Interval]:
    intervals: list[Interval] = []
    marker: tuple[str, int] | None = None
    fence_start: int | None = None

    for line, start, end in iter_lines(text):
        probe = normalize_fence_probe(line)
        if marker is not None:
            if is_closing_fence(probe, marker[0], marker[1]):
                intervals.append(
                    Interval(
                        fence_start if fence_start is not None else start, end, "fence"
                    )
                )
                marker = None
                fence_start = None
            continue

        opening = opening_fence(probe)
        if opening:
            marker = opening
            fence_start = start

    if marker is not None and fence_start is not None:
        intervals.append(Interval(fence_start, len(text), "fence"))
    return intervals


def _interval_contains(
    intervals: list[Interval], starts: list[int], position: int
) -> bool:
    if not intervals:
        return False

    idx = bisect_right(starts, position) - 1
    if idx < 0:
        return False
    interval = intervals[idx]
    return interval.start < position < interval.end


def _advance_past_intervals(intervals: list[Interval], position: int) -> int:
    for interval in intervals:
        if interval.start <= position < interval.end:
            return interval.end
        if interval.start > position:
            return position
    return position


def _merge_intervals(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(intervals, key=lambda item: (item.start, item.end)):
        if interval.end <= interval.start:
            continue
        if not merged or interval.start > merged[-1].end:
            merged.append(interval)
            continue
        previous = merged[-1]
        merged[-1] = Interval(
            previous.start, max(previous.end, interval.end), "protected"
        )
    return merged


def _collect_boundary_positions(text: str) -> dict[str, list[int]]:
    headings: set[int] = set()
    paragraphs: set[int] = set()
    lines: set[int] = set()

    line_records = iter_lines(text)
    fence_marker: tuple[str, int] | None = None
    prev_blank = True

    for idx, (line, start, _) in enumerate(line_records):
        probe = normalize_fence_probe(line)
        if fence_marker is not None:
            if is_closing_fence(probe, fence_marker[0], fence_marker[1]):
                fence_marker = None
            prev_blank = False
            continue

        opening = opening_fence(probe)
        if opening:
            fence_marker = opening
            prev_blank = False
            continue

        if not line.strip():
            prev_blank = True
            continue

        if start > 0:
            lines.add(start)
        if prev_blank and start > 0:
            paragraphs.add(start)
        prev_blank = False

        if _ATX_HEADING_RE.match(line):
            headings.add(start)
            continue

        if idx + 1 < len(line_records):
            next_line = line_records[idx + 1][0]
            if _SETEXT_H1_RE.match(next_line) or _SETEXT_H2_RE.match(next_line):
                headings.add(start)

    sentences: set[int] = set()
    for match in SENTENCE_BREAK_RE.finditer(text):
        position = match.end()
        if 0 < position < len(text):
            sentences.add(position)

    return {
        "heading": sorted(headings),
        "paragraph": sorted(paragraphs),
        "line": sorted(lines),
        "sentence": sorted(sentences),
    }


def _is_escaped(text: str, position: int) -> bool:
    slash_count = 0
    cursor = position - 1
    while cursor >= 0 and text[cursor] == "\\":
        slash_count += 1
        cursor -= 1
    return slash_count % 2 == 1


def _find_closing_math(
    text: str,
    start: int,
    delimiter: str,
    *,
    allow_newlines: bool,
    excluded: list[Interval],
) -> int | None:
    cursor = start
    while cursor < len(text):
        advanced = _advance_past_intervals(excluded, cursor)
        if advanced != cursor:
            cursor = advanced
            continue

        if not allow_newlines and text[cursor] in "\r\n":
            return None

        if text.startswith(delimiter, cursor) and not _is_escaped(text, cursor):
            return cursor
        cursor += 1
    return None


def _collect_math_intervals(text: str, *, excluded: list[Interval]) -> list[Interval]:
    intervals: list[Interval] = []
    cursor = 0
    while cursor < len(text):
        advanced = _advance_past_intervals(excluded, cursor)
        if advanced != cursor:
            cursor = advanced
            continue

        if text.startswith("$$", cursor) and not _is_escaped(text, cursor):
            end = _find_closing_math(
                text,
                cursor + 2,
                "$$",
                allow_newlines=True,
                excluded=excluded,
            )
            if end is not None:
                intervals.append(Interval(cursor, end + 2, "display_math"))
                cursor = end + 2
                continue

        if (
            text[cursor] == "$"
            and not text.startswith("$$", cursor)
            and not _is_escaped(text, cursor)
            and cursor + 1 < len(text)
            and not text[cursor + 1].isspace()
        ):
            end = _find_closing_math(
                text,
                cursor + 1,
                "$",
                allow_newlines=False,
                excluded=excluded,
            )
            if end is not None and end > cursor + 1 and not text[end - 1].isspace():
                intervals.append(Interval(cursor, end + 1, "inline_math"))
                cursor = end + 1
                continue

        cursor += 1

    return intervals


def _statement_index(statement: dict[str, Any], fallback: int) -> int:
    index = statement.get("index")
    return index if isinstance(index, int) else fallback


def _strict_int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    output: list[int] = []
    seen: set[int] = set()
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool) or item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def _list_field(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _dict_list_field(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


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


def _statement_display_name(statement: dict[str, Any], fallback_index: int) -> str:
    statement_type = statement.get("type")
    label = statement.get("author_label") or statement.get("system_number")
    if isinstance(statement_type, str) and statement_type and isinstance(label, str):
        return f"{statement_type} {label}"
    if isinstance(statement_type, str) and statement_type:
        return f"{statement_type} {fallback_index}"
    return f"Statement {fallback_index}"


def _statement_context_from_payload(
    statement: dict[str, Any],
    *,
    fallback_index: int,
    line_starts: list[int] | None = None,
    text_length: int | None = None,
) -> dict[str, Any]:
    statement_index = _statement_index(statement, fallback_index)
    statement_start = _strict_int_or_none(statement.get("markdown_start_offset"))
    statement_end = _strict_int_or_none(statement.get("markdown_end_offset"))
    proof_start = _strict_int_or_none(statement.get("proof_markdown_start_offset"))
    proof_end = _strict_int_or_none(statement.get("proof_markdown_end_offset"))
    statement_span = _bounded_span_or_none(statement_start, statement_end, text_length)
    proof_span = _bounded_span_or_none(proof_start, proof_end, text_length)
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
        "references": _strict_int_list(statement.get("references")),
        "used_by": _strict_int_list(statement.get("used_by")),
        "statement": statement.get("statement"),
        "markdown_start_offset": statement_span.start if statement_span else None,
        "markdown_end_offset": statement_span.end if statement_span else None,
        "markdown_start_line": statement_start_line,
        "markdown_end_line": statement_end_line,
        "page_indices": _strict_int_list(statement.get("page_indices")),
        "pdf_regions": _dict_list_field(statement.get("pdf_regions")),
        "line_regions": _dict_list_field(statement.get("line_regions")),
        "proof": statement.get("proof"),
        "proof_markdown_start_offset": proof_span.start if proof_span else None,
        "proof_markdown_end_offset": proof_span.end if proof_span else None,
        "proof_markdown_start_line": proof_start_line,
        "proof_markdown_end_line": proof_end_line,
        "proof_page_indices": _strict_int_list(statement.get("proof_page_indices")),
        "proof_pdf_regions": _dict_list_field(statement.get("proof_pdf_regions")),
        "proof_line_regions": _dict_list_field(statement.get("proof_line_regions")),
    }


def _line_starts(text: str) -> list[int]:
    # Markdown citation line numbers are 1-based. Offsets remain 0-based.
    return [0] + [match.end() for match in re.finditer(r"\n", text)]


def _line_number_for_offset(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, max(0, offset)) or 1


def _span_line_numbers(line_starts: list[int], span: TextSpan) -> tuple[int, int]:
    start_line = _line_number_for_offset(line_starts, span.start)
    end_line = _line_number_for_offset(line_starts, max(span.start, span.end - 1))
    return start_line, end_line


def _chunker_config(config: RAGChunkingConfig) -> dict[str, Any]:
    return {
        "model": config.model,
        "max_chars": config.max_chars,
        "min_chunk_chars": config.min_chunk_chars,
    }


def _statement_intervals(
    text: str, resolved_payload: dict[str, Any]
) -> list[StatementInterval]:
    intervals: list[StatementInterval] = []
    cursor = 0

    for fallback, statement in enumerate(resolved_payload.get("statements", [])):
        if not isinstance(statement, dict):
            continue

        statement_text = statement.get("statement")
        if not isinstance(statement_text, str) or not statement_text.strip():
            continue

        statement_span = _valid_span_from_offsets(
            text,
            statement.get("markdown_start_offset"),
            statement.get("markdown_end_offset"),
        )
        start = statement_span.start if statement_span is not None else None

        if start is None:
            start = find_statement_start_offset(text, statement_text, start_at=cursor)
            if start is None:
                start = find_statement_start_offset(text, statement_text)
            if isinstance(start, int):
                statement_span = TextSpan(start, start + len(statement_text))

        if statement_span is None:
            continue

        proof_span = _valid_span_from_offsets(
            text,
            statement.get("proof_markdown_start_offset"),
            statement.get("proof_markdown_end_offset"),
        )
        protected_span = statement_span
        if proof_span is not None:
            protected_span = TextSpan(
                min(statement_span.start, proof_span.start),
                max(statement_span.end, proof_span.end),
            )

        cursor = max(cursor, statement_span.end)
        intervals.append(
            StatementInterval(
                statement_index=_statement_index(statement, fallback),
                statement_span=statement_span,
                proof_span=proof_span,
                protected_span=protected_span,
                part_file=statement.get("part_file")
                if isinstance(statement.get("part_file"), str)
                else None,
            )
        )

    return intervals


def _choose_boundary(
    *,
    start: int,
    end: int,
    positions: list[int],
    protected: list[Interval],
    protected_starts: list[int],
) -> int | None:
    left = bisect_right(positions, start)
    right = bisect_left(positions, end)
    if left >= right:
        return None

    midpoint = start + (end - start) // 2
    candidates = [
        position
        for position in positions[left:right]
        if not _interval_contains(protected, protected_starts, position)
    ]
    if not candidates:
        return None

    return min(
        candidates,
        key=lambda position: (
            abs(position - midpoint),
            abs((position - start) - (end - position)),
            position,
        ),
    )


def _split_span(
    *,
    start: int,
    end: int,
    max_chars: int,
    boundary_positions: dict[str, list[int]],
    protected: list[Interval],
    protected_starts: list[int],
) -> list[TextSpan]:
    if end - start <= max_chars:
        return [TextSpan(start, end)]

    for boundary_kind in _BOUNDARY_PRIORITY:
        cut = _choose_boundary(
            start=start,
            end=end,
            positions=boundary_positions[boundary_kind],
            protected=protected,
            protected_starts=protected_starts,
        )
        if cut is None:
            continue
        return _split_span(
            start=start,
            end=cut,
            max_chars=max_chars,
            boundary_positions=boundary_positions,
            protected=protected,
            protected_starts=protected_starts,
        ) + _split_span(
            start=cut,
            end=end,
            max_chars=max_chars,
            boundary_positions=boundary_positions,
            protected=protected,
            protected_starts=protected_starts,
        )

    logger.warning(
        "No legal recursive boundary found for span [%d, %d); emitting oversized chunk.",
        start,
        end,
    )
    return [TextSpan(start, end)]


def _merge_adjacent_spans(
    text: str,
    spans: list[TextSpan],
    *,
    max_chars: int,
    min_chunk_chars: int,
) -> list[TextSpan]:
    trimmed: list[TextSpan] = []
    for candidate in spans:
        trimmed_result = trim_text_span(text, candidate.start, candidate.end)
        if trimmed_result is not None:
            trimmed.append(trimmed_result[0])
    if not trimmed:
        return []

    merged: list[TextSpan] = []
    current = trimmed[0]

    for candidate in trimmed[1:]:
        combined_result = trim_text_span(text, current.start, candidate.end)
        if combined_result is None:
            continue
        combined = combined_result[0]

        current_len = current.end - current.start
        candidate_len = candidate.end - candidate.start
        combined_len = combined.end - combined.start

        if combined_len <= max_chars and (
            current_len < min_chunk_chars or candidate_len < min_chunk_chars
        ):
            current = combined
            continue

        merged.append(current)
        current = candidate

    merged.append(current)
    return merged


def build_rag_chunks(
    text: str,
    resolved_payload: dict[str, Any],
    *,
    document_id: str | None = None,
    ocr_blocks: dict[str, Any] | list[Any] | None = None,
    source_pdf: bytes | None = None,
    layout_context: DocumentLayoutContext | None = None,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    chunker_version: str = CHUNKER_VERSION,
    chunker_config: dict[str, Any] | None = None,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> list[dict[str, Any]]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if min_chunk_chars < 0:
        raise ValueError("min_chunk_chars must be non-negative")
    if not text.strip():
        return []

    statement_intervals = _statement_intervals(text, resolved_payload)
    fence_intervals = _collect_fence_intervals(text)
    math_intervals = _collect_math_intervals(text, excluded=fence_intervals)
    protected = _merge_intervals(
        [
            *(
                Interval(
                    interval.protected_span.start,
                    interval.protected_span.end,
                    "statement_proof"
                    if interval.proof_span is not None
                    else "statement",
                    {
                        "statement_index": interval.statement_index,
                        "part_file": interval.part_file,
                    },
                )
                for interval in statement_intervals
            ),
            *fence_intervals,
            *math_intervals,
        ]
    )
    protected_starts = [interval.start for interval in protected]
    boundaries = _collect_boundary_positions(text)

    spans = _split_span(
        start=0,
        end=len(text),
        max_chars=max_chars,
        boundary_positions=boundaries,
        protected=protected,
        protected_starts=protected_starts,
    )
    spans = _merge_adjacent_spans(
        text,
        spans,
        max_chars=max_chars,
        min_chunk_chars=min_chunk_chars,
    )
    line_starts = _line_starts(text)

    if layout_context is None:
        layout_context = build_document_layout_context(
            document_id=document_id or "document",
            markdown_text=text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
        )

    chunks: list[dict[str, Any]] = []
    statement_regions_by_index: dict[int, list[dict[str, Any]]] = {}
    proof_regions_by_index: dict[int, list[dict[str, Any]]] = {}
    statement_context_by_index: dict[int, dict[str, Any]] = {}
    for fallback_index, statement in enumerate(resolved_payload.get("statements", [])):
        if not isinstance(statement, dict):
            continue
        index = _statement_index(statement, fallback_index)
        statement_context_by_index[index] = _statement_context_from_payload(
            statement,
            fallback_index=fallback_index,
            line_starts=line_starts,
            text_length=len(text),
        )
        pdf_regions = statement.get("pdf_regions")
        statement_regions_by_index[index] = _dict_list_field(pdf_regions)
        proof_regions_by_index[index] = _dict_list_field(
            statement.get("proof_pdf_regions")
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
            if spans_overlap(TextSpan(interval.start, interval.end), span)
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
            fallback_region_groups: list[list[dict[str, Any]]] = []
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
            bbox_regions = merge_regions(
                region_group for region_group in fallback_region_groups
            )
            pdf_region_source = "statement_highlight"
        bbox_regions, line_regions = resolve_span_regions(
            layout_context,
            start=span.start,
            end=span.end,
            fallback_text=chunk_text,
            max_block_span=max(1, len(statement_indices) or 1),
            topk=1,
            bbox_regions=bbox_regions,
        )
        pdf_regions = normalize_regions(bbox_regions, source=pdf_region_source)
        normalized_line_regions = normalize_regions(line_regions, source="alignment")
        page_indices = page_indices_from_regions(pdf_regions, normalized_line_regions)
        oversized = (span.end - span.start) > max_chars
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
    return chunks


def run_rag_chunking(
    *,
    document_id: str,
    markdown_text: str,
    resolved_payload: dict[str, Any],
    ocr_blocks: dict[str, Any] | list[Any] | None = None,
    source_pdf: bytes | None = None,
    source_ocr_markdown_sha256: str | None = None,
    source_ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    config: RAGChunkingConfig,
) -> dict[str, Any]:
    layout_context = build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )
    chunks = build_rag_chunks(
        markdown_text,
        resolved_payload,
        document_id=document_id,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
        layout_context=layout_context,
        source_ocr_markdown_sha256=source_ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_ocr_blocks_sha256,
        source_pdf_sha256=source_pdf_sha256,
        chunker_version=CHUNKER_VERSION,
        chunker_config=_chunker_config(config),
        max_chars=config.max_chars,
        min_chunk_chars=config.min_chunk_chars,
    )

    manifest = {
        "document_id": document_id,
        "chunker_version": CHUNKER_VERSION,
        "chunker_config": _chunker_config(config),
        "model": config.model,
        "chunk_count": len(chunks),
        "oversized_chunk_count": sum(1 for chunk in chunks if chunk["oversized"]),
        "source_hashes": {
            "ocr_markdown_sha256": source_ocr_markdown_sha256,
            "ocr_blocks_sha256": source_ocr_blocks_sha256,
            "source_pdf_sha256": source_pdf_sha256,
        },
    }
    return {
        "model": config.model,
        "chunk_count": manifest["chunk_count"],
        "oversized_chunk_count": manifest["oversized_chunk_count"],
        "chunks": chunks,
        "rag_manifest": manifest,
    }
