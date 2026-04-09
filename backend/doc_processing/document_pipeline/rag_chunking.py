from __future__ import annotations

import logging
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any

from doc_processing.research_pipeline.s03_ocr_prep.split_ocr_markdown import (
    _is_closing_fence,
    _opening_fence,
)
from doc_processing.research_pipeline.s05_postprocess.reference_resolution.equations import (
    build_bbox_index,
)

from .contracts import RAGChunkingConfig
from .layout_regions import LayoutRegionResolver, merge_regions
from .pdf_line_index import build_pdf_line_index
from .statement_offsets import find_statement_start_offset

logger = logging.getLogger(__name__)

_ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*(?:#+\s*)?$")
_SETEXT_H1_RE = re.compile(r"^=+\s*$")
_SETEXT_H2_RE = re.compile(r"^-+\s*$")
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*(?:>\s*)+")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])(?:[\"')\]]*)\s+")
_BOUNDARY_PRIORITY = ("heading", "paragraph", "line", "sentence")


@dataclass(frozen=True, slots=True)
class Interval:
    start: int
    end: int
    kind: str
    payload: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int


def _normalize_fence_probe(line: str) -> str:
    return _BLOCKQUOTE_PREFIX_RE.sub("", line)


def _iter_lines(text: str) -> list[tuple[str, int, int]]:
    lines: list[tuple[str, int, int]] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        end = offset + len(raw_line)
        lines.append((line, offset, end))
        offset = end
    if not lines and text == "":
        return []
    if offset < len(text):
        lines.append((text[offset:], offset, len(text)))
    return lines


def _collect_fence_intervals(text: str) -> list[Interval]:
    intervals: list[Interval] = []
    marker: tuple[str, int] | None = None
    fence_start: int | None = None

    for line, start, end in _iter_lines(text):
        probe = _normalize_fence_probe(line)
        if marker is not None:
            if _is_closing_fence(probe, marker[0], marker[1]):
                intervals.append(Interval(fence_start if fence_start is not None else start, end, "fence"))
                marker = None
                fence_start = None
            continue

        opening = _opening_fence(probe)
        if opening:
            marker = opening
            fence_start = start

    if marker is not None and fence_start is not None:
        intervals.append(Interval(fence_start, len(text), "fence"))
    return intervals


def _interval_contains(intervals: list[Interval], starts: list[int], position: int) -> bool:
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
        merged[-1] = Interval(previous.start, max(previous.end, interval.end), "protected")
    return merged


def _collect_boundary_positions(text: str) -> dict[str, list[int]]:
    headings: set[int] = set()
    paragraphs: set[int] = set()
    lines: set[int] = set()

    line_records = _iter_lines(text)
    fence_marker: tuple[str, int] | None = None
    prev_blank = True

    for idx, (line, start, _) in enumerate(line_records):
        probe = _normalize_fence_probe(line)
        if fence_marker is not None:
            if _is_closing_fence(probe, fence_marker[0], fence_marker[1]):
                fence_marker = None
            prev_blank = False
            continue

        opening = _opening_fence(probe)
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
    for match in _SENTENCE_BREAK_RE.finditer(text):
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


def _statement_intervals(text: str, resolved_payload: dict[str, Any]) -> list[Interval]:
    intervals: list[Interval] = []
    cursor = 0

    for fallback, statement in enumerate(resolved_payload.get("statements", [])):
        if not isinstance(statement, dict):
            continue

        statement_text = statement.get("statement")
        if not isinstance(statement_text, str) or not statement_text.strip():
            continue

        start = None
        end = None
        document_offsets = statement.get("document_offsets")
        if isinstance(document_offsets, dict):
            raw_start = document_offsets.get("start")
            raw_end = document_offsets.get("end")
            if (
                isinstance(raw_start, int)
                and isinstance(raw_end, int)
                and 0 <= raw_start < raw_end <= len(text)
            ):
                start = raw_start
                end = raw_end

        if start is None:
            start = find_statement_start_offset(text, statement_text, start_at=cursor)
            if start is None:
                start = find_statement_start_offset(text, statement_text)
            if isinstance(start, int):
                end = start + len(statement_text)

        if not isinstance(start, int) or not isinstance(end, int):
            continue

        cursor = max(cursor, end)
        intervals.append(
            Interval(
                start,
                end,
                "statement",
                {
                    "statement_index": _statement_index(statement, fallback),
                    "part_file": statement.get("part_file"),
                },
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
) -> list[Span]:
    if end - start <= max_chars:
        return [Span(start, end)]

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
    return [Span(start, end)]


def _trim_span(text: str, span: Span) -> Span | None:
    start = span.start
    end = span.end
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return Span(start, end)


def _merge_adjacent_spans(
    text: str,
    spans: list[Span],
    *,
    max_chars: int,
    min_chunk_chars: int,
) -> list[Span]:
    trimmed = [candidate for candidate in (_trim_span(text, span) for span in spans) if candidate is not None]
    if not trimmed:
        return []

    merged: list[Span] = []
    current = trimmed[0]

    for candidate in trimmed[1:]:
        combined = _trim_span(text, Span(current.start, candidate.end))
        if combined is None:
            continue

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
    protected = _merge_intervals([*statement_intervals, *fence_intervals, *math_intervals])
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

    bbox_index = build_bbox_index(document_id or "document", ocr_blocks) if ocr_blocks else None
    region_resolver = LayoutRegionResolver(
        document_markdown=text,
        bbox_index=bbox_index,
        pdf_line_index=build_pdf_line_index(source_pdf),
    )

    chunks: list[dict[str, Any]] = []
    statement_regions_by_index: dict[int, list[dict[str, Any]]] = {}
    statement_line_regions_by_index: dict[int, list[dict[str, Any]]] = {}
    for statement in resolved_payload.get("statements", []):
        if not isinstance(statement, dict):
            continue
        index = statement.get("index")
        highlight_regions = statement.get("highlight_regions")
        line_regions = statement.get("line_regions")
        if not isinstance(index, int) or not isinstance(highlight_regions, list):
            continue
        statement_regions_by_index[index] = [
            region for region in highlight_regions if isinstance(region, dict)
        ]
        if isinstance(line_regions, list):
            statement_line_regions_by_index[index] = [
                region for region in line_regions if isinstance(region, dict)
            ]

    for idx, span in enumerate(spans, start=1):
        overlapping_statements = [
            interval.payload["statement_index"]
            for interval in statement_intervals
            if interval.payload is not None
            and interval.start < span.end
            and interval.end > span.start
        ]
        overlapping_math = [
            interval.kind
            for interval in math_intervals
            if interval.start < span.end and interval.end > span.start
        ]
        statement_indices = sorted(set(overlapping_statements))
        bbox_regions = region_resolver.regions_for_span(
            span.start,
            span.end,
            fallback_text=text[span.start : span.end],
            max_block_span=max(1, len(statement_indices) or 1),
            topk=1,
        )
        if not bbox_regions:
            bbox_regions = merge_regions(
                statement_regions_by_index.get(statement_index, [])
                for statement_index in statement_indices
            )
        line_regions = region_resolver.line_regions_for_span(
            span.start,
            span.end,
            fallback_text=text[span.start : span.end],
            bbox_regions=bbox_regions,
            topk=1,
        )
        if not line_regions:
            line_regions = merge_regions(
                statement_line_regions_by_index.get(statement_index, [])
                for statement_index in statement_indices
            )
        metadata = {
            "statement_indices": statement_indices,
            "math_spans": overlapping_math,
            "oversized": (span.end - span.start) > max_chars,
            "bbox_regions": bbox_regions,
            "line_regions": line_regions,
        }
        chunks.append(
            {
                "chunk_id": f"chunk_{idx:03d}",
                "source_offsets": {"start": span.start, "end": span.end},
                "text": text[span.start : span.end],
                "statement_indices": statement_indices,
                "math_spans": overlapping_math,
                "oversized": metadata["oversized"],
                "bbox_regions": bbox_regions,
                "line_regions": line_regions,
                "metadata_json": metadata,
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
    config: RAGChunkingConfig,
) -> dict[str, Any]:
    chunks = build_rag_chunks(
        markdown_text,
        resolved_payload,
        document_id=document_id,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
        max_chars=config.max_chars,
        min_chunk_chars=config.min_chunk_chars,
    )

    manifest = {
        "document_id": document_id,
        "model": config.model,
        "max_chars": config.max_chars,
        "min_chunk_chars": config.min_chunk_chars,
        "chunk_count": len(chunks),
        "oversized_chunk_count": sum(1 for chunk in chunks if chunk["oversized"]),
        "chunks": [
            {
                "chunk_id": chunk["chunk_id"],
                "source_offsets": chunk["source_offsets"],
                "statement_indices": chunk["statement_indices"],
                "math_spans": chunk["math_spans"],
                "oversized": chunk["oversized"],
                "bbox_regions": chunk["bbox_regions"],
                "line_regions": chunk["line_regions"],
            }
            for chunk in chunks
        ],
    }
    return {
        "model": config.model,
        "chunk_count": manifest["chunk_count"],
        "oversized_chunk_count": manifest["oversized_chunk_count"],
        "chunks": chunks,
        "rag_manifest": manifest,
    }
