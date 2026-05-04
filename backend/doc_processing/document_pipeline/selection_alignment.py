"""Selection alignment index builder.

Builds and validates a cached JSON index that maps rendered PDF line geometry
to OCR markdown fragments. The index is stored on
``DocumentArtifact.selection_alignment_json`` and used by the selection
resolution endpoint to convert raw EmbedPDF selection rects to OCR markdown
where alignment exists, while preserving raw PDF line text for unmapped lines.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from doc_processing.research_pipeline.s03_ocr_prep.split_ocr_markdown import (
    _is_closing_fence,
    _opening_fence,
)

from .document_layout import build_document_layout_context
from .layout_region_types import DocumentFragmentSpan

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

_BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*(?:>\s*)+")

SELECTION_ALIGNMENT_VERSION = 3

def _sha256(data: bytes | str | None) -> str | None:
    if data is None:
        return None
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _build_source_hashes(
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
) -> dict[str, str | None]:
    return {
        "ocr_markdown_sha256": _sha256(markdown_text),
        "ocr_blocks_sha256": _canonical_json_sha256(ocr_blocks),
        "source_pdf_sha256": _sha256(source_pdf),
    }


# ---------------------------------------------------------------------------
# Markdown sentence splitting
# ---------------------------------------------------------------------------

_SENTENCE_BREAK_RE = re.compile(r"""(?<=[.!?])(?:["')\]])*\s+""")


@dataclass(frozen=True, slots=True)
class MarkdownSentenceSpan:
    sentence_index: int
    start: int
    end: int
    text: str


def _normalize_fence_probe(line: str) -> str:
    return _BLOCKQUOTE_PREFIX_RE.sub("", line)


def _iter_lines(text: str) -> list[tuple[str, int, int]]:
    """Return list of (line_content, start_offset, end_offset)."""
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


def _is_display_math_start(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("$$") or stripped.startswith("\\[")


def _is_display_math_end(line: str) -> bool:
    stripped = line.strip()
    return stripped.endswith("$$") or stripped.endswith("\\]")


def split_markdown_sentences(markdown_text: str) -> list[MarkdownSentenceSpan]:
    """Split *markdown_text* into sentence spans.

    Rules:
    - Blank lines always act as sentence boundaries.
    - Fenced code blocks and display math blocks are never split internally.
    - Sentence-ending punctuation (``.``, ``!``, ``?``) followed by whitespace
      acts as a boundary outside protected regions.
    - Each sentence is trimmed of leading/trailing whitespace and the offsets
      adjusted accordingly.
    """
    if not markdown_text:
        return []

    lines = _iter_lines(markdown_text)

    # First pass: collect paragraph-like segments, respecting fences/math.
    segments: list[tuple[int, int]] = []  # (start, end) in markdown_text
    fence_marker: tuple[str, int] | None = None
    current_start: int | None = None
    current_end: int = 0

    for line_text, line_start, line_end in lines:
        probe = _normalize_fence_probe(line_text)

        # Inside a fenced code block — keep accumulating.
        if fence_marker is not None:
            if current_start is None:
                current_start = line_start
            current_end = line_end
            if _is_closing_fence(probe, fence_marker[0], fence_marker[1]):
                fence_marker = None
            continue

        # Check for opening fence.
        opening = _opening_fence(probe)
        if opening:
            # Flush any prior segment.
            if current_start is not None:
                segments.append((current_start, current_end))
            fence_marker = opening
            current_start = line_start
            current_end = line_end
            continue

        # Blank line → flush.
        if not line_text.strip():
            if current_start is not None:
                segments.append((current_start, current_end))
                current_start = None
            continue

        # Normal content line.
        if current_start is None:
            current_start = line_start
        current_end = line_end

    # Flush trailing segment.
    if current_start is not None:
        segments.append((current_start, current_end))
    # If in unclosed fence, still flush.
    if fence_marker is not None and current_start is not None:
        if not segments or segments[-1] != (current_start, current_end):
            segments.append((current_start, current_end))

    # Second pass: within each segment, apply sentence-break splitting.
    # Protected segments (fences, display math) are not split.
    spans: list[MarkdownSentenceSpan] = []
    sentence_index = 0

    for seg_start, seg_end in segments:
        seg_text = markdown_text[seg_start:seg_end]

        # Check if this segment is a fenced code block or display math.
        first_line = seg_text.split("\n", 1)[0] if seg_text else ""
        probe = _normalize_fence_probe(first_line)
        is_fence = _opening_fence(probe) is not None
        is_display_math = _is_display_math_start(first_line)

        if is_fence or is_display_math:
            # Emit entire segment as one sentence.
            trimmed = seg_text.strip()
            if trimmed:
                trim_start = seg_start + seg_text.index(trimmed[0]) if trimmed else seg_start
                trim_end = trim_start + len(trimmed)
                spans.append(MarkdownSentenceSpan(
                    sentence_index=sentence_index,
                    start=trim_start,
                    end=trim_end,
                    text=trimmed,
                ))
                sentence_index += 1
            continue

        # Apply sentence-break regex.
        sub_starts: list[int] = [0]
        for match in _SENTENCE_BREAK_RE.finditer(seg_text):
            boundary = match.end()
            if 0 < boundary < len(seg_text):
                sub_starts.append(boundary)

        for i, sub_start in enumerate(sub_starts):
            sub_end = sub_starts[i + 1] if i + 1 < len(sub_starts) else len(seg_text)
            raw = seg_text[sub_start:sub_end]
            trimmed = raw.strip()
            if not trimmed:
                continue
            # Find trimmed offsets relative to markdown_text.
            leading = len(raw) - len(raw.lstrip())
            abs_start = seg_start + sub_start + leading
            abs_end = abs_start + len(trimmed)
            spans.append(MarkdownSentenceSpan(
                sentence_index=sentence_index,
                start=abs_start,
                end=abs_end,
                text=trimmed,
            ))
            sentence_index += 1

    return spans


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------


def _trimmed_markdown_slice(markdown_text: str, start: int, end: int) -> tuple[int, int, str] | None:
    start = max(0, min(start, len(markdown_text)))
    end = max(start, min(end, len(markdown_text)))
    text = markdown_text[start:end]
    if not text.strip():
        return None
    leading = len(text) - len(text.lstrip())
    trailing = len(text.rstrip())
    trimmed_start = start + leading
    trimmed_end = start + trailing
    return trimmed_start, trimmed_end, markdown_text[trimmed_start:trimmed_end]


def _sentence_indices_for_span(
    sentence_spans: list[MarkdownSentenceSpan],
    start: int,
    end: int,
) -> list[int]:
    return [
        sentence.sentence_index
        for sentence in sentence_spans
        if sentence.start < end and sentence.end > start
    ]


def _line_key_from_region(region: dict[str, Any]) -> int | None:
    global_line_index = region.get("global_line_index")
    return global_line_index if isinstance(global_line_index, int) else None


def _line_record_from_pdf_line(line: dict[str, Any]) -> dict[str, Any]:
    return {
        "global_line_index": line.get("global_line_index"),
        "page_index": line.get("page_index"),
        "block_index": line.get("block_index"),
        "line_index": line.get("line_index"),
        "bbox_2d": line.get("bbox_2d"),
        "polygon": line.get("polygon"),
        "text": line.get("text", ""),
        "text_excerpt": str(line.get("text") or "")[:220],
        "markdown_fragments": [],
        "match_modes": [],
    }


def build_selection_alignment_index(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
) -> dict[str, Any]:
    """Build the selection alignment JSON index.

    Uses existing ``build_document_layout_context`` to get the region resolver
    and its ``document_fragment_spans``, then maps each physical PDF line to
    the markdown fragments aligned to that line.
    """
    source_hashes = _build_source_hashes(markdown_text, ocr_blocks, source_pdf)
    sentences_spans = split_markdown_sentences(markdown_text)

    # Build layout context (reuses existing alignment primitives).
    layout_context = build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )
    fragment_spans: list[DocumentFragmentSpan] = (
        layout_context.region_resolver.document_fragment_spans
    )

    # Build line records first so unmapped lines are preserved.
    line_records_by_index: dict[int, dict[str, Any]] = {}
    if layout_context.region_resolver.pdf_line_index:
        for line in layout_context.region_resolver.pdf_line_index.get("lines", []):
            if not isinstance(line, dict):
                continue
            global_line_index = line.get("global_line_index")
            if not isinstance(global_line_index, int):
                continue
            line_records_by_index[global_line_index] = _line_record_from_pdf_line(line)

    fragment_seen_by_line: dict[int, set[tuple[int, int, str]]] = {
        line_index: set() for line_index in line_records_by_index
    }

    for frag in fragment_spans:
        trimmed = _trimmed_markdown_slice(markdown_text, frag.start, frag.end)
        if trimmed is None:
            continue
        fragment_start, fragment_end, fragment_text = trimmed
        sentence_indices = _sentence_indices_for_span(
            sentences_spans,
            fragment_start,
            fragment_end,
        )
        for lr in frag.line_regions:
            if not isinstance(lr, dict):
                continue
            global_line_index = _line_key_from_region(lr)
            if global_line_index is None:
                continue
            line_record = line_records_by_index.get(global_line_index)
            if line_record is None:
                line_record = {
                    "global_line_index": global_line_index,
                    "page_index": lr.get("page_index"),
                    "block_index": lr.get("block_index"),
                    "line_index": lr.get("line_index"),
                    "bbox_2d": lr.get("bbox_2d"),
                    "polygon": lr.get("polygon"),
                    "text": lr.get("text_excerpt", ""),
                    "text_excerpt": lr.get("text_excerpt", ""),
                    "markdown_fragments": [],
                    "match_modes": [],
                }
                line_records_by_index[global_line_index] = line_record
                fragment_seen_by_line[global_line_index] = set()

            match_mode = lr.get("match_mode")
            dedupe_key = (fragment_start, fragment_end, str(match_mode or ""))
            seen = fragment_seen_by_line.setdefault(global_line_index, set())
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            if isinstance(match_mode, str) and match_mode not in line_record["match_modes"]:
                line_record["match_modes"].append(match_mode)

            line_record["markdown_fragments"].append(
                {
                    "text": fragment_text,
                    "markdown_offsets": {"start": fragment_start, "end": fragment_end},
                    "sentence_indices": sentence_indices,
                    "page_index": lr.get("page_index"),
                    "block_index": lr.get("block_index"),
                    "line_index": lr.get("line_index"),
                    "global_line_index": global_line_index,
                    "match_mode": match_mode,
                    "geometry_relation": lr.get("geometry_relation"),
                    "block_region": frag.block_region if isinstance(frag.block_region, dict) else {},
                }
            )

    lines = []
    for line_index in sorted(line_records_by_index):
        record = line_records_by_index[line_index]
        record["markdown_fragments"].sort(
            key=lambda item: (
                item.get("markdown_offsets", {}).get("start", 0),
                item.get("markdown_offsets", {}).get("end", 0),
            )
        )
        record["match_modes"] = sorted(record.get("match_modes", []))
        lines.append(record)

    # Keep sentence metadata for API compatibility and debugging.
    sentences: list[dict[str, Any]] = []
    line_to_sentence_indices: dict[str, list[int]] = {}
    page_to_sentence_indices: dict[str, list[int]] = {}

    mapped_count = 0
    unmapped_count = 0
    all_line_indices: set[int] = set()

    for sentence in sentences_spans:
        # Find overlapping document fragment spans.
        overlapping_fragments = [
            frag for frag in fragment_spans
            if frag.start < sentence.end and frag.end > sentence.start
        ]

        line_regions: list[dict[str, Any]] = []
        block_regions: list[dict[str, Any]] = []
        page_indices_set: set[int] = set()
        global_line_indices: set[int] = set()
        match_modes: set[str] = set()

        for frag in overlapping_fragments:
            for lr in frag.line_regions:
                if not isinstance(lr, dict):
                    continue
                line_regions.append(lr)
                page_idx = lr.get("page_index")
                if isinstance(page_idx, int):
                    page_indices_set.add(page_idx)
                gli = lr.get("global_line_index")
                if isinstance(gli, int):
                    global_line_indices.add(gli)
                mm = lr.get("match_mode")
                if isinstance(mm, str):
                    match_modes.add(mm)

            if isinstance(frag.block_region, dict):
                block_regions.append(frag.block_region)
                page_idx = frag.block_region.get("page_index")
                if isinstance(page_idx, int):
                    page_indices_set.add(page_idx)

        page_indices = sorted(page_indices_set)

        if line_regions:
            mapped_count += 1
        else:
            unmapped_count += 1

        all_line_indices.update(global_line_indices)

        sentence_record: dict[str, Any] = {
            "sentence_index": sentence.sentence_index,
            "markdown_text": sentence.text,
            "markdown_offsets": {"start": sentence.start, "end": sentence.end},
            "page_indices": page_indices,
            "line_regions": line_regions,
            "block_regions": block_regions,
            "match_modes": sorted(match_modes),
        }
        sentences.append(sentence_record)

        # Update reverse maps.
        for gli in sorted(global_line_indices):
            key = str(gli)
            line_to_sentence_indices.setdefault(key, [])
            if sentence.sentence_index not in line_to_sentence_indices[key]:
                line_to_sentence_indices[key].append(sentence.sentence_index)

        for pi in page_indices:
            key = str(pi)
            page_to_sentence_indices.setdefault(key, [])
            if sentence.sentence_index not in page_to_sentence_indices[key]:
                page_to_sentence_indices[key].append(sentence.sentence_index)

    # Count mapped lines.
    mapped_line_count = sum(1 for line in lines if line.get("markdown_fragments"))
    total_line_count = len(lines)

    return {
        "version": SELECTION_ALIGNMENT_VERSION,
        "source_hashes": source_hashes,
        "lines": lines,
        "sentences": sentences,
        "line_to_sentence_indices": line_to_sentence_indices,
        "page_to_sentence_indices": page_to_sentence_indices,
        "build_summary": {
            "sentence_count": len(sentences_spans),
            "mapped_sentence_count": mapped_count,
            "unmapped_sentence_count": unmapped_count,
            "line_count": total_line_count,
            "mapped_line_count": mapped_line_count,
        },
    }


# ---------------------------------------------------------------------------
# Staleness check
# ---------------------------------------------------------------------------


def selection_alignment_is_current(
    alignment: dict[str, Any] | None,
    *,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
) -> bool:
    """Return True if *alignment* was built from the same source artifacts."""
    if alignment is None:
        return False
    stored = alignment.get("source_hashes")
    if not isinstance(stored, dict):
        return False
    current = _build_source_hashes(markdown_text, ocr_blocks, source_pdf)
    return (
        stored.get("ocr_markdown_sha256") == current["ocr_markdown_sha256"]
        and stored.get("ocr_blocks_sha256") == current["ocr_blocks_sha256"]
        and stored.get("source_pdf_sha256") == current["source_pdf_sha256"]
    )
