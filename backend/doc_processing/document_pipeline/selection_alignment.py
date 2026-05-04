"""Selection alignment index builder.

Builds and validates a cached JSON index that maps rendered PDF line geometry
to complete markdown sentence spans. The index is stored on
``DocumentArtifact.selection_alignment_json`` and used by the selection
resolution endpoint to convert raw EmbedPDF selection rects to OCR markdown
sentence text.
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


def build_selection_alignment_index(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
) -> dict[str, Any]:
    """Build the selection alignment JSON index.

    Uses existing ``build_document_layout_context`` to get the region resolver
    and its ``document_fragment_spans``, then maps each markdown sentence span
    to the PDF line regions that cover it.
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

    # Build per-sentence records.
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

    # Extract pdf_lines for caching
    pdf_lines = []
    if layout_context.region_resolver.pdf_line_index:
        for line in layout_context.region_resolver.pdf_line_index.get("lines", []):
            pdf_lines.append({
                "global_line_index": line.get("global_line_index"),
                "page_index": line.get("page_index"),
                "bbox_2d": line.get("bbox_2d"),
                "text": line.get("text", ""),
            })

    # Count mapped lines.
    mapped_line_count = len(all_line_indices)
    total_line_count = len(pdf_lines)

    return {
        "version": 2,
        "source_hashes": source_hashes,
        "sentences": sentences,
        "line_to_sentence_indices": line_to_sentence_indices,
        "page_to_sentence_indices": page_to_sentence_indices,
        "pdf_lines": pdf_lines,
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
