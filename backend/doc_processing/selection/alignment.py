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
from typing import Any

from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.layout.layout_region_types import (
    CandidateLine,
    DocumentFragmentSpan,
    NormalizedToken,
    _normalize_tokens_with_spans,
    _token_values,
)
from doc_processing.layout.fragment_alignment import (
    candidate_region_for_tokens,
    line_region_from_candidate,
    line_span_candidates_for_window,
    select_monotonic_line_candidates,
)
from doc_processing.markdown.parsing import (
    MarkdownSentenceSpan,
    split_markdown_sentences,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

SELECTION_ALIGNMENT_VERSION = 6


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


def _line_region_sort_key(region: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        region.get("page_index", -1),
        region.get("global_line_index", -1),
        region.get("block_index", -1),
        region.get("line_index", -1),
    )


def _line_region_text(
    region: dict[str, Any],
    pdf_lines_by_index: dict[int, dict[str, Any]],
) -> str:
    global_line_index = _line_key_from_region(region)
    if global_line_index is not None:
        line = pdf_lines_by_index.get(global_line_index)
        if isinstance(line, dict):
            text = str(line.get("text") or "")
            if text.strip():
                return text
    return str(region.get("text_excerpt") or "")


def _ordered_unique_line_regions(
    line_regions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ordered_regions: list[dict[str, Any]] = []
    seen: set[int] = set()

    for region in sorted(line_regions, key=_line_region_sort_key):
        global_line_index = _line_key_from_region(region)
        if global_line_index is None or global_line_index in seen:
            continue
        seen.add(global_line_index)
        ordered_regions.append(region)

    return ordered_regions


def _line_dict_for_region(
    region: dict[str, Any],
    pdf_lines_by_index: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    global_line_index = _line_key_from_region(region)
    line = (
        pdf_lines_by_index.get(global_line_index)
        if global_line_index is not None
        else None
    )
    text = _line_region_text(region, pdf_lines_by_index)
    if isinstance(line, dict):
        merged = dict(line)
        merged["text"] = text
        return merged

    return {
        "global_line_index": global_line_index,
        "page_index": region.get("page_index"),
        "block_index": region.get("block_index"),
        "line_index": region.get("line_index"),
        "bbox_2d": region.get("bbox_2d"),
        "polygon": region.get("polygon"),
        "text": text,
    }


def _candidate_line_for_region(
    region: dict[str, Any],
    *,
    line_offset: int,
    pdf_lines_by_index: dict[int, dict[str, Any]],
) -> CandidateLine:
    return CandidateLine(
        line=_line_dict_for_region(region, pdf_lines_by_index),
        group_index=0,
        line_index_in_group=line_offset,
        spatial_score=1.0,
        geometry_relation=str(region.get("geometry_relation") or "line_region"),
    )


def _line_span_candidates_for_selection(
    candidate_line: CandidateLine,
    *,
    line_offset: int,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
) -> list[LineSpanCandidate]:
    candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=line_offset,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=0,
        end_token=len(block_tokens),
        include_gapped_edge=True,
    )
    min_fuzzy_tokens = max(2, len(candidate_line.line_tokens) - 1)
    return [
        candidate
        for candidate in candidates
        if not candidate.mode.startswith("fuzzy_")
        or candidate.token_end - candidate.token_start >= min_fuzzy_tokens
    ]

def _markdown_slice_for_token_span(
    *,
    fragment_start: int,
    fragment_text: str,
    token_start: int,
    token_end: int,
    block_tokens: list[NormalizedToken],
) -> tuple[int, int, str] | None:
    raw_span = candidate_region_for_tokens(
        block_tokens,
        token_start=token_start,
        token_end=token_end,
    )
    if raw_span is None:
        return None

    relative_start, relative_end = raw_span
    return _markdown_slice_for_relative_span(
        fragment_start=fragment_start,
        fragment_text=fragment_text,
        relative_start=relative_start,
        relative_end=relative_end,
    )


def _markdown_slice_for_relative_span(
    *,
    fragment_start: int,
    fragment_text: str,
    relative_start: int,
    relative_end: int,
) -> tuple[int, int, str] | None:
    relative_start = max(0, min(relative_start, len(fragment_text)))
    relative_end = max(relative_start, min(relative_end, len(fragment_text)))
    text = fragment_text[relative_start:relative_end]
    if not text.strip():
        return None
    leading = len(text) - len(text.lstrip())
    trailing = len(text.rstrip())
    relative_start += leading
    relative_end = relative_start - leading + trailing
    text = fragment_text[relative_start:relative_end]
    if not text:
        return None
    return fragment_start + relative_start, fragment_start + relative_end, text


def _interpolate_bounded_line_slices(
    *,
    fragment_start: int,
    fragment_text: str,
    block_tokens: list[NormalizedToken],
    candidate_lines: list[CandidateLine],
    selected: list[LineSpanCandidate | None],
) -> list[tuple[dict[str, Any], int, int, str]]:
    slices: list[tuple[dict[str, Any], int, int, str]] = []
    run_start = 0
    while run_start < len(selected):
        if selected[run_start] is not None:
            run_start += 1
            continue

        run_end = run_start
        while run_end < len(selected) and selected[run_end] is None:
            run_end += 1

        previous = selected[run_start - 1] if run_start > 0 else None
        following = selected[run_end] if run_end < len(selected) else None
        if (
            previous is None
            or following is None
            or previous.token_end >= following.token_start
        ):
            run_start = run_end
            continue

        left_boundary = previous.token_end
        right_boundary = following.token_start
        available_tokens = right_boundary - left_boundary
        unresolved_indices = list(range(run_start, run_end))
        if available_tokens < len(unresolved_indices):
            run_start = run_end
            continue

        weights = [
            max(1, len(candidate_lines[index].line_tokens))
            for index in unresolved_indices
        ]
        total_weight = max(1, sum(weights))
        consumed_weight = 0
        token_cursor = left_boundary

        for index, weight in zip(unresolved_indices, weights, strict=True):
            token_start = token_cursor
            consumed_weight += weight
            token_end = left_boundary + round(
                available_tokens * consumed_weight / total_weight
            )
            token_end = max(token_start + 1, min(right_boundary, token_end))
            if index == unresolved_indices[-1]:
                token_end = right_boundary

            raw_span = candidate_region_for_tokens(
                block_tokens,
                token_start=token_start,
                token_end=token_end,
            )
            if raw_span is None:
                token_cursor = token_end
                continue

            relative_start, relative_end = raw_span
            if index == unresolved_indices[0]:
                relative_start = previous.raw_end
            if index == unresolved_indices[-1]:
                relative_end = following.raw_start
            markdown_slice = _markdown_slice_for_relative_span(
                fragment_start=fragment_start,
                fragment_text=fragment_text,
                relative_start=relative_start,
                relative_end=relative_end,
            )
            if markdown_slice is not None:
                line_region = line_region_from_candidate(
                    candidate_lines[index],
                    mode="interpolated",
                )
                slices.append((line_region, *markdown_slice))
            token_cursor = token_end

        run_start = run_end

    return slices


def _split_markdown_fragment_by_lines(
    *,
    fragment_start: int,
    fragment_text: str,
    line_regions: list[dict[str, Any]],
    pdf_lines_by_index: dict[int, dict[str, Any]],
) -> list[tuple[dict[str, Any], int, int, str]]:
    """Split a multiline markdown fragment using raw PDF line text as anchors."""
    if len(line_regions) <= 1:
        if not line_regions:
            return []
        return [
            (
                line_regions[0],
                fragment_start,
                fragment_start + len(fragment_text),
                fragment_text,
            )
        ]

    ordered_regions = _ordered_unique_line_regions(line_regions)
    if not ordered_regions:
        return []

    block_tokens = _normalize_tokens_with_spans(fragment_text)
    block_values = _token_values(block_tokens)
    if not block_tokens:
        return []

    candidate_lines = [
        _candidate_line_for_region(
            region,
            line_offset=index,
            pdf_lines_by_index=pdf_lines_by_index,
        )
        for index, region in enumerate(ordered_regions)
    ]
    candidates_by_line = [
        _line_span_candidates_for_selection(
            candidate_line,
            line_offset=index,
            block_tokens=block_tokens,
            block_values=block_values,
        )
        for index, candidate_line in enumerate(candidate_lines)
    ]
    selected = select_monotonic_line_candidates(candidates_by_line)
    slices: list[tuple[dict[str, Any], int, int, str]] = []

    for candidate_line, candidate in zip(candidate_lines, selected, strict=True):
        if candidate is None:
            continue
        markdown_slice = _markdown_slice_for_token_span(
            fragment_start=fragment_start,
            fragment_text=fragment_text,
            token_start=candidate.token_start,
            token_end=candidate.token_end,
            block_tokens=block_tokens,
        )
        if markdown_slice is None:
            continue
        line_region = line_region_from_candidate(
            candidate_line,
            mode=candidate.mode,
        )
        slices.append((line_region, *markdown_slice))

    slices.extend(
        _interpolate_bounded_line_slices(
            fragment_start=fragment_start,
            fragment_text=fragment_text,
            block_tokens=block_tokens,
            candidate_lines=candidate_lines,
            selected=selected,
        )
    )
    slices.sort(
        key=lambda item: (item[1], item[2], _line_region_sort_key(item[0]))
    )

    return slices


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
        fragment_start, _fragment_end, fragment_text = trimmed
        line_regions = [lr for lr in frag.line_regions if isinstance(lr, dict)]
        split_fragments = _split_markdown_fragment_by_lines(
            fragment_start=fragment_start,
            fragment_text=fragment_text,
            line_regions=line_regions,
            pdf_lines_by_index=line_records_by_index,
        )
        for lr, line_fragment_start, line_fragment_end, line_fragment_text in split_fragments:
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
            dedupe_key = (
                line_fragment_start,
                line_fragment_end,
                str(match_mode or ""),
            )
            seen = fragment_seen_by_line.setdefault(global_line_index, set())
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            if isinstance(match_mode, str) and match_mode not in line_record["match_modes"]:
                line_record["match_modes"].append(match_mode)

            line_record["markdown_fragments"].append(
                {
                    "text": line_fragment_text,
                    "markdown_offsets": {
                        "start": line_fragment_start,
                        "end": line_fragment_end,
                    },
                    "sentence_indices": _sentence_indices_for_span(
                        sentences_spans,
                        line_fragment_start,
                        line_fragment_end,
                    ),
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

    # Count mapped lines.
    mapped_line_count = sum(1 for line in lines if line.get("markdown_fragments"))
    total_line_count = len(lines)

    return {
        "version": SELECTION_ALIGNMENT_VERSION,
        "source_hashes": source_hashes,
        "lines": lines,
        "build_summary": {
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
