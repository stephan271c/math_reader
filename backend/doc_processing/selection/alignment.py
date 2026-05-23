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
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from doc_processing.layout.fragment_alignment import build_page_fragment_spans
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.layout.geometry import _bbox_index_with_pdf_page_bboxes
from doc_processing.layout.layout_region_types import (
    CandidateLine,
    DocumentFragmentSpan,
    LineSpanCandidate,
)
from doc_processing.layout.fragment_alignment import (
    line_region_from_candidate,
    line_span_candidates_for_window,
    select_monotonic_line_candidates,
)
from doc_processing.layout.pdf_line_index import (
    iter_pdf_line_index_pages,
    normalize_geometry_match_text,
)
from doc_processing.markdown.parsing import (
    MarkdownSentenceSpan,
    split_markdown_sentences,
)
from doc_processing.matching.tokens import (
    NormalizedToken,
    normalize_tokens_with_spans,
    raw_span_for_token_range,
    token_values,
)
from doc_processing.text_spans import TextSpan, spans_overlap, trim_text_span

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

SELECTION_ALIGNMENT_VERSION = 6
SELECTION_ALIGNMENT_SHARD_VERSION = 1


@dataclass(frozen=True, slots=True)
class SelectionAlignmentPageShard:
    page_index: int
    alignment_json: dict[str, Any]
    source_hashes: dict[str, str | None]
    pdf_line_count: int
    mapped_line_count: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    confidence: str | None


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


def _raw_ocr_pages(payload: dict[str, Any] | list[Any]) -> list[Any]:
    if isinstance(payload, dict):
        raw_pages = payload.get("pages")
    else:
        raw_pages = payload
    return raw_pages if isinstance(raw_pages, list) else []


def _ocr_page_block_counts(raw_pages: list[Any]) -> list[int]:
    counts: list[int] = []
    for page in raw_pages:
        if not isinstance(page, list):
            counts.append(0)
            continue
        count = 0
        for raw_block in page:
            if not isinstance(raw_block, dict):
                continue
            content = raw_block.get("content")
            if isinstance(content, str) and content.strip():
                count += 1
        counts.append(count)
    return counts


def _bbox_index_for_page(
    *,
    document_id: str,
    raw_pages: list[Any],
    page_index: int,
    global_block_start: int,
) -> dict[str, Any] | None:
    if page_index >= len(raw_pages):
        return {
            "paper_id": document_id,
            "bbox_file": None,
            "blocks": [],
            "tag_to_blocks": {},
            "paren_eq_to_blocks": {},
            "page_to_blocks": {page_index: []},
            "block_position_in_page": {},
        }

    page = raw_pages[page_index]
    if not isinstance(page, list):
        return None

    blocks: list[dict[str, Any]] = []
    page_to_blocks: dict[int, list[int]] = {page_index: []}
    block_position_in_page: dict[int, int] = {}
    global_block_index = global_block_start

    for page_seq, raw_block in enumerate(page):
        if not isinstance(raw_block, dict):
            continue
        content = raw_block.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        block = {
            "paper_id": document_id,
            "page_index": page_index,
            "page_block_seq": page_seq,
            "block_index": raw_block.get("index", page_seq),
            "global_block_index": global_block_index,
            "label": raw_block.get("label"),
            "native_label": raw_block.get("native_label"),
            "bbox_2d": raw_block.get("bbox_2d"),
            "polygon": raw_block.get("polygon"),
            "content": content,
            "norm": normalize_geometry_match_text(content),
        }
        page_to_blocks[page_index].append(len(blocks))
        block_position_in_page[global_block_index] = len(blocks)
        blocks.append(block)
        global_block_index += 1

    return {
        "paper_id": document_id,
        "bbox_file": None,
        "blocks": blocks,
        "tag_to_blocks": {},
        "paren_eq_to_blocks": {},
        "page_to_blocks": page_to_blocks,
        "block_position_in_page": block_position_in_page,
    }


def _markdown_line_number_for_char_offset(
    markdown_text: str,
    offset: int,
    *,
    is_end_offset: bool = False,
) -> int:
    if not markdown_text:
        return 1

    clamped = max(0, min(offset, len(markdown_text)))
    if is_end_offset and clamped > 0:
        clamped -= 1
        while clamped > 0 and markdown_text[clamped] == "\n":
            clamped -= 1
    return markdown_text.count("\n", 0, clamped) + 1


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------


def _trimmed_markdown_slice(
    markdown_text: str, start: int, end: int
) -> tuple[int, int, str] | None:
    trimmed = trim_text_span(markdown_text, start, end)
    if trimmed is None:
        return None
    span, text = trimmed
    return span.start, span.end, text


def _sentence_indices_for_span(
    sentence_spans: list[MarkdownSentenceSpan],
    start: int,
    end: int,
) -> list[int]:
    return [
        sentence.sentence_index
        for sentence in sentence_spans
        if spans_overlap(TextSpan(sentence.start, sentence.end), TextSpan(start, end))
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
    raw_span = raw_span_for_token_range(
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
    trimmed = trim_text_span(fragment_text, relative_start, relative_end)
    if trimmed is None:
        return None
    span, text = trimmed
    return fragment_start + span.start, fragment_start + span.end, text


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

            raw_span = raw_span_for_token_range(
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

    block_tokens = normalize_tokens_with_spans(
        fragment_text, normalize_geometry_match_text
    )
    block_values = token_values(block_tokens)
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
    slices.sort(key=lambda item: (item[1], item[2], _line_region_sort_key(item[0])))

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


def _apply_fragment_spans_to_line_records(
    *,
    markdown_text: str,
    sentence_spans: list[MarkdownSentenceSpan],
    fragment_spans: list[DocumentFragmentSpan],
    line_records_by_index: dict[int, dict[str, Any]],
) -> None:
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
        for (
            lr,
            line_fragment_start,
            line_fragment_end,
            line_fragment_text,
        ) in split_fragments:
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

            if (
                isinstance(match_mode, str)
                and match_mode not in line_record["match_modes"]
            ):
                line_record["match_modes"].append(match_mode)

            line_record["markdown_fragments"].append(
                {
                    "text": line_fragment_text,
                    "markdown_offsets": {
                        "start": line_fragment_start,
                        "end": line_fragment_end,
                    },
                    "sentence_indices": _sentence_indices_for_span(
                        sentence_spans,
                        line_fragment_start,
                        line_fragment_end,
                    ),
                    "page_index": lr.get("page_index"),
                    "block_index": lr.get("block_index"),
                    "line_index": lr.get("line_index"),
                    "global_line_index": global_line_index,
                    "match_mode": match_mode,
                    "geometry_relation": lr.get("geometry_relation"),
                    "block_region": frag.block_region
                    if isinstance(frag.block_region, dict)
                    else {},
                }
            )


def _finalize_line_records(
    line_records_by_index: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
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
    return lines


def _page_window_from_lines(
    *,
    markdown_text: str,
    lines: list[dict[str, Any]],
) -> tuple[int | None, int | None, int | None, int | None, str | None, int]:
    starts: list[int] = []
    ends: list[int] = []
    mapped_line_count = 0

    for line in lines:
        fragments = line.get("markdown_fragments")
        if not isinstance(fragments, list):
            continue
        line_had_mapping = False
        for fragment in fragments:
            if not isinstance(fragment, dict):
                continue
            offsets = fragment.get("markdown_offsets")
            if not isinstance(offsets, dict):
                continue
            start = offsets.get("start")
            end = offsets.get("end")
            if isinstance(start, int) and isinstance(end, int) and end >= start:
                starts.append(start)
                ends.append(end)
                line_had_mapping = True
        if line_had_mapping:
            mapped_line_count += 1

    if not starts or not ends:
        return None, None, None, None, None, mapped_line_count

    confidence = (
        "high"
        if mapped_line_count >= 5 or mapped_line_count / max(len(lines), 1) >= 0.5
        else "medium"
    )
    start_offset = min(starts)
    end_offset = max(ends)
    return (
        start_offset,
        end_offset,
        _markdown_line_number_for_char_offset(
            markdown_text,
            start_offset,
            is_end_offset=False,
        ),
        _markdown_line_number_for_char_offset(
            markdown_text,
            end_offset,
            is_end_offset=True,
        ),
        confidence,
        mapped_line_count,
    )


def _line_region_matcher(
    pdf_line_index: dict[str, Any] | None,
):
    return lambda text, bbox_regions: line_span_matcher(
        text,
        pdf_line_index,
        bbox_regions=bbox_regions,
    )


def line_span_matcher(
    text: str,
    pdf_line_index: dict[str, Any] | None,
    *,
    bbox_regions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    from doc_processing.layout.layout_regions import match_text_to_line_regions

    return match_text_to_line_regions(
        text,
        pdf_line_index,
        bbox_regions=bbox_regions,
        topk=1,
    )


def iter_selection_alignment_page_shards(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
) -> Iterator[SelectionAlignmentPageShard]:
    """Yield page-sharded selection alignment JSON payloads.

    Each yielded shard stores the same line shape used by the legacy full
    document index, scoped to one physical PDF page.
    """
    source_hashes = _build_source_hashes(markdown_text, ocr_blocks, source_pdf)
    sentences_spans = split_markdown_sentences(markdown_text)
    raw_pages = _raw_ocr_pages(ocr_blocks)
    page_block_counts = _ocr_page_block_counts(raw_pages)
    page_block_starts: list[int] = []
    running_block_count = 0
    for count in page_block_counts:
        page_block_starts.append(running_block_count)
        running_block_count += count

    pdf_page_indexes: set[int] = set()
    markdown_cursor = 0
    yielded_pages: set[int] = set()

    for pdf_line_index in iter_pdf_line_index_pages(source_pdf):
        page_meta = pdf_line_index.get("pages", [{}])[0]
        page_index = int(page_meta.get("page_index", 0))
        pdf_page_indexes.add(page_index)
        yielded_pages.add(page_index)
        bbox_index = _bbox_index_for_page(
            document_id=document_id,
            raw_pages=raw_pages,
            page_index=page_index,
            global_block_start=page_block_starts[page_index]
            if page_index < len(page_block_starts)
            else running_block_count,
        )
        bbox_index = _bbox_index_with_pdf_page_bboxes(bbox_index, pdf_line_index)
        fragment_spans, markdown_cursor = build_page_fragment_spans(
            document_markdown=markdown_text,
            bbox_index=bbox_index,
            pdf_line_index=pdf_line_index,
            page_index=page_index,
            start_cursor=markdown_cursor,
            line_region_matcher=_line_region_matcher(pdf_line_index),
        )
        yield _build_page_shard_from_parts(
            document_id=document_id,
            page_index=page_index,
            source_hashes=source_hashes,
            markdown_text=markdown_text,
            sentence_spans=sentences_spans,
            pdf_line_index=pdf_line_index,
            fragment_spans=fragment_spans,
        )

    if not pdf_page_indexes and raw_pages:
        for page_index in range(len(raw_pages)):
            yielded_pages.add(page_index)
            bbox_index = _bbox_index_for_page(
                document_id=document_id,
                raw_pages=raw_pages,
                page_index=page_index,
                global_block_start=page_block_starts[page_index],
            )
            fragment_spans, markdown_cursor = build_page_fragment_spans(
                document_markdown=markdown_text,
                bbox_index=bbox_index,
                pdf_line_index=None,
                page_index=page_index,
                start_cursor=markdown_cursor,
            )
            yield _build_page_shard_from_parts(
                document_id=document_id,
                page_index=page_index,
                source_hashes=source_hashes,
                markdown_text=markdown_text,
                sentence_spans=sentences_spans,
                pdf_line_index=None,
                fragment_spans=fragment_spans,
            )

    for page_index in range(len(raw_pages)):
        if page_index in yielded_pages:
            continue
        bbox_index = _bbox_index_for_page(
            document_id=document_id,
            raw_pages=raw_pages,
            page_index=page_index,
            global_block_start=page_block_starts[page_index],
        )
        fragment_spans, markdown_cursor = build_page_fragment_spans(
            document_markdown=markdown_text,
            bbox_index=bbox_index,
            pdf_line_index=None,
            page_index=page_index,
            start_cursor=markdown_cursor,
        )
        yield _build_page_shard_from_parts(
            document_id=document_id,
            page_index=page_index,
            source_hashes=source_hashes,
            markdown_text=markdown_text,
            sentence_spans=sentences_spans,
            pdf_line_index=None,
            fragment_spans=fragment_spans,
        )


def _build_page_shard_from_parts(
    *,
    document_id: str,
    page_index: int,
    source_hashes: dict[str, str | None],
    markdown_text: str,
    sentence_spans: list[MarkdownSentenceSpan],
    pdf_line_index: dict[str, Any] | None,
    fragment_spans: list[DocumentFragmentSpan],
) -> SelectionAlignmentPageShard:
    line_records_by_index: dict[int, dict[str, Any]] = {}
    if pdf_line_index:
        for line in pdf_line_index.get("lines", []):
            if not isinstance(line, dict):
                continue
            global_line_index = line.get("global_line_index")
            if not isinstance(global_line_index, int):
                continue
            line_records_by_index[global_line_index] = _line_record_from_pdf_line(line)

    _apply_fragment_spans_to_line_records(
        markdown_text=markdown_text,
        sentence_spans=sentence_spans,
        fragment_spans=fragment_spans,
        line_records_by_index=line_records_by_index,
    )
    lines = _finalize_line_records(line_records_by_index)
    (
        markdown_start_offset,
        markdown_end_offset,
        markdown_start_line,
        markdown_end_line,
        confidence,
        mapped_line_count,
    ) = _page_window_from_lines(markdown_text=markdown_text, lines=lines)

    return SelectionAlignmentPageShard(
        page_index=page_index,
        alignment_json={
            "version": SELECTION_ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
            "document_id": document_id,
            "page_index": page_index,
            "source_hashes": source_hashes,
            "lines": lines,
            "build_summary": {
                "line_count": len(lines),
                "mapped_line_count": mapped_line_count,
            },
        },
        source_hashes=source_hashes,
        pdf_line_count=len(lines),
        mapped_line_count=mapped_line_count,
        markdown_start_offset=markdown_start_offset,
        markdown_end_offset=markdown_end_offset,
        markdown_start_line=markdown_start_line,
        markdown_end_line=markdown_end_line,
        confidence=confidence,
    )


def _build_selection_alignment_index_from_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
) -> dict[str, Any]:
    source_hashes = _build_source_hashes(markdown_text, ocr_blocks, source_pdf)
    sentences_spans = split_markdown_sentences(markdown_text)
    layout_context = build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )
    fragment_spans: list[DocumentFragmentSpan] = (
        layout_context.region_resolver.document_fragment_spans
    )
    line_records_by_index: dict[int, dict[str, Any]] = {}
    if layout_context.region_resolver.pdf_line_index:
        for line in layout_context.region_resolver.pdf_line_index.get("lines", []):
            if not isinstance(line, dict):
                continue
            global_line_index = line.get("global_line_index")
            if not isinstance(global_line_index, int):
                continue
            line_records_by_index[global_line_index] = _line_record_from_pdf_line(line)

    _apply_fragment_spans_to_line_records(
        markdown_text=markdown_text,
        sentence_spans=sentences_spans,
        fragment_spans=fragment_spans,
        line_records_by_index=line_records_by_index,
    )
    lines = _finalize_line_records(line_records_by_index)
    return {
        "version": SELECTION_ALIGNMENT_VERSION,
        "source_hashes": source_hashes,
        "lines": lines,
        "build_summary": {
            "line_count": len(lines),
            "mapped_line_count": sum(
                1 for line in lines if line.get("markdown_fragments")
            ),
        },
    }


def build_selection_alignment_index(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
) -> dict[str, Any]:
    """Build a legacy full-document selection alignment JSON index."""
    if (
        build_document_layout_context.__module__
        != "doc_processing.layout.document_layout"
    ):
        return _build_selection_alignment_index_from_layout_context(
            document_id=document_id,
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
        )

    source_hashes = _build_source_hashes(markdown_text, ocr_blocks, source_pdf)
    shards = list(
        iter_selection_alignment_page_shards(
            document_id=document_id,
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
        )
    )
    lines = [
        line
        for shard in sorted(shards, key=lambda item: item.page_index)
        for line in shard.alignment_json.get("lines", [])
        if isinstance(line, dict)
    ]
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


def page_shards_from_selection_alignment_index(
    *,
    document_id: str,
    markdown_text: str,
    alignment: dict[str, Any],
) -> list[SelectionAlignmentPageShard]:
    source_hashes = alignment.get("source_hashes")
    if not isinstance(source_hashes, dict):
        source_hashes = {}
    lines = alignment.get("lines")
    if not isinstance(lines, list):
        return []

    lines_by_page: dict[int, list[dict[str, Any]]] = {}
    for line in lines:
        if not isinstance(line, dict):
            continue
        page_index = line.get("page_index")
        if not isinstance(page_index, int):
            continue
        lines_by_page.setdefault(page_index, []).append(line)

    shards: list[SelectionAlignmentPageShard] = []
    for page_index, page_lines in sorted(lines_by_page.items()):
        page_lines = sorted(
            page_lines,
            key=lambda line: (
                line.get("global_line_index", -1),
                line.get("line_index", -1),
            ),
        )
        (
            markdown_start_offset,
            markdown_end_offset,
            markdown_start_line,
            markdown_end_line,
            confidence,
            mapped_line_count,
        ) = _page_window_from_lines(markdown_text=markdown_text, lines=page_lines)
        shard_json = {
            "version": SELECTION_ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": int(
                alignment.get("version") or SELECTION_ALIGNMENT_VERSION
            ),
            "document_id": document_id,
            "page_index": page_index,
            "source_hashes": source_hashes,
            "lines": page_lines,
            "build_summary": {
                "line_count": len(page_lines),
                "mapped_line_count": mapped_line_count,
            },
        }
        shards.append(
            SelectionAlignmentPageShard(
                page_index=page_index,
                alignment_json=shard_json,
                source_hashes=source_hashes,
                pdf_line_count=len(page_lines),
                mapped_line_count=mapped_line_count,
                markdown_start_offset=markdown_start_offset,
                markdown_end_offset=markdown_end_offset,
                markdown_start_line=markdown_start_line,
                markdown_end_line=markdown_end_line,
                confidence=confidence,
            )
        )
    return shards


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
