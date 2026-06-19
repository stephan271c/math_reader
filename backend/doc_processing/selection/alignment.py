"""Selection alignment page-shard builder.

Builds per-page JSON shards that map rendered PDF line geometry to OCR markdown
fragments. Runtime caches are stored as ``DocumentAlignmentPage`` rows and used
by the selection resolution endpoint to convert raw EmbedPDF selection rects to
OCR markdown where alignment exists, while preserving raw PDF line text for
unmapped lines.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard, TypedDict

import pymupdf

from doc_processing.layout.fragment_interpolation import line_region_from_candidate
from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
    build_selection_page_geometry_bbox_index,
    retained_ocr_block_starts_by_page,
)
from doc_processing.layout.fragment_span_builder import (
    build_pdf_backed_page_fragment_spans,
)
from doc_processing.layout.layout_region_types import (
    CandidateLine,
    DocumentFragmentSpan,
    LineSpanCandidate,
    LineRegion,
    PdfRegion,
)
from doc_processing.layout.line_candidate_selection import (
    select_monotonic_line_candidates,
)
from doc_processing.layout.line_span_candidates import line_span_candidates_for_window
from doc_processing.layout.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    build_pdf_page_line_index,
    normalize_geometry_match_text,
)
from doc_processing.markdown.parsing import split_markdown_sentences  # noqa: F401
from doc_processing.matching.tokens import (
    TokenWindow,
    TokenizedText,
)
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
)
from doc_processing.selection.shards import (
    SELECTION_ALIGNMENT_SHARD_VERSION,
    SELECTION_ALIGNMENT_VERSION,
    SelectionAlignmentFragmentJson,
    SelectionAlignmentLineJson,
    SelectionAlignmentPageShard,
    SelectionAlignmentPageShardJson,
)
from doc_processing.text_spans import TextSlice, TextSpan, trim_text_span

logger = logging.getLogger(__name__)


class SelectionAlignmentBuildInvariantError(ValueError):
    """Selection alignment build parts violated the serializer contract."""


class _BuiltSelectionAlignmentLineJson(TypedDict):
    page_index: int
    bbox_2d: list[float]
    global_line_index: int
    block_index: int
    line_index: int
    text: str
    markdown_fragments: list[SelectionAlignmentFragmentJson]
    match_modes: list[str]


@dataclass(frozen=True, slots=True)
class _LineMarkdownSlice:
    region: LineRegion
    slice: TextSlice


@dataclass(frozen=True, slots=True)
class _PageMarkdownWindow:
    start_offset: int | None
    end_offset: int | None
    start_line: int | None
    end_line: int | None
    confidence: str | None
    mapped_line_count: int


@dataclass(frozen=True, slots=True)
class _PdfLineRecordLookup:
    page_index: int
    line_records_by_index: dict[int, _BuiltSelectionAlignmentLineJson]
    pdf_lines_by_index: dict[int, PdfLine]

    def required_line_key(self, region: LineRegion) -> int:
        global_line_index = region.get("global_line_index", _MISSING_GLOBAL_LINE_INDEX)
        if not _is_non_bool_int(global_line_index):
            key_context = (
                "<missing>"
                if global_line_index is _MISSING_GLOBAL_LINE_INDEX
                else repr(global_line_index)
            )
            raise SelectionAlignmentBuildInvariantError(
                "PDF-backed selection alignment shard for page "
                f"{self.page_index} has malformed global_line_index {key_context}."
            )
        if global_line_index not in self.line_records_by_index:
            raise SelectionAlignmentBuildInvariantError(
                "PDF-backed selection alignment shard for page "
                f"{self.page_index} referenced missing PDF line {global_line_index}."
            )
        return global_line_index

    def pdf_line_for_region(self, region: LineRegion) -> PdfLine:
        global_line_index = _line_key_from_region(region)
        line = (
            self.pdf_lines_by_index.get(global_line_index)
            if global_line_index is not None
            else None
        )
        if line is None:
            raise SelectionAlignmentBuildInvariantError(
                "PDF-backed selection alignment line region referenced a missing PDF line."
            )
        return line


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
# Markdown and line-region helpers
# ---------------------------------------------------------------------------


def _trimmed_markdown_slice(
    markdown_text: str, start: int, end: int
) -> TextSlice | None:
    trimmed = trim_text_span(markdown_text, start, end)
    if trimmed is None:
        return None
    span, text = trimmed
    return TextSlice(span=span, text=text)


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _line_key_from_region(region: LineRegion) -> int | None:
    global_line_index = region.get("global_line_index")
    return global_line_index if _is_non_bool_int(global_line_index) else None


_MISSING_GLOBAL_LINE_INDEX = object()


def _line_region_sort_key(region: LineRegion) -> tuple[int, int, int, int]:
    return (
        region.get("page_index", -1),
        region.get("global_line_index", -1),
        region.get("block_index", -1),
        region.get("line_index", -1),
    )


def _line_region_text(
    region: LineRegion,
    pdf_lines_by_index: dict[int, PdfLine],
) -> str:
    global_line_index = _line_key_from_region(region)
    if global_line_index is not None:
        line = pdf_lines_by_index.get(global_line_index)
        if line is not None:
            text = line.text
            if text.strip():
                return text
    return str(region.get("text_excerpt") or "")


def _ordered_unique_line_regions(
    line_regions: Sequence[LineRegion],
) -> list[LineRegion]:
    ordered_regions: list[LineRegion] = []
    seen: set[int] = set()

    for region in sorted(line_regions, key=_line_region_sort_key):
        global_line_index = _line_key_from_region(region)
        if global_line_index is None or global_line_index in seen:
            continue
        seen.add(global_line_index)
        ordered_regions.append(region)

    return ordered_regions


def _line_for_region(
    region: LineRegion,
    line_lookup: _PdfLineRecordLookup,
) -> PdfLine:
    line = line_lookup.pdf_line_for_region(region)

    text = _line_region_text(region, line_lookup.pdf_lines_by_index)
    if text == line.text:
        return line
    return PdfLine(
        page_index=line.page_index,
        block_index=line.block_index,
        line_index=line.line_index,
        global_line_index=line.global_line_index,
        bbox_2d=line.bbox_2d,
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def _candidate_line_for_region(
    region: LineRegion,
    *,
    line_offset: int,
    line_lookup: _PdfLineRecordLookup,
) -> CandidateLine:
    return CandidateLine(
        line=_line_for_region(region, line_lookup),
        group_index=0,
        line_index_in_group=line_offset,
        spatial_score=1.0,
        geometry_relation=str(region.get("geometry_relation") or "line_region"),
    )


def _line_span_candidates_for_selection(
    candidate_line: CandidateLine,
    *,
    line_offset: int,
    token_window: TokenWindow,
) -> list[LineSpanCandidate]:
    """Candidate policy for splitting a shard fragment back onto PDF lines.

    This second pass is stricter than block-window alignment for fuzzy matches
    and allows gapped-edge candidates because the fragment is already bounded by
    an earlier page/block alignment decision.
    """
    candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=line_offset,
        token_window=token_window,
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
    fragment: TextSlice,
    token_window: TokenWindow,
    token_start: int,
    token_end: int,
) -> TextSlice | None:
    raw_span = token_window.raw_span_for_absolute_strict(token_start, token_end)
    if raw_span is None:
        return None

    relative_start, relative_end = raw_span
    return _markdown_slice_for_relative_span(
        fragment=fragment,
        relative_start=relative_start,
        relative_end=relative_end,
    )


def _markdown_slice_for_relative_span(
    *,
    fragment: TextSlice,
    relative_start: int,
    relative_end: int,
) -> TextSlice | None:
    trimmed = trim_text_span(fragment.text, relative_start, relative_end)
    if trimmed is None:
        return None
    span, text = trimmed
    return TextSlice(
        span=TextSpan(
            start=fragment.start + span.start,
            end=fragment.start + span.end,
        ),
        text=text,
    )


# ---------------------------------------------------------------------------
# Fragment-to-line-record attachment
# ---------------------------------------------------------------------------


def _interpolate_bounded_line_slices(
    *,
    fragment: TextSlice,
    token_window: TokenWindow,
    candidate_lines: list[CandidateLine],
    selected: list[LineSpanCandidate | None],
) -> list[_LineMarkdownSlice]:
    """Fill only unresolved line slices bounded by mapped neighbors.

    Unbounded runs deliberately remain unmapped so runtime resolution can fall
    back to raw PDF text for those edges.
    """
    slices: list[_LineMarkdownSlice] = []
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

            raw_span = token_window.raw_span_for_absolute_strict(token_start, token_end)
            if raw_span is None:
                token_cursor = token_end
                continue

            relative_start, relative_end = raw_span
            if index == unresolved_indices[0]:
                relative_start = previous.raw_end
            if index == unresolved_indices[-1]:
                relative_end = following.raw_start
            markdown_slice = _markdown_slice_for_relative_span(
                fragment=fragment,
                relative_start=relative_start,
                relative_end=relative_end,
            )
            if markdown_slice is not None:
                line_region = line_region_from_candidate(
                    candidate_lines[index],
                    mode="interpolated",
                )
                slices.append(
                    _LineMarkdownSlice(region=line_region, slice=markdown_slice)
                )
            token_cursor = token_end

        run_start = run_end

    return slices


def _split_multiline_fragment_by_pdf_lines(
    *,
    fragment: TextSlice,
    line_regions: Sequence[LineRegion],
    line_lookup: _PdfLineRecordLookup,
) -> list[_LineMarkdownSlice]:
    """Split a multiline markdown fragment using raw PDF line text as anchors."""
    if len(line_regions) <= 1:
        if not line_regions:
            return []
        return [
            _LineMarkdownSlice(
                region=line_regions[0],
                slice=fragment,
            )
        ]

    ordered_regions = _ordered_unique_line_regions(line_regions)
    if not ordered_regions:
        return []

    tokenized_fragment = TokenizedText.from_text(
        fragment.text, normalize_geometry_match_text
    )
    token_window = tokenized_fragment.full_window
    if not token_window.has_tokens:
        return []

    candidate_lines = [
        _candidate_line_for_region(
            region,
            line_offset=index,
            line_lookup=line_lookup,
        )
        for index, region in enumerate(ordered_regions)
    ]
    candidates_by_line = [
        _line_span_candidates_for_selection(
            candidate_line,
            line_offset=index,
            token_window=token_window,
        )
        for index, candidate_line in enumerate(candidate_lines)
    ]
    monotonic_mapping = select_monotonic_line_candidates(candidates_by_line)
    slices: list[_LineMarkdownSlice] = []

    for candidate_line, candidate in zip(
        candidate_lines, monotonic_mapping, strict=True
    ):
        if candidate is None:
            continue
        markdown_slice = _markdown_slice_for_token_span(
            fragment=fragment,
            token_window=token_window,
            token_start=candidate.token_start,
            token_end=candidate.token_end,
        )
        if markdown_slice is None:
            continue
        line_region = line_region_from_candidate(
            candidate_line,
            mode=candidate.mode,
        )
        slices.append(_LineMarkdownSlice(region=line_region, slice=markdown_slice))

    slices.extend(
        _interpolate_bounded_line_slices(
            fragment=fragment,
            token_window=token_window,
            candidate_lines=candidate_lines,
            selected=monotonic_mapping,
        )
    )
    slices.sort(
        key=lambda item: (
            item.slice.start,
            item.slice.end,
            _line_region_sort_key(item.region),
        )
    )

    return slices


def _line_record_from_pdf_line(line: PdfLine) -> _BuiltSelectionAlignmentLineJson:
    return {
        "global_line_index": line.global_line_index,
        "page_index": line.page_index,
        "block_index": line.block_index,
        "line_index": line.line_index,
        "bbox_2d": line.bbox_2d.to_list(),
        "text": line.text,
        "markdown_fragments": [],
        "match_modes": [],
    }


def _attach_fragment_spans_to_pdf_line_records(
    *,
    markdown_text: str,
    fragment_spans: list[DocumentFragmentSpan],
    line_records_by_index: dict[int, _BuiltSelectionAlignmentLineJson],
    pdf_lines_by_index: dict[int, PdfLine],
    page_index: int,
) -> None:
    """Attach markdown offsets to page line records without changing shard shape."""
    fragment_seen_by_line: dict[int, set[tuple[int, int, str]]] = {
        line_index: set() for line_index in line_records_by_index
    }
    line_lookup = _PdfLineRecordLookup(
        page_index=page_index,
        line_records_by_index=line_records_by_index,
        pdf_lines_by_index=pdf_lines_by_index,
    )

    for frag in fragment_spans:
        line_regions = [lr for lr in frag.line_regions if isinstance(lr, dict)]
        # Validate before splitting because OCR-tolerant helpers below drop
        # malformed keys that are invariant failures for PDF-backed shards.
        for lr in line_regions:
            line_lookup.required_line_key(lr)
        fragment = _trimmed_markdown_slice(markdown_text, frag.start, frag.end)
        if fragment is None:
            continue
        split_fragments = _split_multiline_fragment_by_pdf_lines(
            fragment=fragment,
            line_regions=line_regions,
            line_lookup=line_lookup,
        )
        for line_fragment in split_fragments:
            global_line_index = line_lookup.required_line_key(line_fragment.region)
            line_record = line_records_by_index[global_line_index]
            markdown_slice = line_fragment.slice

            match_mode = line_fragment.region.get("match_mode")
            dedupe_key = (
                markdown_slice.start,
                markdown_slice.end,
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
                    "markdown_offsets": {
                        "start": markdown_slice.start,
                        "end": markdown_slice.end,
                    },
                }
            )


def _finalize_line_records(
    line_records_by_index: dict[int, _BuiltSelectionAlignmentLineJson],
) -> list[SelectionAlignmentLineJson]:
    lines: list[SelectionAlignmentLineJson] = []
    for line_index in sorted(line_records_by_index):
        record = line_records_by_index[line_index]
        record["markdown_fragments"].sort(
            key=lambda item: (
                item.get("markdown_offsets", {}).get("start", 0),
                item.get("markdown_offsets", {}).get("end", 0),
            )
        )
        record["match_modes"] = sorted(record["match_modes"])
        finalized_record: SelectionAlignmentLineJson = {
            "global_line_index": record["global_line_index"],
            "page_index": record["page_index"],
            "block_index": record["block_index"],
            "line_index": record["line_index"],
            "bbox_2d": record["bbox_2d"],
            "text": record["text"],
            "markdown_fragments": record["markdown_fragments"],
            "match_modes": record["match_modes"],
        }
        lines.append(finalized_record)
    return lines


def _page_window_from_lines(
    *,
    markdown_text: str,
    lines: list[SelectionAlignmentLineJson],
) -> _PageMarkdownWindow:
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
            if _is_non_bool_int(start) and _is_non_bool_int(end) and start < end:
                starts.append(start)
                ends.append(end)
                line_had_mapping = True
        if line_had_mapping:
            mapped_line_count += 1

    if not starts or not ends:
        return _PageMarkdownWindow(
            start_offset=None,
            end_offset=None,
            start_line=None,
            end_line=None,
            confidence=None,
            mapped_line_count=mapped_line_count,
        )

    confidence = (
        "high"
        if mapped_line_count >= 5 or mapped_line_count / max(len(lines), 1) >= 0.5
        else "medium"
    )
    start_offset = min(starts)
    end_offset = max(ends)
    return _PageMarkdownWindow(
        start_offset=start_offset,
        end_offset=end_offset,
        start_line=_markdown_line_number_for_char_offset(
            markdown_text,
            start_offset,
            is_end_offset=False,
        ),
        end_line=_markdown_line_number_for_char_offset(
            markdown_text,
            end_offset,
            is_end_offset=True,
        ),
        confidence=confidence,
        mapped_line_count=mapped_line_count,
    )


# ---------------------------------------------------------------------------
# Page-shard build orchestration
# ---------------------------------------------------------------------------


def _line_region_matcher(
    pdf_line_index: PdfLineIndex,
):
    return lambda text, bbox_regions: line_span_matcher(
        text,
        pdf_line_index,
        bbox_regions=bbox_regions,
    )


def line_span_matcher(
    text: str,
    pdf_line_index: PdfLineIndex,
    *,
    bbox_regions: Sequence[PdfRegion],
) -> list[LineRegion]:
    from doc_processing.layout.layout_regions import match_text_to_line_regions

    return match_text_to_line_regions(
        text,
        pdf_line_index,
        bbox_regions=bbox_regions,
        topk=1,
    )


def _global_block_start_for_page(
    retained_block_starts: list[int],
    page_index: int,
) -> int:
    if page_index < 0 or page_index >= len(retained_block_starts):
        raise SelectionAlignmentBuildInvariantError(
            f"Selection alignment page {page_index} is outside OCR page blocks."
        )
    return retained_block_starts[page_index]


def _open_required_pdf_document(
    *,
    document_id: str,
    source_pdf: bytes,
) -> Any:
    try:
        document = pymupdf.open(stream=source_pdf, filetype="pdf")
    except Exception as exc:
        raise SelectionAlignmentBuildInvariantError(
            f"Selection alignment requires readable source PDF for document_id={document_id!r}."
        ) from exc

    if len(document) == 0:
        document.close()
        raise SelectionAlignmentBuildInvariantError(
            "Selection alignment requires a source PDF with at least one page "
            f"for document_id={document_id!r}."
        )

    return document


def _required_pdf_page_index(
    page_meta: Any,
    *,
    expected_page_index: int,
    document_id: str,
) -> int:
    page_index = page_meta.page_index
    if not _is_non_bool_int(page_index) or page_index != expected_page_index:
        raise SelectionAlignmentBuildInvariantError(
            "Selection alignment PDF page payload has mismatched page_index "
            f"for document_id={document_id!r}: expected={expected_page_index}, "
            f"actual={page_index!r}."
        )
    return page_index


def _iter_required_pdf_line_index_pages(
    *,
    document_id: str,
    document: Any,
) -> Iterator[PdfLineIndex]:
    global_line_index = 0
    for page_index, page in enumerate(document):
        page_line_index, global_line_index = build_pdf_page_line_index(
            page_index=page_index,
            page=page,
            global_line_start=global_line_index,
        )
        page_meta = _required_pdf_page_meta(
            page_line_index,
            expected_page_index=page_index,
            document_id=document_id,
        )
        _required_pdf_page_index(
            page_meta,
            expected_page_index=page_index,
            document_id=document_id,
        )
        yield page_line_index


def _required_pdf_page_meta(
    pdf_line_index: PdfLineIndex,
    *,
    expected_page_index: int,
    document_id: str,
) -> Any:
    pages = pdf_line_index.pages
    if len(pages) != 1:
        raise SelectionAlignmentBuildInvariantError(
            "Selection alignment PDF page payload must contain exactly one page "
            f"for document_id={document_id!r}, page_index={expected_page_index}."
        )
    return pages[0]


def _raise_if_blank_pdf_page_has_ocr_blocks(
    *,
    document_id: str,
    page_index: int,
    pdf_line_index: PdfLineIndex,
    ocr_blocks: OcrBlocksPayload,
) -> None:
    pdf_lines = pdf_line_index.lines
    if pdf_lines or ocr_blocks[page_index] == []:
        return

    raise SelectionAlignmentBuildInvariantError(
        "Selection alignment blank PDF page has non-empty OCR blocks "
        f"for document_id={document_id!r}, page_index={page_index}."
    )


def _build_alignment_shard_for_page(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    page_index: int,
    global_block_start: int,
    source_hashes: AlignmentSourceHashes,
    pdf_line_index: PdfLineIndex,
    markdown_cursor: int,
    markdown_fallback_start: int | None,
) -> tuple[SelectionAlignmentPageShard, int]:
    """Build one page's block-window alignments, then serialize its shard."""
    bbox_index = build_selection_page_geometry_bbox_index(
        document_id,
        ocr_blocks,
        page_index=page_index,
        global_block_start=global_block_start,
    )
    # Fragment-span construction owns the OCR-block/window line-alignment
    # policy; this layer attaches those spans to stable page-shard records.
    fragment_spans, next_markdown_cursor = build_pdf_backed_page_fragment_spans(
        document_markdown=markdown_text,
        bbox_index=bbox_index,
        pdf_line_index=pdf_line_index,
        page_index=page_index,
        start_cursor=markdown_cursor,
        fallback_start=markdown_fallback_start,
        line_region_matcher=_line_region_matcher(pdf_line_index),
    )
    return (
        build_selection_alignment_page_shard_from_fragments(
            document_id=document_id,
            page_index=page_index,
            source_hashes=source_hashes,
            markdown_text=markdown_text,
            pdf_line_index=pdf_line_index,
            fragment_spans=fragment_spans,
        ),
        next_markdown_cursor,
    )


def iter_selection_alignment_page_shards(
    *,
    document_id: str,
    source: AlignmentSourceSnapshot,
) -> Iterator[SelectionAlignmentPageShard]:
    """Yield canonical page-sharded selection alignment JSON payloads.

    Build-time flow:
    1. hash source inputs for currentness validation;
    2. extract rendered PDF line pages from the source PDF;
    3. build a page-local OCR geometry index;
    4. align OCR markdown fragments to candidate PDF lines;
    5. attach fragment offsets to line records and emit shard JSON.
    """
    markdown_text = source.markdown_text
    ocr_blocks = source.ocr_blocks
    source_pdf = source.source_pdf
    source_hashes = source.source_hashes
    retained_block_starts = retained_ocr_block_starts_by_page(ocr_blocks)
    document = _open_required_pdf_document(
        document_id=document_id,
        source_pdf=source_pdf,
    )
    try:
        pdf_page_count = len(document)
        ocr_page_count = len(ocr_blocks)
        if pdf_page_count != ocr_page_count:
            raise SelectionAlignmentBuildInvariantError(
                "Selection alignment PDF/OCR page-count mismatch "
                f"document_id={document_id!r} "
                f"pdf_page_count={pdf_page_count} "
                f"ocr_page_count={ocr_page_count}."
            )

        markdown_cursor = 0
        previous_page_markdown_start: int | None = None

        for page_index, pdf_line_index in enumerate(
            _iter_required_pdf_line_index_pages(
                document_id=document_id,
                document=document,
            )
        ):
            _raise_if_blank_pdf_page_has_ocr_blocks(
                document_id=document_id,
                page_index=page_index,
                pdf_line_index=pdf_line_index,
                ocr_blocks=ocr_blocks,
            )
            page_markdown_start = markdown_cursor
            shard, markdown_cursor = _build_alignment_shard_for_page(
                document_id=document_id,
                markdown_text=markdown_text,
                ocr_blocks=ocr_blocks,
                page_index=page_index,
                global_block_start=_global_block_start_for_page(
                    retained_block_starts,
                    page_index,
                ),
                source_hashes=source_hashes,
                pdf_line_index=pdf_line_index,
                markdown_cursor=markdown_cursor,
                markdown_fallback_start=previous_page_markdown_start,
            )
            previous_page_markdown_start = page_markdown_start
            yield shard
    finally:
        document.close()


def build_selection_alignment_page_shard_from_fragments(
    *,
    document_id: str,
    page_index: int,
    source_hashes: AlignmentSourceHashes,
    markdown_text: str,
    pdf_line_index: PdfLineIndex,
    fragment_spans: list[DocumentFragmentSpan],
) -> SelectionAlignmentPageShard:
    """Serialize fragment spans into the stable selection page-shard contract."""
    line_records_by_index: dict[int, _BuiltSelectionAlignmentLineJson] = {}
    pdf_lines_by_index: dict[int, PdfLine] = {}
    for line in pdf_line_index.lines:
        global_line_index = line.global_line_index
        if not _is_non_bool_int(global_line_index):
            raise SelectionAlignmentBuildInvariantError(
                "Selection alignment PDF line record has malformed global_line_index "
                f"{global_line_index!r} for page {page_index}."
            )
        pdf_lines_by_index[global_line_index] = line
        line_records_by_index[global_line_index] = _line_record_from_pdf_line(line)

    _attach_fragment_spans_to_pdf_line_records(
        markdown_text=markdown_text,
        fragment_spans=fragment_spans,
        line_records_by_index=line_records_by_index,
        pdf_lines_by_index=pdf_lines_by_index,
        page_index=page_index,
    )
    lines = _finalize_line_records(line_records_by_index)
    page_window = _page_window_from_lines(markdown_text=markdown_text, lines=lines)
    alignment_json: SelectionAlignmentPageShardJson = {
        "version": SELECTION_ALIGNMENT_SHARD_VERSION,
        "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
        "document_id": document_id,
        "page_index": page_index,
        "source_hashes": source_hashes.as_alignment_json(),
        "lines": lines,
        "build_summary": {
            "line_count": len(lines),
            "mapped_line_count": page_window.mapped_line_count,
        },
    }

    return SelectionAlignmentPageShard(
        page_index=page_index,
        alignment_json=alignment_json,
        source_hashes=source_hashes,
        pdf_line_count=len(lines),
        mapped_line_count=page_window.mapped_line_count,
        markdown_start_offset=page_window.start_offset,
        markdown_end_offset=page_window.end_offset,
        markdown_start_line=page_window.start_line,
        markdown_end_line=page_window.end_line,
        confidence=page_window.confidence,
    )
