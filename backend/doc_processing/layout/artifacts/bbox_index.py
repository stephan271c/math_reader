"""Document-wide and page-local indexes over canonical OCR blocks."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, TypedDict

from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.matching.text_spans import find_strict_full_text_span_match
from doc_processing.references.equation_locator import canonical_equation_label

from .ocr_blocks import (
    OcrBBox2D,
    OcrBlocksView,
    OcrPageBlock,
    OcrPolygon,
    OcrTextBlock,
    OcrTextBlockLabel,
    iter_ocr_page_blocks,
    iter_ocr_page_blocks_for_page,
)
from .pdf_line_index import normalize_geometry_match_text

PAREN_BBOX_EQ_RE = re.compile(r"\(\s*([A-Za-z]?\d+(?:\.\d+)*)\s*\)")
MATHY_CONTENT_RE = re.compile(
    r"(?:\\tag\*?\s*\{|\\begin\{|\\frac|\\sum|\\int|\\left|\\right|\$\$|[=+*/^_])",
    re.IGNORECASE,
)
STATEMENT_OCR_NORMALIZATION_PROFILE_ID = "statement-ocr-normalization-v1"
GEOMETRY_OCR_NORMALIZATION_PROFILE_ID = "geometry-ocr-normalization-v1"


@dataclass(frozen=True, slots=True)
class PreparedOcrBlockWindow:
    """One page-local OCR block window under statement-match normalization."""

    page_index: int
    block_positions: tuple[int, ...]
    norm: str
    normalization_profile_id: str = STATEMENT_OCR_NORMALIZATION_PROFILE_ID


@dataclass(frozen=True, slots=True)
class OcrMarkdownBlockSpan:
    """One retained OCR block's monotonic half-open Markdown interval."""

    global_block_index: int
    page_index: int
    start: int
    end: int
    match_strategy: str


@dataclass(frozen=True, slots=True)
class OcrPageMarkdownSpan:
    """One OCR page's mapped half-open interval in document Markdown."""

    page_index: int
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.page_index < 0:
            raise ValueError("OcrPageMarkdownSpan requires a nonnegative page index")
        if self.start < 0 or self.start >= self.end:
            raise ValueError("OcrPageMarkdownSpan requires 0 <= start < end")


class IndexedOcrBlock(TypedDict):
    paper_id: str
    page_index: int
    page_block_seq: int
    block_index: int
    global_block_index: int
    label: OcrTextBlockLabel
    native_label: str
    bbox_2d: OcrBBox2D
    polygon: OcrPolygon
    content: str
    norm: str
    normalization_profile_id: str


class _BboxIndexBase(TypedDict):
    """OCR block lookup with mode-specific page position domains.

    In document mode, ``page_to_blocks`` positions index the document-level
    ``blocks`` list. In page-local mode, they index that page-local ``blocks``
    list, while each block's ``global_block_index`` still identifies its
    document-level retained OCR block position.
    """

    paper_id: str
    bbox_file: str | None
    blocks: list[IndexedOcrBlock]
    page_to_blocks: dict[int, list[int]]
    block_position_in_page: dict[int, int]
    tag_to_blocks: dict[str, list[int]]
    paren_eq_to_blocks: dict[str, list[int]]


class DocumentBboxIndex(_BboxIndexBase):
    mode: Literal["document"]
    statement_windows_by_span: dict[int, tuple[PreparedOcrBlockWindow, ...]]
    statement_window_by_positions: dict[tuple[int, ...], PreparedOcrBlockWindow]
    statement_window_views: dict[int, tuple[PreparedOcrBlockWindow, ...]]
    markdown_block_spans: tuple[OcrMarkdownBlockSpan, ...]
    markdown_block_span_ends: tuple[int, ...]


class PageLocalBboxIndex(_BboxIndexBase):
    mode: Literal["page_local"]


def _retained_ocr_block_start_for_page(
    payload: OcrBlocksView,
    *,
    page_index: int,
) -> int:
    retained_start = 0
    for previous_page_index, previous_page in enumerate(payload[:page_index]):
        retained_start += sum(
            1
            for _page_block in iter_ocr_page_blocks_for_page(
                previous_page,
                page_index=previous_page_index,
            )
        )
    return retained_start


def is_equation_like_bbox_block(block: OcrTextBlock | IndexedOcrBlock) -> bool:
    label = block["label"].lower()
    native_label = block["native_label"].lower()
    if any(token in label for token in ("formula", "equation", "math")):
        return True
    if any(token in native_label for token in ("formula", "equation", "math")):
        return True
    return bool(MATHY_CONTENT_RE.search(block["content"]))


def is_formula_classified_bbox_block(
    block: OcrTextBlock | IndexedOcrBlock,
) -> bool:
    """Return categorical formula/equation classification, never content guesses."""

    return any(
        token in value
        for value in (block["label"].lower(), block["native_label"].lower())
        for token in ("formula", "equation", "math")
    )


def _indexed_block(
    *,
    document_id: str,
    page_block: OcrPageBlock,
    global_block_index: int,
    norm: str,
    normalization_profile_id: str,
) -> IndexedOcrBlock:
    raw_block = page_block.raw_block
    return {
        "paper_id": document_id,
        "page_index": page_block.page_index,
        "page_block_seq": page_block.page_block_seq,
        "block_index": page_block.block_index,
        "global_block_index": global_block_index,
        "label": raw_block["label"],
        "native_label": raw_block["native_label"],
        "bbox_2d": raw_block["bbox_2d"],
        "polygon": raw_block["polygon"],
        "content": page_block.content,
        "norm": norm,
        "normalization_profile_id": normalization_profile_id,
    }


def _empty_document_index(document_id: str) -> DocumentBboxIndex:
    return {
        "paper_id": document_id,
        "bbox_file": None,
        "blocks": [],
        "tag_to_blocks": {},
        "paren_eq_to_blocks": {},
        "page_to_blocks": {},
        "block_position_in_page": {},
        "statement_windows_by_span": {},
        "statement_window_by_positions": {},
        "statement_window_views": {},
        "markdown_block_spans": (),
        "markdown_block_span_ends": (),
        "mode": "document",
    }


def _empty_page_local_index(document_id: str) -> PageLocalBboxIndex:
    return {
        "paper_id": document_id,
        "bbox_file": None,
        "blocks": [],
        "tag_to_blocks": {},
        "paren_eq_to_blocks": {},
        "page_to_blocks": {},
        "block_position_in_page": {},
        "mode": "page_local",
    }


def build_document_statement_bbox_index(
    document_id: str,
    payload: OcrBlocksView,
    *,
    markdown_text: str | None = None,
) -> DocumentBboxIndex:
    index = _empty_document_index(document_id)
    tag_to_blocks: dict[str, list[int]] = defaultdict(list)
    paren_eq_to_blocks: dict[str, list[int]] = defaultdict(list)
    page_to_blocks: dict[int, list[int]] = defaultdict(list)
    block_position_in_page: dict[int, int] = {}
    blocks: list[IndexedOcrBlock] = []

    for page_block in iter_ocr_page_blocks(payload):
        global_block_index = len(blocks)
        block = _indexed_block(
            document_id=document_id,
            page_block=page_block,
            global_block_index=global_block_index,
            norm=normalize_statement_text(page_block.content),
            normalization_profile_id=STATEMENT_OCR_NORMALIZATION_PROFILE_ID,
        )
        blocks.append(block)
        page_to_blocks[page_block.page_index].append(global_block_index)
        block_position_in_page[global_block_index] = (
            len(page_to_blocks[page_block.page_index]) - 1
        )

        for match in TAG_RE.finditer(page_block.content):
            tag_label = canonical_equation_label(f"\\tag{{{match.group(1)}}}")
            if tag_label:
                tag_to_blocks[tag_label].append(global_block_index)

        if is_equation_like_bbox_block(page_block.raw_block):
            for match in PAREN_BBOX_EQ_RE.finditer(page_block.content):
                paren_label = canonical_equation_label(match.group(1))
                if paren_label:
                    paren_eq_to_blocks[paren_label].append(global_block_index)

    index["blocks"] = blocks
    index["page_to_blocks"] = dict(page_to_blocks)
    index["block_position_in_page"] = block_position_in_page
    index["tag_to_blocks"] = dict(tag_to_blocks)
    index["paren_eq_to_blocks"] = dict(paren_eq_to_blocks)
    if markdown_text:
        markdown_block_spans: list[OcrMarkdownBlockSpan] = []
        cursor = 0
        for block in blocks:
            match = find_strict_full_text_span_match(
                markdown_text,
                block["content"],
                start_at=cursor,
            )
            if match is None:
                continue
            start, end = match.span
            markdown_block_spans.append(
                OcrMarkdownBlockSpan(
                    global_block_index=block["global_block_index"],
                    page_index=block["page_index"],
                    start=start,
                    end=end,
                    match_strategy=match.strategy,
                )
            )
            cursor = end
        index["markdown_block_spans"] = tuple(markdown_block_spans)
        index["markdown_block_span_ends"] = tuple(
            span.end for span in markdown_block_spans
        )
    return index


def block_positions_for_markdown_span(
    index: DocumentBboxIndex,
    *,
    start: int,
    end: int,
) -> tuple[int, ...]:
    """Return retained OCR block positions overlapping a Markdown interval."""

    if start < 0 or end <= start:
        return ()
    spans = index["markdown_block_spans"]
    position = bisect_right(index["markdown_block_span_ends"], start)
    overlaps: list[int] = []
    while position < len(spans):
        span = spans[position]
        if span.start >= end:
            break
        overlaps.append(span.global_block_index)
        position += 1
    return tuple(overlaps)


def project_ocr_pages_to_markdown_spans(
    index: DocumentBboxIndex,
) -> tuple[OcrPageMarkdownSpan, ...]:
    """Project mapped retained blocks into ordered page-level Markdown spans.

    A page with retained OCR blocks but no mapped Markdown block is omitted. The
    interval for every other page encloses all of its mapped retained blocks,
    including any provider-only Markdown between them.
    """

    markdown_span_by_block = {
        span.global_block_index: span for span in index["markdown_block_spans"]
    }
    page_spans: list[OcrPageMarkdownSpan] = []
    for page_index in sorted(index["page_to_blocks"]):
        mapped_spans = tuple(
            markdown_span_by_block[block_position]
            for block_position in index["page_to_blocks"][page_index]
            if block_position in markdown_span_by_block
        )
        if not mapped_spans:
            continue
        page_spans.append(
            OcrPageMarkdownSpan(
                page_index=page_index,
                start=min(span.start for span in mapped_spans),
                end=max(span.end for span in mapped_spans),
            )
        )
    return tuple(page_spans)


def prepare_statement_bbox_windows(
    index: DocumentBboxIndex,
    *,
    max_block_span: int,
) -> tuple[PreparedOcrBlockWindow, ...]:
    """Return prepared page-local block windows, building each span length once.

    A one-block window owns the exact same statement normalization profile as the
    indexed block, so it reuses ``IndexedOcrBlock.norm``. Longer windows preserve
    the historical joined-content normalization semantics and are memoized on the
    document index for all later statement, equation, and highlight queries.
    """

    if max_block_span <= 0:
        return ()

    windows_by_span = index["statement_windows_by_span"]
    window_by_positions = index["statement_window_by_positions"]
    ordered_views = index["statement_window_views"]
    blocks = index["blocks"]

    cached_view = ordered_views.get(max_block_span)
    if cached_view is not None:
        return cached_view

    for span_length in range(1, max_block_span + 1):
        if span_length in windows_by_span:
            continue
        prepared: list[PreparedOcrBlockWindow] = []
        for page_index, page_positions in index["page_to_blocks"].items():
            for start in range(0, len(page_positions) - span_length + 1):
                block_positions = tuple(page_positions[start : start + span_length])
                if span_length == 1:
                    norm = blocks[block_positions[0]]["norm"]
                else:
                    norm = normalize_statement_text(
                        "\n".join(
                            blocks[position]["content"] for position in block_positions
                        )
                    )
                window = PreparedOcrBlockWindow(
                    page_index=page_index,
                    block_positions=block_positions,
                    norm=norm,
                    normalization_profile_id=STATEMENT_OCR_NORMALIZATION_PROFILE_ID,
                )
                prepared.append(window)
                window_by_positions[block_positions] = window
        windows_by_span[span_length] = tuple(prepared)

    page_position = index["block_position_in_page"]
    ordered_view = tuple(
        sorted(
            (
                window
                for span_length in range(1, max_block_span + 1)
                for window in windows_by_span[span_length]
            ),
            key=lambda window: (
                window.page_index,
                page_position[window.block_positions[0]],
                len(window.block_positions),
            ),
        )
    )
    ordered_views[max_block_span] = ordered_view
    return ordered_view


def build_selection_page_geometry_bbox_index(
    document_id: str,
    payload: OcrBlocksView,
    *,
    page_index: int,
    global_block_start: int | None = None,
) -> PageLocalBboxIndex:
    index = _empty_page_local_index(document_id)
    page_to_blocks: dict[int, list[int]] = {page_index: []}
    index["page_to_blocks"] = page_to_blocks

    if page_index < 0 or page_index >= len(payload):
        return index

    if global_block_start is None:
        global_block_start = _retained_ocr_block_start_for_page(
            payload,
            page_index=page_index,
        )

    local_position = 0
    blocks: list[IndexedOcrBlock] = []
    block_position_in_page: dict[int, int] = {}

    for page_block in iter_ocr_page_blocks_for_page(
        payload[page_index],
        page_index=page_index,
    ):
        global_block_index = global_block_start + local_position
        block = _indexed_block(
            document_id=document_id,
            page_block=page_block,
            global_block_index=global_block_index,
            norm=normalize_geometry_match_text(page_block.content),
            normalization_profile_id=GEOMETRY_OCR_NORMALIZATION_PROFILE_ID,
        )
        page_to_blocks[page_index].append(local_position)
        block_position_in_page[global_block_index] = local_position
        blocks.append(block)
        local_position += 1

    index["blocks"] = blocks
    index["page_to_blocks"] = page_to_blocks
    index["block_position_in_page"] = block_position_in_page
    return index


def block_positions_for_page(
    index: DocumentBboxIndex | PageLocalBboxIndex,
    page_index: int,
) -> list[int]:
    """Return page positions valid for this index's current ``blocks`` domain."""
    return list(index["page_to_blocks"].get(page_index, []))
