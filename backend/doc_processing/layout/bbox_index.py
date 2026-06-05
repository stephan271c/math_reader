from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical as normalize_label,
)
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.statements.normalization import normalize_statement_text

from .pdf_line_index import normalize_geometry_match_text

logger = logging.getLogger(__name__)

PAREN_BBOX_EQ_RE = re.compile(r"\(\s*([A-Za-z]?\d+(?:\.\d+)+)\s*\)")
MATHY_CONTENT_RE = re.compile(
    r"(?:\\tag\s*\{|\\begin\{|\\frac|\\sum|\\int|\\left|\\right|\$\$|[=+\-*/^_])",
    re.IGNORECASE,
)

OcrBlocksPayload = Mapping[str, Any] | Sequence[Any]
BboxIndexMode = Literal["document", "page_local"]
BboxNormMode = Literal["statement", "geometry"]


@dataclass(frozen=True, slots=True)
class OcrPageBlock:
    page_index: int
    page_block_seq: int
    raw_block: Mapping[str, Any]
    content: str
    block_index: int


class IndexedOcrBlock(TypedDict, total=False):
    paper_id: str
    page_index: int
    page_block_seq: int
    block_index: int
    global_block_index: int
    label: Any
    native_label: Any
    bbox_2d: Any
    polygon: Any
    content: str
    norm: str


class BboxIndex(TypedDict, total=False):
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
    mode: BboxIndexMode


def ocr_pages_from_payload(payload: OcrBlocksPayload) -> list[Any] | None:
    if isinstance(payload, Mapping):
        raw_pages = payload.get("pages")
    else:
        raw_pages = payload
    return raw_pages if isinstance(raw_pages, list) else None


def iter_ocr_page_blocks(payload: OcrBlocksPayload) -> Iterator[OcrPageBlock]:
    """Yield usable OCR blocks from the canonical Math Reader OCR payload shape."""
    raw_pages = ocr_pages_from_payload(payload)
    if raw_pages is None:
        return

    for page_index, page in enumerate(raw_pages):
        if not isinstance(page, list):
            continue
        for page_block_seq, raw_block in enumerate(page):
            if not isinstance(raw_block, Mapping):
                continue
            content = raw_block.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            raw_index = raw_block.get("index", page_block_seq)
            block_index = raw_index if isinstance(raw_index, int) else page_block_seq
            yield OcrPageBlock(
                page_index=page_index,
                page_block_seq=page_block_seq,
                raw_block=raw_block,
                content=content,
                block_index=block_index,
            )


def retained_ocr_block_counts_by_page(payload: OcrBlocksPayload) -> list[int]:
    raw_pages = ocr_pages_from_payload(payload)
    if raw_pages is None:
        return []
    counts = [0 for _page in raw_pages]
    for page_block in iter_ocr_page_blocks(payload):
        counts[page_block.page_index] += 1
    return counts


def _is_equation_like_bbox_block(raw_block: Mapping[str, Any], content: str) -> bool:
    label = str(raw_block.get("label") or "").lower()
    native_label = str(raw_block.get("native_label") or "").lower()
    if any(token in label for token in ("formula", "equation", "math")):
        return True
    if any(token in native_label for token in ("formula", "equation", "math")):
        return True
    return bool(MATHY_CONTENT_RE.search(content))


def _normalized_text(content: str, norm_mode: BboxNormMode) -> str:
    if norm_mode == "geometry":
        return normalize_geometry_match_text(content)
    return normalize_statement_text(content)


def _indexed_block(
    *,
    document_id: str,
    page_block: OcrPageBlock,
    global_block_index: int,
    norm_mode: BboxNormMode,
) -> IndexedOcrBlock:
    raw_block = page_block.raw_block
    return {
        "paper_id": document_id,
        "page_index": page_block.page_index,
        "page_block_seq": page_block.page_block_seq,
        "block_index": page_block.block_index,
        "global_block_index": global_block_index,
        "label": raw_block.get("label"),
        "native_label": raw_block.get("native_label"),
        "bbox_2d": raw_block.get("bbox_2d"),
        "polygon": raw_block.get("polygon"),
        "content": page_block.content,
        "norm": _normalized_text(page_block.content, norm_mode),
    }


def _empty_index(document_id: str, *, mode: BboxIndexMode) -> BboxIndex:
    return {
        "paper_id": document_id,
        "bbox_file": None,
        "blocks": [],
        "tag_to_blocks": {},
        "paren_eq_to_blocks": {},
        "page_to_blocks": {},
        "block_position_in_page": {},
        "mode": mode,
    }


def _build_document_bbox_index(
    document_id: str,
    payload: OcrBlocksPayload,
    *,
    norm_mode: BboxNormMode,
) -> BboxIndex:
    index = _empty_index(document_id, mode="document")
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
            norm_mode=norm_mode,
        )
        blocks.append(block)
        page_to_blocks[page_block.page_index].append(global_block_index)
        block_position_in_page[global_block_index] = (
            len(page_to_blocks[page_block.page_index]) - 1
        )

        for match in TAG_RE.finditer(page_block.content):
            tag_label = normalize_label(match.group(1))
            if tag_label:
                tag_to_blocks[tag_label].append(global_block_index)

        if _is_equation_like_bbox_block(page_block.raw_block, page_block.content):
            for match in PAREN_BBOX_EQ_RE.finditer(page_block.content):
                paren_label = normalize_label(match.group(1))
                if paren_label:
                    paren_eq_to_blocks[paren_label].append(global_block_index)

    index["blocks"] = blocks
    index["page_to_blocks"] = dict(page_to_blocks)
    index["block_position_in_page"] = block_position_in_page
    index["tag_to_blocks"] = dict(tag_to_blocks)
    index["paren_eq_to_blocks"] = dict(paren_eq_to_blocks)
    return index


def _build_page_local_bbox_index(
    document_id: str,
    payload: OcrBlocksPayload,
    *,
    page_index: int,
    norm_mode: BboxNormMode,
) -> BboxIndex | None:
    raw_pages = ocr_pages_from_payload(payload)
    if raw_pages is None:
        logger.warning("Unexpected bbox schema for %s", document_id)
        return None

    index = _empty_index(document_id, mode="page_local")
    index["page_to_blocks"] = {page_index: []}

    if page_index >= len(raw_pages):
        return index

    if not isinstance(raw_pages[page_index], list):
        return None

    global_block_start = sum(retained_ocr_block_counts_by_page(payload)[:page_index])
    local_position = 0
    blocks: list[IndexedOcrBlock] = []
    block_position_in_page: dict[int, int] = {}

    for page_block in iter_ocr_page_blocks(payload):
        if page_block.page_index != page_index:
            continue
        global_block_index = global_block_start + local_position
        block = _indexed_block(
            document_id=document_id,
            page_block=page_block,
            global_block_index=global_block_index,
            norm_mode=norm_mode,
        )
        index["page_to_blocks"][page_index].append(local_position)
        block_position_in_page[global_block_index] = local_position
        blocks.append(block)
        local_position += 1

    index["blocks"] = blocks
    index["block_position_in_page"] = block_position_in_page
    return index


def build_bbox_index(
    document_id: str,
    payload: OcrBlocksPayload,
    *,
    mode: BboxIndexMode = "document",
    page_index: int | None = None,
    norm_mode: BboxNormMode = "statement",
) -> BboxIndex | None:
    raw_pages = ocr_pages_from_payload(payload)
    if raw_pages is None:
        logger.warning("Unexpected bbox schema for %s", document_id)
        return None

    if mode == "page_local":
        if page_index is None:
            raise ValueError("page_index is required for page_local bbox indexes")
        return _build_page_local_bbox_index(
            document_id,
            payload,
            page_index=page_index,
            norm_mode=norm_mode,
        )

    return _build_document_bbox_index(document_id, payload, norm_mode=norm_mode)


def block_positions_for_page(
    index: BboxIndex | Mapping[str, Any], page_index: int
) -> list[int]:
    """Return page positions valid for this index's current ``blocks`` domain."""
    page_to_blocks = index.get("page_to_blocks")
    if not isinstance(page_to_blocks, Mapping):
        return []
    positions = page_to_blocks.get(page_index, [])
    return [position for position in positions if isinstance(position, int)]
