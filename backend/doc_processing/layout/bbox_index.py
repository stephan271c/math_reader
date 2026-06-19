from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypeGuard, TypedDict, cast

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

OcrBlockLabel: TypeAlias = Literal["text", "formula", "table", "image"]
OcrTextBlockLabel: TypeAlias = Literal["text", "formula", "table"]
OcrBBox2D: TypeAlias = list[int]
OcrPoint: TypeAlias = list[int]
OcrPolygon: TypeAlias = list[OcrPoint]


class GlmOcrTextBlock(TypedDict):
    index: int
    label: OcrTextBlockLabel
    native_label: str
    bbox_2d: OcrBBox2D
    polygon: OcrPolygon
    content: str


class GlmOcrImageBlock(TypedDict):
    index: int
    label: Literal["image"]
    native_label: str
    bbox_2d: OcrBBox2D
    polygon: OcrPolygon
    content: None


GlmOcrBlock: TypeAlias = GlmOcrTextBlock | GlmOcrImageBlock
OcrPageBlocks: TypeAlias = list[GlmOcrBlock]
OcrBlocksPayload: TypeAlias = list[OcrPageBlocks]
BboxIndexMode = Literal["document", "page_local"]

_GLM_OCR_BLOCK_KEYS = {
    "index",
    "label",
    "native_label",
    "bbox_2d",
    "polygon",
    "content",
}


@dataclass(frozen=True, slots=True)
class OcrPageBlock:
    page_index: int
    page_block_seq: int
    raw_block: GlmOcrTextBlock
    content: str
    block_index: int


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


class _StrictBboxIndexBase(TypedDict):
    paper_id: str
    bbox_file: str | None
    blocks: list[IndexedOcrBlock]
    page_to_blocks: dict[int, list[int]]
    block_position_in_page: dict[int, int]
    tag_to_blocks: dict[str, list[int]]
    paren_eq_to_blocks: dict[str, list[int]]


class DocumentBboxIndex(_StrictBboxIndexBase):
    mode: Literal["document"]


class PageLocalBboxIndex(_StrictBboxIndexBase):
    mode: Literal["page_local"]


StrictBboxIndex: TypeAlias = DocumentBboxIndex | PageLocalBboxIndex


_BBOX_INDEX_REQUIRED_KEYS = (
    "paper_id",
    "bbox_file",
    "blocks",
    "page_to_blocks",
    "block_position_in_page",
    "tag_to_blocks",
    "paren_eq_to_blocks",
    "mode",
)


def _type_name(value: object) -> str:
    return type(value).__name__


def _sorted_keys(keys: Collection[object]) -> list[object]:
    return sorted(keys, key=repr)


def is_strict_bbox_index(
    index: BboxIndex | StrictBboxIndex,
) -> TypeGuard[StrictBboxIndex]:
    return all(key in index for key in _BBOX_INDEX_REQUIRED_KEYS)


def require_strict_bbox_index(index: BboxIndex | StrictBboxIndex) -> StrictBboxIndex:
    if is_strict_bbox_index(index):
        return cast(StrictBboxIndex, index)
    missing = [key for key in _BBOX_INDEX_REQUIRED_KEYS if key not in index]
    raise ValueError(f"Bbox index missing required keys: {_sorted_keys(missing)}")


def require_document_bbox_index(
    index: BboxIndex | StrictBboxIndex,
) -> DocumentBboxIndex:
    strict_bbox_index = require_strict_bbox_index(index)
    mode = strict_bbox_index["mode"]
    if mode == "document":
        return cast(DocumentBboxIndex, strict_bbox_index)
    raise ValueError(f"Consumer requires a document bbox index; got mode={mode!r}.")


def require_page_local_bbox_index(
    index: BboxIndex | StrictBboxIndex,
) -> PageLocalBboxIndex:
    strict_bbox_index = require_strict_bbox_index(index)
    mode = strict_bbox_index["mode"]
    if mode == "page_local":
        return cast(PageLocalBboxIndex, strict_bbox_index)
    raise ValueError(f"Consumer requires a page-local bbox index; got mode={mode!r}.")


def _require_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"OCR block {path} must be an integer")
    return value


def _parse_bbox_2d(value: object, path: str) -> OcrBBox2D:
    message = f"OCR block {path} must contain exactly 4 integer coordinates"
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(message)
    try:
        return [
            _require_int(coord, f"{path}[{index}]") for index, coord in enumerate(value)
        ]
    except ValueError as exc:
        raise ValueError(message) from exc


def _parse_polygon(value: object, path: str) -> OcrPolygon:
    if not isinstance(value, list):
        raise ValueError(f"OCR block {path} must be a list of points")
    if len(value) < 4:
        raise ValueError(f"OCR block {path} must contain at least 4 points")

    polygon: OcrPolygon = []
    for point_index, point in enumerate(value):
        point_path = f"{path}[{point_index}]"
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(
                f"OCR block {point_path} must contain exactly 2 integer coordinates"
            )
        polygon.append(
            [
                _require_int(point[0], f"{point_path}[0]"),
                _require_int(point[1], f"{point_path}[1]"),
            ]
        )
    return polygon


def _parse_glm_ocr_block(block: object, path: str) -> GlmOcrBlock:
    if not isinstance(block, dict):
        raise ValueError(f"OCR block {path} must be a dict; got {_type_name(block)}")

    keys = set(block)
    missing_keys = _GLM_OCR_BLOCK_KEYS - keys
    extra_keys = keys - _GLM_OCR_BLOCK_KEYS
    if missing_keys:
        raise ValueError(f"OCR block {path} missing keys: {_sorted_keys(missing_keys)}")
    if extra_keys:
        raise ValueError(f"OCR block {path} has extra keys: {_sorted_keys(extra_keys)}")

    index = _require_int(block["index"], f"{path}.index")

    label = block["label"]
    if label not in ("text", "formula", "table", "image"):
        raise ValueError(f"OCR block {path}.label has unsupported value: {label!r}")

    native_label = block["native_label"]
    if not isinstance(native_label, str):
        raise ValueError(f"OCR block {path}.native_label must be a string")

    bbox_2d = _parse_bbox_2d(block["bbox_2d"], f"{path}.bbox_2d")
    polygon = _parse_polygon(block["polygon"], f"{path}.polygon")
    content = block["content"]

    if label == "image":
        if content is not None:
            raise ValueError(f"OCR block {path}.content must be None for image blocks")
        return {
            "index": index,
            "label": label,
            "native_label": native_label,
            "bbox_2d": bbox_2d,
            "polygon": polygon,
            "content": None,
        }

    if not isinstance(content, str):
        raise ValueError(
            f"OCR block {path}.content must be a string for {label!r} blocks"
        )

    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox_2d,
        "polygon": polygon,
        "content": content,
    }


def parse_glm_ocr_blocks_payload(payload: object) -> OcrBlocksPayload:
    if not isinstance(payload, list):
        raise ValueError(
            f"OCR payload must be a list of pages; got {_type_name(payload)}"
        )

    pages: OcrBlocksPayload = []
    for page_index, page in enumerate(payload):
        if not isinstance(page, list):
            raise ValueError(
                f"OCR page [{page_index}] must be a list of blocks; "
                f"got {_type_name(page)}"
            )
        pages.append(
            [
                _parse_glm_ocr_block(block, f"[{page_index}][{block_index}]")
                for block_index, block in enumerate(page)
            ]
        )
    return pages


def is_textual_ocr_block(block: GlmOcrBlock) -> TypeGuard[GlmOcrTextBlock]:
    return block["label"] != "image"


def iter_ocr_page_blocks_for_page(
    page: OcrPageBlocks,
    *,
    page_index: int,
) -> Iterator[OcrPageBlock]:
    """Yield usable OCR blocks from one canonical OCR payload page."""
    for page_block_seq, raw_block in enumerate(page):
        if not is_textual_ocr_block(raw_block):
            continue
        content = raw_block["content"]
        if not content.strip():
            continue
        yield OcrPageBlock(
            page_index=page_index,
            page_block_seq=page_block_seq,
            raw_block=raw_block,
            content=content,
            block_index=raw_block["index"],
        )


def iter_ocr_page_blocks(payload: OcrBlocksPayload) -> Iterator[OcrPageBlock]:
    """Yield usable OCR blocks from the canonical Math Reader OCR payload shape."""
    for page_index, page in enumerate(payload):
        yield from iter_ocr_page_blocks_for_page(page, page_index=page_index)


def retained_ocr_block_starts_by_page(payload: OcrBlocksPayload) -> list[int]:
    counts = [0 for _page in payload]
    for page_block in iter_ocr_page_blocks(payload):
        counts[page_block.page_index] += 1

    starts: list[int] = []
    retained_start = 0
    for count in counts:
        starts.append(retained_start)
        retained_start += count
    return starts


def _retained_ocr_block_start_for_page(
    payload: OcrBlocksPayload,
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


def is_equation_like_bbox_block(block: GlmOcrTextBlock | IndexedOcrBlock) -> bool:
    label = block["label"].lower()
    native_label = block["native_label"].lower()
    if any(token in label for token in ("formula", "equation", "math")):
        return True
    if any(token in native_label for token in ("formula", "equation", "math")):
        return True
    return bool(MATHY_CONTENT_RE.search(block["content"]))


def _indexed_block(
    *,
    document_id: str,
    page_block: OcrPageBlock,
    global_block_index: int,
    norm: str,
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


def _build_document_bbox_index(
    document_id: str,
    payload: OcrBlocksPayload,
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

        if is_equation_like_bbox_block(page_block.raw_block):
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
        )
        page_to_blocks[page_index].append(local_position)
        block_position_in_page[global_block_index] = local_position
        blocks.append(block)
        local_position += 1

    index["blocks"] = blocks
    index["page_to_blocks"] = page_to_blocks
    index["block_position_in_page"] = block_position_in_page
    return index


def build_document_statement_bbox_index(
    document_id: str,
    payload: OcrBlocksPayload,
) -> DocumentBboxIndex:
    return _build_document_bbox_index(document_id, payload)


def build_selection_page_geometry_bbox_index(
    document_id: str,
    payload: OcrBlocksPayload,
    *,
    page_index: int,
    global_block_start: int | None = None,
) -> PageLocalBboxIndex:
    return _build_page_local_bbox_index(
        document_id,
        payload,
        page_index=page_index,
        global_block_start=global_block_start,
    )


def block_positions_for_page(index: StrictBboxIndex, page_index: int) -> list[int]:
    """Return page positions valid for this index's current ``blocks`` domain."""
    return list(index["page_to_blocks"].get(page_index, []))
