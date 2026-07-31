"""Canonical OCR block schemas, admission, and retained-block iteration."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Sequence, Set
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypeGuard, TypedDict

OcrBlockLabel: TypeAlias = Literal["text", "formula", "table", "image"]
OcrTextBlockLabel: TypeAlias = Literal["text", "formula", "table"]
OcrBBox2D: TypeAlias = list[int]
OcrPoint: TypeAlias = list[int]
OcrPolygon: TypeAlias = list[OcrPoint]


class OcrTextBlock(TypedDict):
    index: int
    label: OcrTextBlockLabel
    native_label: str
    bbox_2d: OcrBBox2D
    polygon: OcrPolygon
    content: str


class OcrImageBlock(TypedDict):
    index: int
    label: Literal["image"]
    native_label: str
    bbox_2d: OcrBBox2D
    polygon: OcrPolygon
    content: None


OcrBlock: TypeAlias = OcrTextBlock | OcrImageBlock
OcrPageBlocks: TypeAlias = list[OcrBlock]
OcrBlocksPayload: TypeAlias = list[OcrPageBlocks]
OcrPageBlocksView: TypeAlias = Sequence[OcrBlock]
OcrBlocksView: TypeAlias = Sequence[OcrPageBlocksView]

_OCR_BLOCK_KEYS = {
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
    raw_block: OcrTextBlock
    content: str
    block_index: int


def _type_name(value: object) -> str:
    return type(value).__name__


def _sorted_keys(keys: Collection[object]) -> list[object]:
    return sorted(keys, key=repr)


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


def _parse_external_ocr_block(
    block: object,
    path: str,
    *,
    discard_block_keys: Set[str],
    normalize_text: Callable[[str], str] | None,
) -> OcrBlock:
    if not isinstance(block, dict):
        raise ValueError(f"OCR block {path} must be a dict; got {_type_name(block)}")

    keys = set(block)
    missing_keys = _OCR_BLOCK_KEYS - keys
    extra_keys = keys - _OCR_BLOCK_KEYS - discard_block_keys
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
    if normalize_text is not None:
        native_label = normalize_text(native_label)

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
    if normalize_text is not None:
        content = normalize_text(content)

    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox_2d,
        "polygon": polygon,
        "content": content,
    }


def parse_external_ocr_blocks_payload(
    payload: object,
    *,
    discard_block_keys: Collection[str] = (),
    normalize_text: Callable[[str], str] | None = None,
) -> OcrBlocksPayload:
    """Convert raw OCR blocks into a fresh canonical graph.

    Known provider-only ``discard_block_keys`` are ignored. ``normalize_text``
    is applied only to admitted textual values. All other schema keys and
    canonical labels remain strict so malformed provider output still fails.
    """

    if not isinstance(payload, list):
        raise ValueError(
            f"OCR payload must be a list of pages; got {_type_name(payload)}"
        )

    discarded_keys = frozenset(discard_block_keys)
    pages: OcrBlocksPayload = []
    for page_index, page in enumerate(payload):
        if not isinstance(page, list):
            raise ValueError(
                f"OCR page [{page_index}] must be a list of blocks; "
                f"got {_type_name(page)}"
            )
        pages.append(
            [
                _parse_external_ocr_block(
                    block,
                    f"[{page_index}][{block_index}]",
                    discard_block_keys=discarded_keys,
                    normalize_text=normalize_text,
                )
                for block_index, block in enumerate(page)
            ]
        )
    return pages


def is_textual_ocr_block(block: OcrBlock) -> TypeGuard[OcrTextBlock]:
    return block["label"] != "image"


def iter_ocr_page_blocks_for_page(
    page: OcrPageBlocksView,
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


def iter_ocr_page_blocks(payload: OcrBlocksView) -> Iterator[OcrPageBlock]:
    """Yield usable OCR blocks from the canonical Math Reader OCR payload shape."""
    for page_index, page in enumerate(payload):
        yield from iter_ocr_page_blocks_for_page(page, page_index=page_index)


def retained_ocr_block_starts_by_page(payload: OcrBlocksView) -> list[int]:
    counts = [0 for _page in payload]
    for page_block in iter_ocr_page_blocks(payload):
        counts[page_block.page_index] += 1

    starts: list[int] = []
    retained_start = 0
    for count in counts:
        starts.append(retained_start)
        retained_start += count
    return starts
