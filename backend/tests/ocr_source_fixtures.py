from __future__ import annotations

import math
from typing import Any

import pymupdf

from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    OcrTextBlockLabel,
)


def polygon_from_ocr_bbox(bbox: list[int]) -> list[list[int]]:
    return [
        [bbox[0], bbox[1]],
        [bbox[2], bbox[1]],
        [bbox[2], bbox[3]],
        [bbox[0], bbox[3]],
    ]


def ocr_1000_bbox_from_pdf_bbox(
    pdf_line_index: dict[str, Any],
    bbox: list[float],
    *,
    page_index: int = 0,
) -> list[int]:
    page = next(
        page for page in pdf_line_index["pages"] if page["page_index"] == page_index
    )
    return [
        math.floor(bbox[0] / page["width"] * 1000.0),
        math.floor(bbox[1] / page["height"] * 1000.0),
        math.ceil(bbox[2] / page["width"] * 1000.0),
        math.ceil(bbox[3] / page["height"] * 1000.0),
    ]


def ocr_text_block(
    *,
    index: int,
    content: str,
    bbox_2d: list[int] | None = None,
    label: OcrTextBlockLabel = "text",
    native_label: str = "paragraph",
) -> GlmOcrTextBlock:
    bbox = list(bbox_2d) if bbox_2d is not None else [0, 0, 1000, 1000]
    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox,
        "polygon": polygon_from_ocr_bbox(bbox),
        "content": content,
    }


def one_page_pdf_with_text(text: str) -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page(width=360, height=400)
        page.insert_text((48, 72), text, fontsize=12)
        return document.tobytes()
    finally:
        document.close()
