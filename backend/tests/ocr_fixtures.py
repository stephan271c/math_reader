from __future__ import annotations

from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBBox2D,
    OcrBlocksPayload,
    OcrPageBlocks,
    OcrPolygon,
    OcrTextBlock,
    OcrTextBlockLabel,
)


def canonical_ocr_block(
    content: str,
    *,
    index: int = 0,
    label: OcrTextBlockLabel = "text",
    native_label: str = "text",
    bbox_2d: OcrBBox2D | None = None,
    polygon: OcrPolygon | None = None,
) -> OcrTextBlock:
    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox_2d or [0, 0, 100, 100],
        "polygon": polygon or [[0, 0], [100, 0], [100, 100], [0, 100]],
        "content": content,
    }


def canonical_ocr_payload(content: str, *, index: int = 0) -> OcrBlocksPayload:
    page: OcrPageBlocks = [canonical_ocr_block(content, index=index)]
    return [page]
