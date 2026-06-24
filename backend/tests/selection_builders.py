from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from doc_processing.selection.alignment import ALIGNMENT_VERSION
from doc_processing.selection.resolution import (
    SelectionGeometry,
    SelectionPageGeometry,
    SelectionRectGeometry,
)


def mapped_fragment(
    text: str,
    *,
    start: int,
    end: int,
    sentence_indices: Sequence[int] = (),
) -> dict[str, Any]:
    return {
        "text": text,
        "markdown_offsets": {"start": start, "end": end},
        "sentence_indices": list(sentence_indices),
    }


def alignment_line(
    text: str,
    *,
    global_line_index: int,
    page_index: int = 0,
    block_index: int = 0,
    line_index: int = 0,
    bbox_2d: Sequence[float] = (0, 0, 100, 20),
    markdown_fragments: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    line: dict[str, Any] = {
        "global_line_index": global_line_index,
        "page_index": page_index,
        "block_index": block_index,
        "line_index": line_index,
        "bbox_2d": list(bbox_2d),
        "text": text,
        "markdown_fragments": list(markdown_fragments),
    }
    return line


def alignment_page(
    lines: Sequence[dict[str, Any]],
    *,
    version: str = ALIGNMENT_VERSION,
) -> dict[str, Any]:
    return {"version": version, "lines": list(lines)}


def rect(
    x0: float = 0,
    y0: float = 0,
    x1: float = 100,
    y1: float = 20,
) -> SelectionRectGeometry:
    return SelectionRectGeometry(x0=x0, y0=y0, x1=x1, y1=y1)


def selection_page(
    *,
    page_index: int = 0,
    rects: Sequence[SelectionRectGeometry] | None = None,
) -> SelectionPageGeometry:
    return SelectionPageGeometry(
        page_index=page_index,
        rects=tuple(rects) if rects is not None else (rect(),),
    )


def selection_geometry(*pages: SelectionPageGeometry) -> SelectionGeometry:
    return SelectionGeometry.from_pages(pages)
