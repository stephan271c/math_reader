from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.documents.schemas import SelectionResolvePageRequest
from app.selection.geometry import StrictSelectionRect
from doc_processing.selection.alignment import SELECTION_ALIGNMENT_VERSION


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
    block_index: int | None = 0,
    line_index: int | None = 0,
    bbox_2d: Sequence[float] = (0, 0, 100, 20),
    markdown_fragments: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    line: dict[str, Any] = {
        "global_line_index": global_line_index,
        "page_index": page_index,
        "bbox_2d": list(bbox_2d),
        "text": text,
        "markdown_fragments": list(markdown_fragments),
    }
    if block_index is not None:
        line["block_index"] = block_index
    if line_index is not None:
        line["line_index"] = line_index
    return line


def alignment_page(
    lines: Sequence[dict[str, Any]],
    *,
    version: str = SELECTION_ALIGNMENT_VERSION,
) -> dict[str, Any]:
    return {"version": version, "lines": list(lines)}


def rect(
    x0: float = 0,
    y0: float = 0,
    x1: float = 100,
    y1: float = 20,
) -> StrictSelectionRect:
    return StrictSelectionRect(x0=x0, y0=y0, x1=x1, y1=y1)


def selection_page(
    *,
    page_index: int = 0,
    rects: Sequence[StrictSelectionRect] | None = None,
) -> SelectionResolvePageRequest:
    return SelectionResolvePageRequest(
        page_index=page_index,
        rects=list(rects) if rects is not None else [rect()],
    )
