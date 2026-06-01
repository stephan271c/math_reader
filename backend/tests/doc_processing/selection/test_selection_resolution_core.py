from __future__ import annotations

from dataclasses import dataclass

from doc_processing.selection import SelectionResolutionResult
from doc_processing.selection.resolution import resolve_from_alignment_index


@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class PageSelection:
    page_index: int
    rects: list[Rect]


def _resolver_payload(result: SelectionResolutionResult) -> dict:
    return {
        "text": result.text,
        "source_offsets": {
            "start": result.source_offsets.start,
            "end": result.source_offsets.end,
        },
        "resolution_method": result.resolution_method,
    }


def test_resolve_from_alignment_index_accepts_structural_page_inputs() -> None:
    alignment = {
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 7,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "For every n the sequence converges.",
                "markdown_fragments": [
                    {
                        "text": "For every $n > 0$ the sequence converges.",
                        "markdown_offsets": {"start": 10, "end": 53},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[PageSelection(page_index=0, rects=[Rect(x0=0, y0=0, x1=100, y1=20)])],
        raw_text="For every n the sequence converges.",
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "For every $n > 0$ the sequence converges."
    assert result["source_offsets"] == {"start": 10, "end": 53}
    assert result["resolution_method"] == "selection_alignment"


def test_resolve_from_alignment_index_accepts_mapping_page_inputs() -> None:
    alignment = {
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 1,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw Line",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[{"page_index": 1, "rects": [{"x0": 100, "y0": 20, "x1": 0, "y1": 0}]}],
        raw_text="Raw Line",
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "Raw Line"
    assert result["resolution_method"] == "raw_pdf_text"
