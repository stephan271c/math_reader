from __future__ import annotations

from app.schemas.selection import SelectionPageRequest
from app.schemas.common import Rect
from app.services.selection_resolution import _resolve_from_alignment_index

def test_resolve_from_alignment_index_stitches_correctly():
    alignment = {
        "pdf_lines": [
            {"global_line_index": 0, "page_index": 0, "bbox_2d": [0, 0, 100, 20], "text": "Unmapped Line 0"},
            {"global_line_index": 1, "page_index": 0, "bbox_2d": [0, 20, 100, 40], "text": "Mapped Line 1"},
            {"global_line_index": 2, "page_index": 0, "bbox_2d": [0, 40, 100, 60], "text": "Unmapped Line 2"},
        ],
        "sentences": [
            {
                "markdown_text": "This is the clean mapped sentence.",
                "markdown_offsets": {"start": 10, "end": 44},
                "line_regions": [{"page_index": 0, "global_line_index": 1}],
                "page_indices": [0],
            }
        ],
        "line_to_sentence_indices": {"1": [0]},
    }
    
    pages = [
        SelectionPageRequest(
            page_index=0,
            rects=[Rect(x0=0, y0=0, x1=100, y1=60)]
        )
    ]
    
    result = _resolve_from_alignment_index(
        alignment=alignment,
        pages=pages,
        raw_text="Unmapped Line 0 Mapped Line 1 Unmapped Line 2"
    )
    
    assert result is not None
    assert result["text"] == "Unmapped Line 0 This is the clean mapped sentence. Unmapped Line 2"
    assert result["sentence_indices"] == [0]
    assert result["matched_page_indices"] == [0]

def test_resolve_from_alignment_index_fallback_when_no_match():
    alignment = {
        "pdf_lines": [
            {"global_line_index": 0, "page_index": 0, "bbox_2d": [0, 0, 100, 20], "text": "Unmapped Line 0"},
        ],
        "sentences": [],
        "line_to_sentence_indices": {},
    }
    
    # Select something outside the bounding box
    pages = [
        SelectionPageRequest(
            page_index=0,
            rects=[Rect(x0=200, y0=200, x1=300, y1=300)]
        )
    ]
    
    result = _resolve_from_alignment_index(
        alignment=alignment,
        pages=pages,
        raw_text="Some noisy text"
    )
    
    assert result is None
