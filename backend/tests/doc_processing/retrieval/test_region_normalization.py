from __future__ import annotations

from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import line_to_region
from doc_processing.layout.line_match_modes import line_match_kind_from_candidate_mode
from doc_processing.layout.pdf_line_index import PdfLine, normalize_geometry_match_text
from doc_processing.retrieval.region_normalization import normalize_region


def test_region_serialization_preserves_artifact_fields() -> None:
    region = {
        "page_index": 2,
        "block_index": 4,
        "global_block_index": 9,
        "line_index": 1,
        "global_line_index": 14,
        "bbox_2d": [1, 2.5, 3, 4],
        "polygon": [[1, 2], [3, 4]],
        "text_excerpt": "excerpt",
        "match_mode": "inferred",
        "inference_reason": "edge_match",
        "geometry_relation": "contained",
        "confidence": "high",
    }

    normalized = normalize_region(region, source="alignment")

    assert normalized == {
        "page_index": 2,
        "page_number": 3,
        "bbox_2d": [1.0, 2.5, 3.0, 4.0],
        "x0": 1.0,
        "y0": 2.5,
        "x1": 3.0,
        "y1": 4.0,
        "source": "alignment",
        "confidence": "high",
        "block_index": 4,
        "global_block_index": 9,
        "line_index": 1,
        "global_line_index": 14,
        "polygon": [[1, 2], [3, 4]],
        "text_excerpt": "excerpt",
        "match_mode": "inferred",
        "inference_reason": "edge_match",
        "geometry_relation": "contained",
    }


def test_region_serialization_rejects_invalid_page_and_handles_missing_bbox() -> None:
    assert normalize_region({"page_index": True}, source="ocr_block") is None

    normalized = normalize_region({"page_index": 0, "bbox_2d": "bad"}, source="ocr")

    assert normalized is not None
    assert normalized["bbox_2d"] is None
    assert normalized["x0"] is None
    assert normalized["page_number"] == 1


def test_candidate_match_kind_values_normalize_for_retrieval() -> None:
    match_kind = line_match_kind_from_candidate_mode("fuzzy_full")
    region = line_to_region(
        PdfLine(
            page_index=0,
            block_index=1,
            line_index=2,
            global_line_index=3,
            bbox_2d=PdfRect.from_bbox([0, 1, 2, 3]),
            text="line text",
            norm=normalize_geometry_match_text("line text"),
        ),
        match_mode=match_kind.match_mode,
        inference_reason=match_kind.inference_reason,
        geometry_relation="contained",
    )

    normalized = normalize_region(region, source="alignment")

    assert match_kind.is_inferred is True
    assert normalized is not None
    assert normalized["match_mode"] == "inferred"
    assert normalized["inference_reason"] == "fuzzy_anchor"
    assert normalized["geometry_relation"] == "contained"
