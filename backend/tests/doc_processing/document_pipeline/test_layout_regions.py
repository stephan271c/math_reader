from __future__ import annotations

import pymupdf

from doc_processing.document_pipeline.layout_regions import LayoutRegionResolver
from doc_processing.document_pipeline.pdf_line_index import (
    build_pdf_line_index,
    normalize_geometry_match_text,
)
from doc_processing.research_pipeline.s05_postprocess.reference_resolution.equations import (
    build_bbox_index,
)


def _build_pdf(lines: list[str]) -> dict:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()

    line_index = build_pdf_line_index(pdf_bytes)
    assert line_index is not None
    return line_index


def test_line_regions_use_bbox_prior_to_choose_local_match() -> None:
    repeated = "Repeated theorem statement"
    line_index = _build_pdf(
        [
            repeated,
            "Distractor line",
            repeated,
        ]
    )
    target_line = line_index["lines"][2]
    bbox_index = build_bbox_index(
        "doc-1",
        {
            "pages": [
                [
                    {
                        "index": 5,
                        "content": repeated,
                        "bbox_2d": target_line["bbox_2d"],
                    }
                ]
            ]
        },
    )
    assert bbox_index is not None
    resolver = LayoutRegionResolver(
        document_markdown=f"{repeated}\nDistractor line\n{repeated}",
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    line_regions = resolver.line_regions_for_span(
        None,
        None,
        fallback_text=repeated,
        bbox_regions=resolver.regions_for_text(repeated, max_block_span=1, topk=1),
    )

    assert [region["global_line_index"] for region in line_regions] == [2]


def test_geometry_normalization_aligns_unicode_and_latex_tokens() -> None:
    assert normalize_geometry_match_text("α + β ≤ γ") == normalize_geometry_match_text(
        "\\alpha + \\beta <= \\gamma"
    )
