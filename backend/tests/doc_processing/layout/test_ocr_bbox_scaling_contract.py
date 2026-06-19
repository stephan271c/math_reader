from __future__ import annotations

import math

import pymupdf
import pytest

from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    build_document_statement_bbox_index,
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.fragment_span_builder import (
    build_pdf_backed_document_fragment_spans,
    build_pdf_backed_page_fragment_spans,
)
from doc_processing.layout.geometry import (
    bbox_to_tuple,
    block_to_pdf_region,
    scale_ocr_1000_bbox_to_page,
)
from doc_processing.layout.layout_regions import LayoutRegionResolver
from doc_processing.layout.layout_regions import TextLayoutRegionResolver
from doc_processing.layout.layout_region_types import block_to_ocr_region
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.pdf_line_index import PdfLineIndex, build_pdf_line_index


def _bbox_values(bbox: list[float] | PdfRect) -> list[float]:
    return bbox.to_list() if isinstance(bbox, PdfRect) else bbox


def _ocr_1000_bbox_from_pdf_bbox(
    line_index: PdfLineIndex, bbox: list[float] | PdfRect
) -> list[int]:
    page = line_index.pages[0]
    values = _bbox_values(bbox)
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _bbox_as_ocr_1000_units(line_index: PdfLineIndex, line_position: int) -> list[int]:
    return _ocr_1000_bbox_from_pdf_bbox(
        line_index, line_index.lines[line_position].bbox_2d
    )


def _ocr_block(
    *,
    index: int,
    content: str,
    bbox_2d: list[int],
    native_label: str = "paragraph",
) -> GlmOcrTextBlock:
    bbox = list(bbox_2d)
    return {
        "index": index,
        "label": "text",
        "native_label": native_label,
        "bbox_2d": bbox,
        "polygon": [
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
        ],
        "content": content,
    }


def _build_pdf(lines: list[str]) -> PdfLineIndex:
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


def test_bbox_to_tuple_does_not_infer_ocr_1000_coordinates() -> None:
    assert bbox_to_tuple(
        [0, 100, 900, 1000],
        page_width=360,
        page_height=400,
    ) == (0.0, 100.0, 900.0, 1000.0)


def test_scale_ocr_1000_bbox_to_page_accepts_1001_artifact() -> None:
    rect = scale_ocr_1000_bbox_to_page(
        [0, 10, 1001, 1000],
        page_width=360,
        page_height=400,
    )
    assert rect is not None
    assert rect.to_list() == pytest.approx([0.0, 4.0, 360.36, 400.0])


def test_block_to_pdf_region_scales_polygon_without_mutating_bbox_index() -> None:
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=2,
                    content="Scaled region",
                    bbox_2d=[100, 200, 300, 400],
                )
            ]
        ],
    )
    block = bbox_index["blocks"][0]

    region = block_to_pdf_region(
        block,
        {0: {"width": 600.0, "height": 800.0}},
    )

    assert region is not None
    assert region["coordinate_space"] == "pdf_page"
    assert region["bbox_2d"] == pytest.approx([60.0, 160.0, 180.0, 320.0])
    assert len(region["polygon"]) == 4
    for actual, expected in zip(
        region["polygon"],
        (
            [60.0, 160.0],
            [180.0, 160.0],
            [180.0, 320.0],
            [60.0, 320.0],
        ),
        strict=True,
    ):
        assert actual == pytest.approx(expected)
    assert bbox_index["blocks"][0]["bbox_2d"] == [100, 200, 300, 400]
    assert bbox_index["blocks"][0]["polygon"] == [
        [100, 200],
        [300, 200],
        [300, 400],
        [100, 400],
    ]


def test_block_to_ocr_region_preserves_ocr_1000_geometry() -> None:
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=3,
                    content="OCR page-normalized geometry",
                    bbox_2d=[10, 20, 100, 40],
                )
            ]
        ],
    )

    region = block_to_ocr_region(bbox_index["blocks"][0])

    assert region["coordinate_space"] == "ocr_1000"
    assert region["bbox_2d"] == [10, 20, 100, 40]
    assert region["polygon"] == [
        [10, 20],
        [100, 20],
        [100, 40],
        [10, 40],
    ]


def test_block_to_pdf_region_without_page_meta_returns_none() -> None:
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=3,
                    content="Missing page metadata",
                    bbox_2d=[10, 20, 100, 40],
                )
            ]
        ],
    )

    region = block_to_pdf_region(bbox_index["blocks"][0], {})

    assert region is None
    assert bbox_index["blocks"][0]["bbox_2d"] == [10, 20, 100, 40]
    assert bbox_index["blocks"][0]["polygon"] == [
        [10, 20],
        [100, 20],
        [100, 40],
        [10, 40],
    ]


def test_pdf_backed_fragment_builder_without_page_meta_does_not_use_ocr_bbox_as_pdf() -> (
    None
):
    markdown = "PDF-backed missing metadata."
    canonical_bbox = [10, 20, 100, 40]
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [[_ocr_block(index=31, content=markdown, bbox_2d=canonical_bbox)]],
    )

    fragments = build_pdf_backed_document_fragment_spans(
        markdown,
        bbox_index,
        PdfLineIndex(pages=[], lines=[], page_to_lines={}),
    )

    assert len(fragments) == 1
    assert fragments[0].pdf_block_region is None
    assert fragments[0].ocr_block_region is not None
    assert fragments[0].ocr_block_region["coordinate_space"] == "ocr_1000"
    assert fragments[0].ocr_block_region["bbox_2d"] == canonical_bbox
    assert fragments[0].line_regions == ()
    assert bbox_index["blocks"][0]["bbox_2d"] == canonical_bbox


def test_text_layout_resolver_returns_ocr_regions_without_pdf_api() -> None:
    markdown = "OCR-only theorem statement."
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [[_ocr_block(index=32, content=markdown, bbox_2d=[10, 20, 100, 40])]],
    )
    resolver = TextLayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
    )

    assert resolver.document_fragment_spans
    assert not hasattr(resolver.document_fragment_spans[0], "pdf_block_region")
    assert not hasattr(resolver.document_fragment_spans[0], "line_regions")
    assert resolver.document_fragment_spans[0].ocr_block_region["coordinate_space"] == (
        "ocr_1000"
    )
    assert not hasattr(resolver, "pdf_line_index")
    assert not hasattr(resolver, "pdf_page_meta")
    assert not hasattr(resolver, "regions_for_span")
    assert not hasattr(resolver, "line_regions_for_span")

    regions = resolver.ocr_regions_for_span(0, len(markdown))

    assert len(regions) == 1
    assert regions[0]["coordinate_space"] == "ocr_1000"
    assert regions[0]["bbox_2d"] == [10, 20, 100, 40]


def test_document_fragment_builder_scales_ocr_1000_regions_directly() -> None:
    line_index = _build_pdf(["First line.", "Second line."])
    markdown = "First line."
    canonical_bbox = _bbox_as_ocr_1000_units(line_index, 0)
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=0, content=markdown, bbox_2d=canonical_bbox),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ],
    )

    fragments = build_pdf_backed_document_fragment_spans(
        markdown, bbox_index, line_index
    )

    assert fragments
    assert fragments[0].ocr_block_region is None
    assert fragments[0].pdf_block_region is not None
    assert fragments[0].pdf_block_region["coordinate_space"] == "pdf_page"
    assert fragments[0].pdf_block_region["bbox_2d"] == pytest.approx(
        line_index.lines[0].bbox_2d.to_list(),
        abs=0.5,
    )
    assert fragments[0].line_regions
    assert fragments[0].line_regions[0]["global_line_index"] == 0
    assert fragments[0].line_regions[0]["geometry_relation"] == "contained"
    assert bbox_index["blocks"][0]["bbox_2d"] == canonical_bbox


def test_page_fragment_builder_scales_ocr_1000_regions_directly() -> None:
    line_index = _build_pdf(["First line.", "Second line."])
    markdown = "First line."
    canonical_bbox = _bbox_as_ocr_1000_units(line_index, 0)
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=0, content=markdown, bbox_2d=canonical_bbox),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ],
        page_index=0,
    )

    fragments, next_cursor = build_pdf_backed_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
        page_index=0,
        start_cursor=0,
    )

    assert fragments
    assert next_cursor == len(markdown)
    assert fragments[0].ocr_block_region is None
    assert fragments[0].pdf_block_region is not None
    assert fragments[0].pdf_block_region["coordinate_space"] == "pdf_page"
    assert fragments[0].pdf_block_region["bbox_2d"] == pytest.approx(
        line_index.lines[0].bbox_2d.to_list(),
        abs=0.5,
    )
    assert fragments[0].line_regions
    assert fragments[0].line_regions[0]["global_line_index"] == 0
    assert fragments[0].line_regions[0]["geometry_relation"] == "contained"
    assert bbox_index["blocks"][0]["bbox_2d"] == canonical_bbox


def test_layout_resolver_keeps_canonical_index_while_scaling_ocr_1000_regions() -> None:
    line_index = _build_pdf(["First line.", "Second line."])
    markdown = "First line."
    canonical_bbox = _bbox_as_ocr_1000_units(line_index, 0)
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=0, content=markdown, bbox_2d=canonical_bbox),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ],
    )

    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    assert resolver.bbox_index is bbox_index
    assert resolver.bbox_index["blocks"][0]["bbox_2d"] == canonical_bbox

    direct_line_regions = [
        line_region
        for fragment in resolver.document_fragment_spans
        for line_region in fragment.line_regions
        if line_region.get("global_line_index") == 0
    ]
    assert len(direct_line_regions) == 1
    assert direct_line_regions[0]["match_mode"] == "direct"
    assert direct_line_regions[0]["geometry_relation"] == "contained"
    assert direct_line_regions[0]["bbox_2d"] == pytest.approx(
        line_index.lines[0].bbox_2d.to_list(),
        abs=0.5,
    )

    regions = resolver.regions_for_span(
        0,
        len(markdown),
        fallback_text=markdown,
        max_block_span=1,
        topk=1,
    )

    assert regions
    assert regions[0]["coordinate_space"] == "pdf_page"
    assert regions[0]["bbox_2d"] == pytest.approx(
        line_index.lines[0].bbox_2d.to_list(),
        abs=0.5,
    )
    assert regions[0]["bbox_2d"] != canonical_bbox
