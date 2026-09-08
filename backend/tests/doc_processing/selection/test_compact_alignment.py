from __future__ import annotations

from typing import cast
from uuid import uuid4

import pytest

from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    normalize_geometry_match_text,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import DocumentFragmentSpan, LineRegion
from doc_processing.selection.alignment import build_alignment_page_shard_from_fragments
from doc_processing.selection.shards import (
    AlignmentPageShard,
    AlignmentShardInvariantError,
    SelectionAlignmentIndex,
)


def _line(global_index: int, page_index: int, text: str, y0: float) -> PdfLine:
    return PdfLine(
        page_index=page_index,
        block_index=global_index,
        line_index=0,
        global_line_index=global_index,
        bbox_2d=PdfRect(10, y0, 90, y0 + 10),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def test_compact_mapping_hydrates_canonical_lines_and_resolves_batched_ranges() -> None:
    generation = uuid4()
    canonical = PdfLineIndex(
        pages=[
            PdfPageMeta(page_index=0, width=100, height=100),
            PdfPageMeta(page_index=1, width=100, height=100),
        ],
        lines=[_line(0, 0, "Canonical first", 10), _line(1, 1, "Canonical second", 20)],
    )
    page_zero = AlignmentPageShard(
        page_index=0,
        alignment_json={
            "mappings": [
                {
                    "markdown_start": 0,
                    "markdown_end": 5,
                    "global_pdf_line_index": 0,
                }
            ],
        },
        pipeline_generation_id=generation,
        ocr_revision=3,
        pdf_line_index=canonical,
        markdown_text="first second inferred",
    )
    page_one = AlignmentPageShard(
        page_index=1,
        alignment_json={
            "mappings": [
                {
                    "markdown_start": 6,
                    "markdown_end": 12,
                    "global_pdf_line_index": 1,
                },
                {
                    "markdown_start": 13,
                    "markdown_end": 21,
                    "global_pdf_line_index": None,
                    "page_index": 1,
                    "inferred_bbox": [12.0, 40.0, 88.0, 52.0],
                },
            ],
        },
        pipeline_generation_id=generation,
        ocr_revision=3,
        pdf_line_index=canonical,
        markdown_text="first second inferred",
    )

    index = SelectionAlignmentIndex.from_page_shards((page_zero, page_one))
    first, cross_page, inferred = index.resolve_markdown_spans(
        ((0, 5), (0, 12), (13, 21))
    )

    assert first.line_regions[0]["text_excerpt"] == "Canonical first"
    assert [item["page_index"] for item in cross_page.pdf_regions] == [0, 1]
    assert inferred.pdf_regions == (
        {
            "page_index": 1,
            "bbox_2d": [12.0, 40.0, 88.0, 52.0],
            "coordinate_space": "pdf_page",
        },
    )
    assert inferred.line_regions[0].get("global_line_index") is None
    assert inferred.line_regions[0]["match_mode"] == "inferred"


def test_unmatched_admitted_fragment_persists_only_bounded_inferred_geometry() -> None:
    markdown = "OCR hallucination"
    canonical = PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=100, height=100)],
        lines=[_line(0, 0, "Different PDF text", 10)],
    )
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(markdown),
        pdf_block_region={
            "page_index": 0,
            "block_index": 2,
            "global_block_index": 2,
            "bbox_2d": [8.0, 30.0, 92.0, 44.0],
            "polygon": [[8.0, 30.0], [92.0, 30.0], [92.0, 44.0], [8.0, 44.0]],
            "text_excerpt": markdown,
            "coordinate_space": "pdf_page",
        },
        ocr_block_region=None,
        line_regions=(),
        evidence_kind="coarse",
    )

    shard = build_alignment_page_shard_from_fragments(
        document_id="doc",
        page_index=0,
        pipeline_generation_id=uuid4(),
        ocr_revision=1,
        markdown_text=markdown,
        pdf_line_index=canonical,
        fragment_spans=[fragment],
    )

    assert shard.alignment_json == {
        "mappings": [
            {
                "markdown_start": 0,
                "markdown_end": len(markdown),
                "global_pdf_line_index": None,
                "page_index": 0,
                "inferred_bbox": [8.0, 30.0, 92.0, 44.0],
            }
        ],
    }


def test_exact_mapping_is_intersected_with_page_owned_markdown_range() -> None:
    markdown = "previous page | owning page"
    boundary = markdown.index("owning")
    line = _line(7, 0, markdown, 10)
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(markdown),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(
            cast(
                LineRegion,
                {
                    "global_line_index": 7,
                    "page_index": 0,
                    "block_index": 7,
                    "line_index": 0,
                    "bbox_2d": line.bbox_2d.to_list(),
                    "text_excerpt": markdown,
                    "match_mode": "direct",
                },
            ),
        ),
        evidence_kind="coarse",
    )

    shard = build_alignment_page_shard_from_fragments(
        document_id="doc",
        page_index=0,
        pipeline_generation_id=uuid4(),
        markdown_text=markdown,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100, height=100)],
            lines=[line],
        ),
        fragment_spans=[fragment],
        page_markdown_start=boundary,
        page_markdown_end=len(markdown),
    )

    assert shard.alignment_json["mappings"] == [
        {
            "markdown_start": boundary,
            "markdown_end": len(markdown),
            "global_pdf_line_index": 7,
        }
    ]


def test_exact_and_inferred_page_geometry_cannot_share_owned_markdown() -> None:
    markdown = "exact page\ninferred page"
    boundary = markdown.index("inferred")
    exact_line = _line(0, 0, markdown, 10)
    exact_fragment = DocumentFragmentSpan(
        start=0,
        end=len(markdown),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(
            cast(
                LineRegion,
                {
                    "global_line_index": 0,
                    "page_index": 0,
                    "block_index": 0,
                    "line_index": 0,
                    "bbox_2d": exact_line.bbox_2d.to_list(),
                    "text_excerpt": markdown,
                    "match_mode": "direct",
                },
            ),
        ),
        evidence_kind="coarse",
    )
    inferred_fragment = DocumentFragmentSpan(
        start=0,
        end=len(markdown),
        pdf_block_region={
            "page_index": 1,
            "block_index": 0,
            "global_block_index": 1,
            "bbox_2d": [10.0, 20.0, 90.0, 30.0],
            "polygon": [],
            "text_excerpt": markdown,
            "coordinate_space": "pdf_page",
        },
        ocr_block_region=None,
        line_regions=(),
        evidence_kind="coarse",
    )

    exact_shard = build_alignment_page_shard_from_fragments(
        document_id="doc",
        page_index=0,
        pipeline_generation_id=uuid4(),
        markdown_text=markdown,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100, height=100)],
            lines=[exact_line],
        ),
        fragment_spans=[exact_fragment],
        page_markdown_start=0,
        page_markdown_end=boundary,
    )
    inferred_shard = build_alignment_page_shard_from_fragments(
        document_id="doc",
        page_index=1,
        pipeline_generation_id=uuid4(),
        markdown_text=markdown,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=1, width=100, height=100)],
            lines=[],
        ),
        fragment_spans=[inferred_fragment],
        page_markdown_start=boundary,
        page_markdown_end=len(markdown),
    )

    exact_mapping = exact_shard.alignment_json["mappings"][0]
    inferred_mapping = inferred_shard.alignment_json["mappings"][0]
    assert exact_mapping["global_pdf_line_index"] == 0
    assert inferred_mapping["global_pdf_line_index"] is None
    assert exact_mapping["markdown_end"] <= inferred_mapping["markdown_start"]


def test_markdown_between_ocr_blocks_uses_bounded_neighbor_gap() -> None:
    markdown = "first INSERTED second"
    canonical = PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=100, height=100)], lines=[]
    )

    def fragment(start: int, end: int, bbox: list[float]) -> DocumentFragmentSpan:
        return DocumentFragmentSpan(
            start=start,
            end=end,
            pdf_block_region={
                "page_index": 0,
                "block_index": start,
                "global_block_index": start,
                "bbox_2d": bbox,
                "polygon": [],
                "text_excerpt": markdown[start:end],
                "coordinate_space": "pdf_page",
            },
            ocr_block_region=None,
            line_regions=(),
            evidence_kind="coarse",
        )

    shard = build_alignment_page_shard_from_fragments(
        document_id="doc",
        page_index=0,
        pipeline_generation_id=uuid4(),
        ocr_revision=1,
        markdown_text=markdown,
        pdf_line_index=canonical,
        fragment_spans=[
            fragment(0, 5, [10.0, 10.0, 90.0, 20.0]),
            fragment(15, 21, [20.0, 40.0, 80.0, 50.0]),
        ],
        page_markdown_start=0,
        page_markdown_end=len(markdown),
    )

    inserted = next(
        item
        for item in shard.alignment_json["mappings"]
        if markdown[item["markdown_start"] : item["markdown_end"]] == "INSERTED"
    )
    assert inserted["inferred_bbox"] == [10.0, 20.0, 90.0, 40.0]


def test_mixed_canonical_and_inferred_geometry_is_spatially_ordered() -> None:
    generation = uuid4()
    canonical = PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=100, height=100)],
        lines=[_line(0, 0, "top", 10), _line(1, 0, "bottom", 30)],
    )
    shard = AlignmentPageShard(
        page_index=0,
        alignment_json={
            "mappings": [
                {"markdown_start": 0, "markdown_end": 3, "global_pdf_line_index": 0},
                {
                    "markdown_start": 4,
                    "markdown_end": 10,
                    "global_pdf_line_index": None,
                    "page_index": 0,
                    "inferred_bbox": [10.0, 20.0, 90.0, 25.0],
                },
                {"markdown_start": 11, "markdown_end": 17, "global_pdf_line_index": 1},
            ],
        },
        pipeline_generation_id=generation,
        ocr_revision=1,
        pdf_line_index=canonical,
        markdown_text="top middle bottom",
    )

    resolved = SelectionAlignmentIndex.from_page_shards(
        (shard,)
    ).resolve_markdown_spans(((0, 17),))[0]
    assert [region["bbox_2d"][1] for region in resolved.pdf_regions] == [10, 20.0, 30]


def test_shared_line_fragments_preserve_order_repetition_and_unmapped_text() -> None:
    canonical = PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=100, height=100)],
        lines=[
            _line(0, 0, "Canonical shared", 10),
            _line(1, 0, "Unmapped PDF text", 30),
        ],
    )
    shard = AlignmentPageShard(
        page_index=0,
        alignment_json={
            "mappings": [
                {"markdown_start": 6, "markdown_end": 12, "global_pdf_line_index": 0},
                {"markdown_start": 0, "markdown_end": 5, "global_pdf_line_index": 0},
                {"markdown_start": 6, "markdown_end": 12, "global_pdf_line_index": 0},
            ]
        },
        pipeline_generation_id=uuid4(),
        ocr_revision=1,
        pdf_line_index=canonical,
        markdown_text="first second",
    )

    shared, unmapped = shard.lines
    assert all(mapping.line is shared for mapping in shard.mappings)
    assert [fragment.text for fragment in shared.markdown_fragments] == [
        "second",
        "first",
        "second",
    ]
    assert [
        (fragment.markdown_start, fragment.markdown_end)
        for fragment in shared.markdown_fragments
    ] == [(6, 12), (0, 5), (6, 12)]
    assert shared.bbox_2d == canonical.lines[0].bbox_2d.as_tuple
    assert unmapped.text == "Unmapped PDF text"
    assert unmapped.markdown_fragments == ()
    geometry = SelectionAlignmentIndex.from_page_shards(
        (shard,)
    ).resolve_markdown_spans(((0, 12),))[0]
    assert geometry.pdf_regions == (
        {
            "page_index": 0,
            "bbox_2d": [10.0, 10.0, 90.0, 20.0],
            "coordinate_space": "pdf_page",
        },
    )


@pytest.mark.parametrize(
    ("global_index", "end", "match"),
    [
        (1, 5, "another page"),
        (99, 5, "missing canonical PDF line"),
        (0, 6, "exceeds OCR Markdown"),
    ],
)
def test_compact_mapping_admission_checks_target_page_and_source_bounds(
    global_index: int,
    end: int,
    match: str,
) -> None:
    canonical = PdfLineIndex(
        pages=[PdfPageMeta(page_index=i, width=100, height=100) for i in (0, 1)],
        lines=[_line(0, 0, "First page", 10), _line(1, 1, "Second page", 10)],
    )
    with pytest.raises(AlignmentShardInvariantError, match=match):
        AlignmentPageShard(
            page_index=0,
            alignment_json={
                "mappings": [
                    {
                        "markdown_start": 0,
                        "markdown_end": end,
                        "global_pdf_line_index": global_index,
                    }
                ]
            },
            pipeline_generation_id=uuid4(),
            ocr_revision=1,
            pdf_line_index=canonical,
            markdown_text="first",
        )


def test_hydration_uses_page_membership_without_rescanning_canonical_lines() -> None:
    class CountedLines(list[PdfLine]):
        full_scans = 0
        positional_reads = 0

        def __iter__(self):
            self.full_scans += 1
            return super().__iter__()

        def __getitem__(self, position):
            self.positional_reads += 1
            return super().__getitem__(position)

    # Storage positions, page ordering, and canonical identity are deliberately
    # different. Using a global ID as a list offset corrupts this fixture.
    lines = CountedLines(
        [
            _line(701, 1, "Second page first", 10),
            _line(17, 0, "First page first", 10),
            _line(209, 1, "Second page second", 30),
            _line(41, 0, "First page second", 30),
        ]
    )
    canonical = PdfLineIndex(
        pages=[PdfPageMeta(page, 100, 100) for page in range(3)],
        lines=lines,
    )
    lines.full_scans = 0
    lines.positional_reads = 0
    generation = uuid4()
    page_ids = ((17, 41), (701, 209), ())
    shards = tuple(
        AlignmentPageShard(
            page_index=page,
            alignment_json={
                "mappings": [
                    {
                        "markdown_start": 0,
                        "markdown_end": 5,
                        "global_pdf_line_index": global_id,
                    }
                    for global_id in ids
                ]
                + [
                    {
                        "markdown_start": 6,
                        "markdown_end": 12,
                        "global_pdf_line_index": None,
                        "page_index": page,
                        "inferred_bbox": [10.0, 50.0, 90.0, 60.0],
                    }
                ],
            },
            pipeline_generation_id=generation,
            ocr_revision=1,
            pdf_line_index=canonical,
            markdown_text="first second",
        )
        for page, ids in enumerate(page_ids)
    )
    assert lines.full_scans == 0
    assert lines.positional_reads == len(lines)
    index = SelectionAlignmentIndex.from_page_shards(shards)
    for page, ids in enumerate(page_ids):
        assert (
            tuple(line.global_line_index for line in index.lines_for_page(page)) == ids
        )
        mappings = index.mappings_for_page(page)
        assert len(mappings) == len(ids) + 1
        assert mappings[-1].is_inferred
        assert all(mapping.page_index == page for mapping in mappings)
        assert index.lines_for_page(page) is index.lines_for_page(page)
        assert index.mappings_for_page(page) is mappings
    assert index.lines_for_page(99) == ()
    assert index.mappings_for_page(99) == ()
    assert {item.page_index for item in index.mappings_for_markdown_span(0, 12)} == {
        0,
        1,
        2,
    }
    with pytest.raises(TypeError):
        canonical.lines_by_global_index[17] = lines[0]  # type: ignore[index]
