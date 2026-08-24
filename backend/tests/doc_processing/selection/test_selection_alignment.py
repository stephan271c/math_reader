"""Tests for doc_processing.selection.alignment.

Scenario map:
- exact line alignment, normalization differences, compact PDF lines, bounded
  interpolation, unbounded gaps, unmapped raw PDF lines, page-local OCR indexing,
  and shard JSON/source-hash shape.
"""

from __future__ import annotations

import json
import math
from typing import Any, cast
from uuid import UUID

import pymupdf
import pytest

from doc_processing.layout.artifacts.bbox_index import (
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBlocksPayload,
    OcrPageBlocks,
    OcrTextBlock,
    OcrTextBlockLabel,
)
from doc_processing.layout.layout_region_types import (
    DocumentFragmentSpan,
    LineRegion,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    build_pdf_line_index,
    normalize_geometry_match_text,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.selection.alignment import (
    AlignmentBuildInvariantError,
    build_alignment_page_shard_from_fragments,
    iter_alignment_page_shards,
)
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from doc_processing.selection.compact_page_ownership import (
    PageMarkdownRange,
    partition_markdown_across_ocr_pages,
)
from tests.alignment_fixtures import alignment_source_fixture

_SYNTHETIC_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000001")


def _bbox_values(bbox: list[float] | PdfRect) -> list[float]:
    return bbox.to_list() if isinstance(bbox, PdfRect) else bbox


def _union_bbox(*bboxes: list[float] | PdfRect | None) -> list[float]:
    filtered = [bbox for bbox in bboxes if bbox is not None]
    assert filtered
    return [
        min(_bbox_values(bbox)[0] for bbox in filtered),
        min(_bbox_values(bbox)[1] for bbox in filtered),
        max(_bbox_values(bbox)[2] for bbox in filtered),
        max(_bbox_values(bbox)[3] for bbox in filtered),
    ]


def _polygon_from_bbox(bbox: list[int]) -> list[list[int]]:
    return [
        [bbox[0], bbox[1]],
        [bbox[2], bbox[1]],
        [bbox[2], bbox[3]],
        [bbox[0], bbox[3]],
    ]


def _ocr_1000_bbox_from_pdf_bbox(
    pdf_line_index: PdfLineIndex,
    bbox: list[float] | PdfRect,
    *,
    page_index: int = 0,
) -> list[int]:
    page = next(page for page in pdf_line_index.pages if page.page_index == page_index)
    values = _bbox_values(bbox)
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _ocr_block(
    *,
    index: int,
    content: str,
    bbox_2d: list[int] | None = None,
    label: OcrTextBlockLabel = "text",
    native_label: str = "paragraph",
) -> OcrTextBlock:
    bbox = list(bbox_2d) if bbox_2d is not None else [0, 0, 1000, 1000]
    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox,
        "polygon": _polygon_from_bbox(bbox),
        "content": content,
    }


def _build_pdf_bytes(lines: list[str]) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _build_multi_page_pdf_bytes(pages: list[list[str]]) -> bytes:
    document = pymupdf.open()
    for page_lines in pages:
        page = document.new_page(width=360, height=400)
        y = 72.0
        for line in page_lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def test_alignment_source_snapshot_allows_blank_page_with_retained_ocr_elsewhere() -> (
    None
):
    markdown_text = "Retained OCR line."
    ocr_blocks: OcrBlocksPayload = [[], [_ocr_block(index=0, content=markdown_text)]]

    snapshot = AlignmentSourceSnapshot(
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        content=CanonicalOcrContent(
            markdown=markdown_text,
            blocks=ocr_blocks,
        ),
    )

    assert snapshot.pipeline_generation_id == _SYNTHETIC_GENERATION_ID


def test_alignment_snapshot_requires_uuid_generation() -> None:
    content = CanonicalOcrContent(
        markdown="Canonical OCR",
        blocks=[[_ocr_block(index=0, content="Canonical OCR")]],
    )
    with pytest.raises(TypeError, match="pipeline_generation_id"):
        AlignmentSourceSnapshot(
            pipeline_generation_id="not-a-uuid",  # type: ignore[arg-type]
            content=content,
        )


def test_alignment_borrows_canonical_blocks_without_copying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown_text = "Borrowed canonical OCR."
    source_pdf = _build_pdf_bytes([markdown_text])
    content = CanonicalOcrContent(
        markdown=markdown_text,
        blocks=_ocr_blocks_for_pdf_text(source_pdf, markdown_text),
    )
    real_copy_blocks = CanonicalOcrContent.copy_blocks
    blocks_before = real_copy_blocks(content)

    def unexpected_copy(_content: CanonicalOcrContent) -> OcrBlocksPayload:
        raise AssertionError("read-only OCR consumer requested a mutable copy")

    monkeypatch.setattr(CanonicalOcrContent, "copy_blocks", unexpected_copy)

    source = AlignmentSourceSnapshot(
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        content=content,
    )
    shards = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=source,
            pdf_line_index=build_pdf_line_index(source_pdf),
        )
    )

    assert len(shards) == 1
    assert shards[0].pipeline_generation_id == source.pipeline_generation_id
    assert [line.text for line in shards[0].lines] == [markdown_text]
    assert real_copy_blocks(content) == blocks_before


def _pdf_line(
    *,
    text: str,
    bbox_2d: list[float],
    page_index: int = 0,
    block_index: int = 0,
    line_index: int = 0,
    global_line_index: int = 0,
) -> PdfLine:
    return PdfLine(
        page_index=page_index,
        block_index=block_index,
        line_index=line_index,
        global_line_index=global_line_index,
        bbox_2d=PdfRect.from_bbox(bbox_2d),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def test_page_shard_summary_ignores_zero_length_markdown_fragment() -> None:
    markdown_text = "abcdef"
    line = _pdf_line(text="abcdef", bbox_2d=[0, 0, 100, 20])
    fragment = DocumentFragmentSpan(
        start=2,
        end=2,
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
                    "bbox_2d": [0, 0, 100, 20],
                    "text_excerpt": "abcdef",
                    "match_mode": "inferred",
                },
            ),
        ),
        evidence_kind="coarse",
    )

    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=20.0)],
            lines=[line],
        ),
        fragment_spans=[fragment],
    )

    assert shard.alignment_json == {"mappings": []}


def test_duplicate_fragment_offsets_merge_provenance_without_duplicate_truth() -> None:
    markdown_text = "Alpha beta."
    line = _pdf_line(text=markdown_text, bbox_2d=[0, 0, 100, 20])
    common_region: dict[str, object] = {
        "global_line_index": 0,
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0, 0, 100, 20],
        "text_excerpt": markdown_text,
        "match_mode": "inferred",
    }
    fragments = [
        DocumentFragmentSpan(
            start=0,
            end=len(markdown_text),
            pdf_block_region=None,
            ocr_block_region=None,
            line_regions=(
                cast(LineRegion, {**common_region, "inference_reason": reason}),
            ),
            evidence_kind="coarse",
        )
        for reason in ("fuzzy_anchor", "gapped_edge")
    ]

    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=20.0)],
            lines=[line],
        ),
        fragment_spans=fragments,
    )

    assert shard.alignment_json == {
        "mappings": [
            {
                "markdown_start": 0,
                "markdown_end": len(markdown_text),
                "global_pdf_line_index": 0,
            }
        ],
    }


def _ocr_blocks_for_pdf_text(pdf_bytes: bytes, content: str) -> OcrBlocksPayload:
    line_index = build_pdf_line_index(pdf_bytes)
    page: OcrPageBlocks = [
        _ocr_block(
            index=0,
            content=content,
            bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                line_index,
                _union_bbox(*(line.bbox_2d for line in line_index.lines)),
            ),
        )
    ]
    return [page]


def _bbox_as_ocr_1000_units(pdf_bytes: bytes, line_index: int) -> list[int]:
    pdf_line_index = build_pdf_line_index(pdf_bytes)
    page = pdf_line_index.pages[0]
    bbox = pdf_line_index.lines[line_index].bbox_2d
    values = bbox.to_list()
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _page_alignment_json(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes,
) -> dict[str, Any]:
    shards = list(
        iter_alignment_page_shards(
            document_id=document_id,
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                content=CanonicalOcrContent(
                    markdown=markdown_text,
                    blocks=ocr_blocks,
                ),
            ),
            pdf_line_index=build_pdf_line_index(source_pdf),
        )
    )
    assert len(shards) == 1
    return shards[0].alignment_json


def _build_page_alignment_for_fragment_lines(
    *,
    markdown_text: str,
    line_texts: list[str],
    line_region_overrides: list[dict[str, object]] | None = None,
) -> dict[str, Any]:
    lines = [
        _pdf_line(
            text=text,
            bbox_2d=[0, index * 20, 100, (index + 1) * 20],
            line_index=index,
            global_line_index=index,
        )
        for index, text in enumerate(line_texts)
    ]
    line_regions = tuple(
        cast(
            LineRegion,
            {
                "global_line_index": line.global_line_index,
                "page_index": line.page_index,
                "block_index": line.block_index,
                "line_index": line.line_index,
                "bbox_2d": line.bbox_2d.to_list(),
                "text_excerpt": line.text,
                "match_mode": "inferred",
                **(
                    line_region_overrides[index]
                    if line_region_overrides is not None
                    else {}
                ),
            },
        )
        for index, line in enumerate(lines)
    )
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(markdown_text),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=line_regions,
        evidence_kind="coarse",
    )
    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=100.0)],
            lines=lines,
        ),
        fragment_spans=[fragment],
    )
    return shard.alignment_json


def test_page_ownership_uses_later_repeated_header_with_ordered_context() -> None:
    markdown = "Intro\nShared\nEnd zero\nShared\nEnd one"
    second_header_start = markdown.rindex("Shared")
    blocks: OcrBlocksPayload = [
        [
            _ocr_block(index=0, content="Intro"),
            _ocr_block(index=1, content="Shared"),
            _ocr_block(index=2, content="End zero"),
        ],
        [
            _ocr_block(index=0, content="Shared"),
            _ocr_block(index=1, content="End one"),
        ],
    ]

    owned_ranges = partition_markdown_across_ocr_pages(markdown, blocks)

    assert owned_ranges == (
        PageMarkdownRange(start=0, end=second_header_start),
        PageMarkdownRange(start=second_header_start, end=len(markdown)),
    )
    assert "End zero" in markdown[owned_ranges[0].start : owned_ranges[0].end]
    assert markdown[owned_ranges[1].start :].startswith("Shared\nEnd one")


def test_page_ownership_prefers_first_equal_coverage_compact_anchor() -> None:
    markdown = "Intro\nEnd zero\nShared\nInserted Shared\nEnd one"
    first_header_start = markdown.index("Shared")
    blocks: OcrBlocksPayload = [
        [
            _ocr_block(index=0, content="Intro"),
            _ocr_block(index=1, content="End zero"),
        ],
        [
            _ocr_block(index=0, content="Shared"),
            _ocr_block(index=1, content="End one"),
        ],
    ]

    owned_ranges = partition_markdown_across_ocr_pages(markdown, blocks)

    assert owned_ranges == (
        PageMarkdownRange(start=0, end=first_header_start),
        PageMarkdownRange(start=first_header_start, end=len(markdown)),
    )
    assert markdown[owned_ranges[1].start : owned_ranges[1].end] == (
        "Shared\nInserted Shared\nEnd one"
    )


def test_page_ownership_prefers_first_anchor_before_repeated_leading_block() -> None:
    markdown = "Intro\nEnd zero\nShared\nInserted Shared\nMiddle\nEnd one"
    first_header_start = markdown.index("Shared")
    blocks: OcrBlocksPayload = [
        [
            _ocr_block(index=0, content="Intro"),
            _ocr_block(index=1, content="End zero"),
        ],
        [
            _ocr_block(index=0, content="Shared"),
            _ocr_block(index=1, content="Middle"),
            _ocr_block(index=2, content="End one"),
        ],
    ]

    owned_ranges = partition_markdown_across_ocr_pages(markdown, blocks)

    assert owned_ranges[0] == PageMarkdownRange(0, first_header_start)
    assert owned_ranges[1] == PageMarkdownRange(first_header_start, len(markdown))
    assert "Inserted Shared" in markdown[owned_ranges[1].start : owned_ranges[1].end]


def test_repeated_header_ownership_keeps_inserted_markdown_total_and_ordered() -> None:
    markdown = "Intro\nShared\nInserted zero\nEnd zero\nShared\nInserted one\nEnd one"
    second_header_start = markdown.rindex("Shared")
    blocks: OcrBlocksPayload = [
        [
            _ocr_block(index=0, content="Intro"),
            _ocr_block(index=1, content="Shared"),
            _ocr_block(index=2, content="End zero"),
        ],
        [
            _ocr_block(index=0, content="Shared"),
            _ocr_block(index=1, content="End one"),
        ],
    ]

    owned_ranges = partition_markdown_across_ocr_pages(markdown, blocks)

    assert owned_ranges[0] == PageMarkdownRange(0, second_header_start)
    assert owned_ranges[1] == PageMarkdownRange(second_header_start, len(markdown))
    assert "Inserted zero" in markdown[owned_ranges[0].start : owned_ranges[0].end]
    assert "Inserted one" in markdown[owned_ranges[1].start : owned_ranges[1].end]
    assert "".join(markdown[item.start : item.end] for item in owned_ranges) == markdown


def test_adjacent_image_only_pages_have_deterministic_contiguous_ownership() -> None:
    markdown = "Page zero\nUnanchored middle\nPage three"
    blocks: OcrBlocksPayload = [
        [_ocr_block(index=0, content="Page zero")],
        [_ocr_block(index=0, content="", label="image")],
        [],
        [_ocr_block(index=0, content="Page three")],
    ]

    first = partition_markdown_across_ocr_pages(markdown, blocks)
    second = partition_markdown_across_ocr_pages(markdown, blocks)

    assert first == second
    assert first[0] == PageMarkdownRange(0, len("Page zero"))
    assert first[-1].start == markdown.index("Page three")
    assert first[-1].end == len(markdown)
    assert all(left.end == right.start for left, right in zip(first, first[1:]))


def test_repeated_anchor_looks_ahead_across_image_only_page() -> None:
    markdown = "Shared\nInserted\nEnd\nImage caption\nShared\nEnd"
    later_header_start = markdown.rindex("Shared")
    blocks: OcrBlocksPayload = [
        [
            _ocr_block(index=0, content="Shared"),
            _ocr_block(index=1, content="End"),
        ],
        [_ocr_block(index=0, content="", label="image")],
        [
            _ocr_block(index=0, content="Shared"),
            _ocr_block(index=1, content="End"),
        ],
    ]

    first = partition_markdown_across_ocr_pages(markdown, blocks)
    second = partition_markdown_across_ocr_pages(markdown, blocks)

    assert first == second
    assert first[2] == PageMarkdownRange(later_header_start, len(markdown))
    assert "Inserted" in markdown[first[0].start : first[0].end]
    assert "Image caption" in markdown[first[1].start : first[1].end]
    assert "".join(markdown[item.start : item.end] for item in first) == markdown
    assert all(left.end == right.start for left, right in zip(first, first[1:]))


def test_build_alignment_page_shard_rejects_mismatched_pdf_page_meta() -> None:
    with pytest.raises(AlignmentBuildInvariantError, match="mismatched page_index"):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
            markdown_text="",
            pdf_line_index=PdfLineIndex(
                pages=[PdfPageMeta(page_index=1, width=100.0, height=100.0)],
                lines=[],
            ),
            fragment_spans=[],
        )


# ---------------------------------------------------------------------------
# iter_alignment_page_shards
# ---------------------------------------------------------------------------


class TestIterAlignmentPageShards:
    def test_basic_page_shard_structure(self) -> None:
        source_fixture = alignment_source_fixture("First sentence. Second sentence.")

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=source_fixture.markdown_text,
                        blocks=source_fixture.ocr_blocks,
                    ),
                ),
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            )
        )

        assert len(shards) == 1
        shard = shards[0]
        payload = shard.alignment_json
        assert shard.page_index == 0
        assert set(payload) == {"mappings"}
        assert payload["mappings"] == [
            {
                "markdown_start": 0,
                "markdown_end": len(source_fixture.markdown_text),
                "global_pdf_line_index": 0,
            }
        ]

    def test_pipeline_generation_is_preserved(self) -> None:
        source_fixture = alignment_source_fixture("Test.")

        shard1 = next(
            iter_alignment_page_shards(
                document_id="doc1",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=source_fixture.markdown_text,
                        blocks=source_fixture.ocr_blocks,
                    ),
                ),
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            )
        )
        shard2 = next(
            iter_alignment_page_shards(
                document_id="doc2",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=source_fixture.markdown_text,
                        blocks=source_fixture.ocr_blocks,
                    ),
                ),
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            )
        )

        assert shard1.pipeline_generation_id == shard2.pipeline_generation_id

    def test_snapshot_ocr_blocks_do_not_drift_after_caller_mutation(self) -> None:
        md = "Stable OCR line."
        pdf_bytes = _build_pdf_bytes([md])
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)
        source = AlignmentSourceSnapshot(
            pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
            content=CanonicalOcrContent(
                markdown=md,
                blocks=blocks,
            ),
        )
        expected_generation_id = source.pipeline_generation_id

        first_block = cast(OcrTextBlock, blocks[0][0])
        first_block["content"] = "Mutated OCR line."
        blocks.append([_ocr_block(index=1, content="Injected OCR page.")])

        returned_blocks = source.content.copy_blocks()
        assert returned_blocks[0][0]["content"] == md
        returned_first_block = cast(OcrTextBlock, returned_blocks[0][0])
        returned_first_block["content"] = "Direct mutation."
        returned_first_block.update({"content": "Merged OCR line."})
        returned_blocks.append([_ocr_block(index=1, content="Returned OCR page.")])

        assert source.content.copy_blocks()[0][0]["content"] == md
        assert source.content.page_count == 1
        assert source.content.copy_blocks()[0][0]["content"] == md

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=source,
                pdf_line_index=build_pdf_line_index(pdf_bytes),
            )
        )

        assert len(shards) == 1
        assert shards[0].pipeline_generation_id == expected_generation_id
        assert "pipeline_generation_id" not in shards[0].alignment_json
        assert [line.text for line in shards[0].lines] == [md]

    def test_page_shard_contains_line_records(self) -> None:
        pdf_bytes = _build_pdf_bytes(["First line.", "Second line."])
        md = "First line.\nSecond line."
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        assert len(payload["mappings"]) == 2
        assert payload["mappings"][0]["global_pdf_line_index"] == 0
        assert payload["mappings"][1]["global_pdf_line_index"] == 1

    def test_page_shards_preserve_global_line_indices_for_multi_page_pdf(self) -> None:
        pdf_bytes = _build_multi_page_pdf_bytes(
            [["Page one first.", "Page one second."], ["Page two first."]]
        )
        md = "Page one first.\nPage one second.\nPage two first."
        blocks: OcrBlocksPayload = [
            [_ocr_block(index=0, content="Page one first.\nPage one second.")],
            [_ocr_block(index=0, content="Page two first.")],
        ]

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=blocks,
                    ),
                ),
                pdf_line_index=build_pdf_line_index(pdf_bytes),
            )
        )
        assert [shard.page_index for shard in shards] == [0, 1]
        assert [
            mapping["global_pdf_line_index"]
            for mapping in shards[0].alignment_json["mappings"]
        ] == [
            0,
            1,
        ]
        assert [
            mapping["global_pdf_line_index"]
            for mapping in shards[1].alignment_json["mappings"]
        ] == [2]
        assert [
            mapping["global_pdf_line_index"]
            for shard in shards
            for mapping in shard.alignment_json["mappings"]
        ] == [0, 1, 2]

    def test_inferred_markdown_respects_page_ownership_boundaries(self) -> None:
        page_zero = "Page zero anchor."
        page_one = "Page one anchor."
        inserted = "Inserted before the next page anchor."
        trailing = "Inserted after the final page anchor."
        md = f"{page_zero}\n{inserted}\n{page_one}\n{trailing}"
        pdf_bytes = _build_multi_page_pdf_bytes([[page_zero], [page_one]])
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content=page_zero,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                )
            ],
            [
                _ocr_block(
                    index=0,
                    content=page_one,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 1),
                )
            ],
        ]
        owned_ranges = partition_markdown_across_ocr_pages(md, blocks)

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(markdown=md, blocks=blocks),
                ),
                pdf_line_index=build_pdf_line_index(pdf_bytes),
            )
        )

        inferred_by_text = {
            md[mapping["markdown_start"] : mapping["markdown_end"]]: (
                shard.page_index,
                mapping,
            )
            for shard in shards
            for mapping in shard.alignment_json["mappings"]
            if mapping["global_pdf_line_index"] is None
        }
        inserted_page, inserted_mapping = inferred_by_text[inserted]
        trailing_page, trailing_mapping = inferred_by_text[trailing]

        assert inserted_page == 0
        assert trailing_page == 1
        assert owned_ranges[0].start <= inserted_mapping["markdown_start"]
        assert inserted_mapping["markdown_end"] <= owned_ranges[0].end
        assert owned_ranges[1].start <= trailing_mapping["markdown_start"]
        assert trailing_mapping["markdown_end"] <= owned_ranges[1].end
        all_ranges = sorted(
            (mapping["markdown_start"], mapping["markdown_end"])
            for shard in shards
            for mapping in shard.alignment_json["mappings"]
        )
        assert all(start < end for start, end in all_ranges)

    def test_repaired_page_anchor_bounds_every_compact_mapping(self) -> None:
        markdown = "Intro\nEnd zero\nShared\nInserted Shared\nEnd one"
        pdf_bytes = _build_multi_page_pdf_bytes(
            [["Intro", "End zero"], ["Shared", "End one"]]
        )
        pdf_line_index = build_pdf_line_index(pdf_bytes)
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content="Intro",
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                ),
                _ocr_block(
                    index=1,
                    content="End zero",
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                ),
            ],
            [
                _ocr_block(
                    index=0,
                    content="Shared",
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 1),
                ),
                _ocr_block(
                    index=1,
                    content="End one",
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 1),
                ),
            ],
        ]
        owned_ranges = partition_markdown_across_ocr_pages(markdown, blocks)

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(markdown=markdown, blocks=blocks),
                ),
                pdf_line_index=pdf_line_index,
            )
        )

        assert owned_ranges[1].start == markdown.index("Shared")
        for shard in shards:
            owned_range = owned_ranges[shard.page_index]
            for mapping in shard.alignment_json["mappings"]:
                assert owned_range.start <= mapping["markdown_start"]
                assert mapping["markdown_end"] <= owned_range.end
                assert (
                    sum(
                        item.start <= mapping["markdown_start"]
                        and mapping["markdown_end"] <= item.end
                        for item in owned_ranges
                    )
                    == 1
                )

    def test_skipped_earlier_ocr_blocks_do_not_shift_page_local_selection_mapping(
        self,
    ) -> None:
        pdf_bytes = _build_multi_page_pdf_bytes(
            [["Earlier retained block."], ["Target page line."]]
        )
        pdf_line_index = build_pdf_line_index(pdf_bytes)
        md = "Earlier retained block.\nTarget page line."
        ocr_blocks: OcrBlocksPayload = [
            [
                _ocr_block(index=4, content=""),
                _ocr_block(
                    index=5,
                    content="Earlier retained block.",
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        pdf_line_index,
                        pdf_line_index.lines[0].bbox_2d,
                        page_index=0,
                    ),
                ),
                _ocr_block(index=6, content="   "),
            ],
            [
                _ocr_block(
                    index=9,
                    content="Target page line.",
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        pdf_line_index,
                        pdf_line_index.lines[1].bbox_2d,
                        page_index=1,
                    ),
                ),
            ],
        ]
        page_one_index = build_selection_page_geometry_bbox_index(
            "test-doc",
            ocr_blocks,
            page_index=1,
        )
        page_one_mode = page_one_index.get("mode")
        page_one_page_to_blocks = page_one_index.get("page_to_blocks")
        page_one_blocks = page_one_index.get("blocks")

        assert page_one_mode == "page_local"
        assert page_one_page_to_blocks == {1: [0]}
        assert page_one_blocks is not None
        assert [block["global_block_index"] for block in page_one_blocks] == [1]

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=ocr_blocks,
                    ),
                ),
                pdf_line_index=pdf_line_index,
            )
        )
        page_one_shard = next(shard for shard in shards if shard.page_index == 1)
        [mapping] = page_one_shard.alignment_json["mappings"]

        assert page_one_shard.lines[0].text == "Target page line."
        assert md[mapping["markdown_start"] : mapping["markdown_end"]] == (
            "Target page line."
        )
        assert mapping["global_pdf_line_index"] == 1

    def test_previous_page_fallback_floor_recovers_after_cursor_drift(self) -> None:
        page_one = "Page one anchor."
        recoverable = "Recoverable page two block."
        drift = "Later page two block."
        md = f"{page_one}\n{recoverable}\n{drift}"
        pdf_bytes = _build_multi_page_pdf_bytes([[page_one], [recoverable]])
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content=page_one,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                ),
                _ocr_block(
                    index=1,
                    content=drift,
                    bbox_2d=[850, 850, 950, 900],
                ),
            ],
            [
                _ocr_block(
                    index=0,
                    content=recoverable,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 1),
                ),
            ],
        ]

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=blocks,
                    ),
                ),
                pdf_line_index=build_pdf_line_index(pdf_bytes),
            )
        )

        mapping = next(
            item
            for item in shards[1].alignment_json["mappings"]
            if item["global_pdf_line_index"] is not None
        )
        assert shards[1].lines[0].text == recoverable
        assert md[mapping["markdown_start"] : mapping["markdown_end"]] == recoverable
        assert mapping["markdown_start"] == md.index(recoverable)
        assert any(
            item["global_pdf_line_index"] is None
            and md[item["markdown_start"] : item["markdown_end"]] == drift
            for item in shards[1].alignment_json["mappings"]
        )

    def test_mapped_lines_contain_markdown_fragments_with_offsets(self) -> None:
        pdf_bytes = _build_pdf_bytes(["For every n the sequence converges."])
        md = "For every $n > 0$ the sequence converges."
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        assert payload["mappings"] == [
            {
                "markdown_start": 0,
                "markdown_end": len(md),
                "global_pdf_line_index": 0,
            }
        ]

    def test_canonical_strategy_expands_only_the_envelope(self) -> None:
        selected = "selected core"
        markdown = f"Prefix {selected} suffix."
        pdf_bytes = _build_pdf_bytes([selected])
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, markdown)

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=markdown,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        [mapping] = payload["mappings"]
        assert mapping == {
            "markdown_start": 0,
            "markdown_end": len(markdown),
            "global_pdf_line_index": 0,
        }
        assert selected in markdown[mapping["markdown_start"] : mapping["markdown_end"]]

    def test_canonical_strategy_reaches_final_multiline_split(self) -> None:
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text="Alpha $x + y$\nBeta $z$ conclusion.",
            line_texts=["Alpha x + y", "Beta z conclusion."],
        )

        assert set(payload) == {"mappings"}
        assert len(payload["mappings"]) == 2

    @pytest.mark.parametrize(
        ("match_mode", "inference_reason", "anchor_status", "expected_stage"),
        [
            ("direct", None, None, "direct_or_compact_evidence"),
            ("inferred", "fuzzy_anchor", None, "fuzzy_or_approximate_evidence"),
            ("inferred", "gapped_edge", None, "gapped_edge_recovery"),
            ("inferred", "anchor_interpolation", "anchored", "anchored_interpolation"),
            (
                "inferred",
                "anchor_interpolation",
                "unanchored",
                "unanchored_interpolation",
            ),
        ],
    )
    def test_single_line_fragment_records_evidence_provenance(
        self,
        match_mode: str,
        inference_reason: str | None,
        anchor_status: str | None,
        expected_stage: str,
    ) -> None:
        overrides: dict[str, object] = {"match_mode": match_mode}
        if inference_reason is not None:
            overrides["inference_reason"] = inference_reason
        if anchor_status is not None:
            overrides["interpolation_anchor_status"] = anchor_status

        payload = _build_page_alignment_for_fragment_lines(
            markdown_text="Alpha.",
            line_texts=["Alpha."],
            line_region_overrides=[overrides],
        )

        assert payload == {
            "mappings": [
                {
                    "markdown_start": 0,
                    "markdown_end": len("Alpha."),
                    "global_pdf_line_index": 0,
                }
            ],
        }

    def test_ocr_1000_unit_bboxes_are_scaled_to_pdf_page_space(self) -> None:
        pdf_bytes = _build_pdf_bytes(["First line.", "Second line."])
        md = "First line."
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content=md,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                ),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ]

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        [mapping] = payload["mappings"]
        assert md[mapping["markdown_start"] : mapping["markdown_end"]] == md
        assert mapping["global_pdf_line_index"] == 0

    def test_multiline_fragment_is_split_into_per_line_markdown(self) -> None:
        md = "Alpha $x + y$\nBeta $z$ conclusion."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=["Alpha x + y", "Beta z conclusion."],
        )

        first_mapping, second_mapping = payload["mappings"]
        first_text = md[first_mapping["markdown_start"] : first_mapping["markdown_end"]]
        second_text = md[
            second_mapping["markdown_start"] : second_mapping["markdown_end"]
        ]
        assert first_text == "Alpha $x + y$"
        assert second_text == "Beta $z$ conclusion."
        assert first_text not in second_text

    def test_compact_pdf_line_maps_to_spaced_markdown_span(self) -> None:
        # Project-owned synthetic prose with deliberate cross-line hyphenation.
        md = (
            "of those violet widgets display stable behavior on unseen trays. "
            "Thus, the synthetic question is understanding the nature of the selection rule"
        )
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=[
                "ofthosevioletwidgetsdisplaystablebehavioronunseentrays.Thus,thesynthe-",
                "ticquestionisunderstandingthenatureoftheselectionrule",
            ],
        )

        first_mapping = payload["mappings"][0]
        assert md[
            first_mapping["markdown_start"] : first_mapping["markdown_end"]
        ].startswith(
            "of those violet widgets display stable behavior on unseen trays. Thus,"
        )
        assert first_mapping["global_pdf_line_index"] == 0
        assert first_mapping["markdown_start"] == 0

    def test_compact_math_line_does_not_absorb_following_line(self) -> None:
        md = "$a+b+c+d$\nNext line after math."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=["a + b + c + d", "Next line after math."],
        )

        first_mapping, second_mapping = payload["mappings"]
        first_text = md[first_mapping["markdown_start"] : first_mapping["markdown_end"]]
        second_text = md[
            second_mapping["markdown_start"] : second_mapping["markdown_end"]
        ]
        assert first_text == "$a+b+c+d$"
        assert second_text == "Next line after math."
        assert "Next line" not in first_text

    def test_bounded_unmatched_middle_line_uses_markdown_between_anchors(self) -> None:
        md = "Start anchor.\n$$\na^2 + b^2 = c^2\n$$\nEnd anchor."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=[
                "Start anchor.",
                "@@@@",
                "End anchor.",
            ],
        )

        fragments = [
            md[mapping["markdown_start"] : mapping["markdown_end"]]
            for mapping in payload["mappings"]
        ]
        assert fragments == [
            "Start anchor.",
            "$$\na^2 + b^2 = c^2\n$$",
            "End anchor.",
        ]

    def test_production_interpolation_provenance_survives_public_shard(self) -> None:
        line_texts = [
            "Leading outside.",
            "Start anchor.",
            "@@@@",
            "End anchor.",
            "Trailing outside.",
        ]
        md = "Start anchor.\n$$\na^2 + b^2 = c^2\n$$\nEnd anchor."
        pdf_bytes = _build_pdf_bytes(line_texts)
        pdf_line_index = build_pdf_line_index(pdf_bytes)
        covered_lines = pdf_line_index.lines[1:4]
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content=md,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        pdf_line_index,
                        _union_bbox(*(line.bbox_2d for line in covered_lines)),
                    ),
                )
            ]
        ]
        [shard] = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(markdown=md, blocks=blocks),
                ),
                pdf_line_index=pdf_line_index,
            )
        )

        assert [line.text for line in shard.lines] == line_texts
        assert [
            mapping["global_pdf_line_index"]
            for mapping in shard.alignment_json["mappings"]
        ] == [1, 3, 2]
        assert all(
            set(mapping) == {"markdown_start", "markdown_end", "global_pdf_line_index"}
            for mapping in shard.alignment_json["mappings"]
        )

    def test_unbounded_unmatched_fragment_is_effectively_total(self) -> None:
        md = "$$\na^2 + b^2 = c^2\n$$\nEnd anchor."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=[
                "@@@@",
                "End anchor.",
            ],
        )

        assert "$$\na^2 + b^2 = c^2\n$$" in [
            md[mapping["markdown_start"] : mapping["markdown_end"]]
            for mapping in payload["mappings"]
        ]
        assert any(
            mapping["global_pdf_line_index"] is None for mapping in payload["mappings"]
        )

    def test_unmapped_pdf_lines_remain_present(self) -> None:
        pdf_bytes = _build_pdf_bytes(["A mapped OCR line.", "A raw PDF line."])
        md = "A mapped OCR line."

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=[
                [
                    _ocr_block(
                        index=0,
                        content=md,
                        bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                    )
                ]
            ],
            source_pdf=pdf_bytes,
        )

        assert [
            mapping["global_pdf_line_index"] for mapping in payload["mappings"]
        ] == [0]

    def test_page_shard_json_serializable(self) -> None:
        source_fixture = alignment_source_fixture(
            "A sentence.\n\n```python\ncode()\n```\n\nAnother sentence."
        )
        assert [block["content"] for block in source_fixture.ocr_blocks[0]] == [
            "A sentence.",
            "```python",
            "code()",
            "```",
            "Another sentence.",
        ]

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=source_fixture.markdown_text,
            ocr_blocks=source_fixture.ocr_blocks,
            source_pdf=source_fixture.source_pdf,
        )

        # Should be fully JSON-serializable.
        serialized = json.dumps(payload)
        deserialized = json.loads(serialized)
        assert set(deserialized) == {"mappings"}
        assert len(deserialized["mappings"]) == 6
        assert any(
            mapping["global_pdf_line_index"] is None
            and source_fixture.markdown_text[
                mapping["markdown_start"] : mapping["markdown_end"]
            ]
            == "```"
            for mapping in deserialized["mappings"]
        )
