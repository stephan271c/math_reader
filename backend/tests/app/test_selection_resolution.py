from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.selection.schemas import Rect, SelectionPageRequest
from app.selection.resolution import SelectionResolutionService
from doc_processing.selection.resolution import resolve_from_alignment_index
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
    _build_source_hashes,
)


def test_resolve_from_alignment_index_returns_fully_mapped_line_fragments():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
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
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
            )
        ],
        raw_text="For every n the sequence converges.",
    )

    assert result is not None
    assert result["text"] == "For every $n > 0$ the sequence converges."
    assert result["sentence_indices"] == [0]
    assert result["source_offsets"] == {"start": 10, "end": 53}
    assert result["matched_page_indices"] == [0]
    assert result["matched_blocks_by_page"] == [{"page_index": 0, "block_indices": [7]}]
    assert result["resolution_method"] == "selection_alignment"


def test_resolve_from_alignment_index_stitches_mapped_and_unmapped_lines():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Unmapped Line 0",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 1,
                "line_index": 0,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Mapped Line 1",
                "markdown_fragments": [
                    {
                        "text": "This is the clean mapped line.",
                        "markdown_offsets": {"start": 10, "end": 40},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 2,
                "line_index": 0,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Unmapped Line 2",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="Unmapped Line 0 Mapped Line 1 Unmapped Line 2",
    )

    assert result is not None
    assert (
        result["text"]
        == "Unmapped Line 0 This is the clean mapped line. Unmapped Line 2"
    )
    assert result["sentence_indices"] == [0]
    assert result["matched_page_indices"] == [0]
    assert result["source_offsets"] == {"start": 10, "end": 40}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_returns_raw_lines_when_no_lines_are_mapped():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw Line 0",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 1,
                "line_index": 0,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Raw Line 1",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="Raw Line 0 Raw Line 1",
    )

    assert result is not None
    assert result["text"] == "Raw Line 0 Raw Line 1"
    assert result["sentence_indices"] == []
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["resolution_method"] == "raw_pdf_text"


def test_resolve_from_alignment_index_repeated_sentence_uses_line_fragments_once():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "First half",
                "markdown_fragments": [
                    {
                        "text": "First markdown half",
                        "markdown_offsets": {"start": 0, "end": 19},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Second half",
                "markdown_fragments": [
                    {
                        "text": "second markdown half.",
                        "markdown_offsets": {"start": 20, "end": 41},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="First half Second half",
    )

    assert result is not None
    assert result["text"] == "First markdown half second markdown half."
    assert result["sentence_indices"] == [0]


def test_resolve_from_alignment_index_returns_only_selected_line_fragment():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Alpha x plus y",
                "markdown_fragments": [
                    {
                        "text": "Alpha $x + y$",
                        "markdown_offsets": {"start": 0, "end": 13},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Beta z conclusion.",
                "markdown_fragments": [
                    {
                        "text": "Beta $z$ conclusion.",
                        "markdown_offsets": {"start": 14, "end": 35},
                        "sentence_indices": [1],
                    }
                ],
            },
        ],
    }

    second_line = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=20, x1=100, y1=40)],
            )
        ],
        raw_text="Beta z conclusion.",
    )
    both_lines = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="Alpha x plus y Beta z conclusion.",
    )

    assert second_line is not None
    assert second_line["text"] == "Beta $z$ conclusion."
    assert second_line["source_offsets"] == {"start": 14, "end": 35}
    assert both_lines is not None
    assert both_lines["text"] == "Alpha $x + y$ Beta $z$ conclusion."
    assert both_lines["source_offsets"] == {"start": 0, "end": 35}


def test_resolve_from_alignment_index_preserves_raw_prefix_when_alignment_starts_late():
    markdown = (
        "Some but not all of those violet widgets display stable behavior on unseen trays. "
        "Thus, the synthetic question is understanding the nature of the selection rule - "
        "the properties that make some widgets preferable."
    )
    thus_start = markdown.index("Thus,")
    question_start = markdown.index("question")
    properties_start = markdown.index("the properties")
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "ofthosevioletwidgetsdisplaystablebehavioronunseentrays.Thus,thesynthe-",
                "markdown_fragments": [
                    {
                        "text": "Thus,",
                        "markdown_offsets": {
                            "start": thus_start,
                            "end": thus_start + len("Thus,"),
                        },
                        "sentence_indices": [1],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "ticquestionisunderstandingthenatureoftheselectionrule-theproperties",
                "markdown_fragments": [
                    {
                        "text": "question is understanding the nature of the selection rule -",
                        "markdown_offsets": {
                            "start": question_start,
                            "end": properties_start - 1,
                        },
                        "sentence_indices": [1],
                    }
                ],
            },
        ],
    }
    raw_text = (
        "display stable behavior on unseen trays. Thus, the synthetic question "
        "is understanding the nature of the selection rule -"
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text=raw_text,
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"].startswith(
        "display stable behavior on unseen trays. Thus,"
    )
    assert (
        "question is understanding the nature of the selection rule" in result["text"]
    )
    assert result["source_offsets"] == {
        "start": thus_start,
        "end": properties_start - 1,
    }
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_preserves_raw_edges_around_mapped_middle():
    markdown = "Mapped middle."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Mapped middle.",
                "markdown_fragments": [
                    {
                        "text": markdown,
                        "markdown_offsets": {"start": 0, "end": len(markdown)},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
            )
        ],
        raw_text="Raw prefix. Mapped middle. Raw suffix.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"] == "Raw prefix. Mapped middle. Raw suffix."
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_falls_back_when_resolved_text_is_unrelated():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 27,
                "page_index": 2,
                "block_index": 0,
                "line_index": 3,
                "bbox_2d": [40.0, 120.0, 360.0, 136.0],
                "text": '. . .everyvioletglimshouldmakesureitreachesthezeroshimmererror".Whilemore',
                "markdown_fragments": [
                    {
                        "text": 'shimmer error". While',
                        "markdown_offsets": {"start": 59, "end": 80},
                        "sentence_indices": [10],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=2,
                rects=[Rect(x0=90, y0=120, x1=160, y1=136)],
            )
        ],
        raw_text="let glim sho",
        markdown_text='... every violet glim should make sure it reaches the zero shimmer error". While more',
    )

    assert result is not None
    assert result["text"] == "let glim sho"
    assert result["raw_pdf_text"] == "let glim sho"
    assert result["sentence_indices"] == []
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["matched_page_indices"] == []
    assert result["line_regions"] == []
    assert result["matched_blocks_by_page"] == []
    assert result["text_match_score"] == 0.0
    assert result["resolution_method"] == "raw_pdf_text"


def test_resolve_from_alignment_index_keeps_related_superset_result():
    markdown = "every violet glim should make sure it reaches the zero shimmer error"
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "every violet glim should make sure it reaches the zero shimmer error",
                "markdown_fragments": [
                    {
                        "text": markdown,
                        "markdown_offsets": {"start": 0, "end": len(markdown)},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
            )
        ],
        raw_text="every violet glim",
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"] == markdown
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["sentence_indices"] == [0]
    assert result["resolution_method"] == "selection_alignment"


def test_resolve_from_alignment_index_uses_contiguous_markdown_span_for_line_group():
    markdown = "First sentence. Second sentence."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "First sentence.",
                "markdown_fragments": [
                    {
                        "text": "First sentence.",
                        "markdown_offsets": {"start": 0, "end": 15},
                        "sentence_indices": [0],
                    },
                    {
                        "text": "Second",
                        "markdown_offsets": {"start": 16, "end": 22},
                        "sentence_indices": [1],
                    },
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Second sentence.",
                "markdown_fragments": [
                    {
                        "text": "First",
                        "markdown_offsets": {"start": 0, "end": 5},
                        "sentence_indices": [0],
                    },
                    {
                        "text": "Second sentence.",
                        "markdown_offsets": {"start": 16, "end": 32},
                        "sentence_indices": [1],
                    },
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="First sentence. Second sentence.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"] == markdown
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}


def test_resolve_from_alignment_index_fills_bounded_middle_gap_from_markdown_span():
    markdown = "Match 0.\nMiddle clean markdown.\nMatch 2."
    last_start = markdown.index("Match 2.")
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Match 0.",
                "markdown_fragments": [
                    {
                        "text": "Match 0.",
                        "markdown_offsets": {"start": 0, "end": len("Match 0.")},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Raw OCR middle line",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Match 2.",
                "markdown_fragments": [
                    {
                        "text": "Match 2.",
                        "markdown_offsets": {"start": last_start, "end": len(markdown)},
                        "sentence_indices": [2],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="Match 0. Raw OCR middle line Match 2.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"] == markdown
    assert "Raw OCR middle line" not in result["text"]
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["sentence_indices"] == [0, 2]
    assert result["resolution_method"] == "selection_alignment"


def test_resolve_from_alignment_index_preserves_raw_outside_bounded_span():
    markdown = "Mapped A.\nInferred markdown middle.\nMapped B."
    second_start = markdown.index("Mapped B.")
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw prefix 0",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Raw prefix 1",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Mapped A.",
                "markdown_fragments": [
                    {
                        "text": "Mapped A.",
                        "markdown_offsets": {"start": 0, "end": len("Mapped A.")},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 3,
                "page_index": 0,
                "block_index": 0,
                "line_index": 3,
                "bbox_2d": [0, 60, 100, 80],
                "text": "Raw middle",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 4,
                "page_index": 0,
                "block_index": 0,
                "line_index": 4,
                "bbox_2d": [0, 80, 100, 100],
                "text": "Mapped B.",
                "markdown_fragments": [
                    {
                        "text": "Mapped B.",
                        "markdown_offsets": {
                            "start": second_start,
                            "end": len(markdown),
                        },
                        "sentence_indices": [2],
                    }
                ],
            },
            {
                "global_line_index": 5,
                "page_index": 0,
                "block_index": 0,
                "line_index": 5,
                "bbox_2d": [0, 100, 100, 120],
                "text": "Raw suffix",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=120)],
            )
        ],
        raw_text="Raw prefix 0 Raw prefix 1 Mapped A. Raw middle Mapped B. Raw suffix",
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"] == f"Raw prefix 0 Raw prefix 1 {markdown} Raw suffix"
    assert "Raw middle" not in result["text"]
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_keeps_single_mapped_line_mixed_fallback():
    markdown = "Only mapped line."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw before",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Only mapped line.",
                "markdown_fragments": [
                    {
                        "text": markdown,
                        "markdown_offsets": {"start": 0, "end": len(markdown)},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Raw after",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="Raw before Only mapped line. Raw after",
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"] == "Raw before Only mapped line. Raw after"
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_rejects_implausibly_large_bounded_span():
    markdown = "A" + ("x" * 1998) + "B"
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "A",
                "markdown_fragments": [
                    {
                        "text": "A",
                        "markdown_offsets": {"start": 0, "end": 1},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "short raw middle",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "B",
                "markdown_fragments": [
                    {
                        "text": "B",
                        "markdown_offsets": {"start": 1999, "end": 2000},
                        "sentence_indices": [1],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="A short raw middle B",
        markdown_text=markdown,
    )

    assert result is not None
    assert result["text"] == "A short raw middle B"
    assert result["source_offsets"] == {"start": 0, "end": 2000}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_returns_none_when_no_line_matches():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Unmapped Line 0",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=200, y0=200, x1=300, y1=300)],
            )
        ],
        raw_text="Some noisy text",
    )

    assert result is None


@pytest.mark.asyncio
async def test_resolve_with_alignment_returns_raw_text_when_no_line_geometry_matches():
    markdown = "Markdown."
    blocks: dict = {"pages": []}
    document_id = uuid4()
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "source_hashes": _build_source_hashes(markdown, blocks, None),
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw physical line",
                "markdown_fragments": [],
            },
        ],
    }
    document = SimpleNamespace(
        id=document_id,
        artifact=SimpleNamespace(
            ocr_markdown=markdown,
            ocr_blocks_json=blocks,
            source_pdf=None,
            selection_alignment_json=alignment,
        ),
    )

    result = await SelectionResolutionService().resolve_with_alignment(
        document=document,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=200, y0=200, x1=300, y1=300)],
            )
        ],
        raw_text="Raw EmbedPDF text",
        session=None,
    )

    assert result["text"] == "Raw EmbedPDF text"
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["resolution_method"] == "raw_pdf_text"
