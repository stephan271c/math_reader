from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.schemas.common import Rect
from app.schemas.selection import SelectionPageRequest
from app.services.selection_resolution import (
    SelectionResolutionService,
    _resolve_from_alignment_index,
)
from doc_processing.document_pipeline.selection_alignment import _build_source_hashes


def test_resolve_from_alignment_index_returns_fully_mapped_line_fragments():
    alignment = {
        "version": 3,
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

    result = _resolve_from_alignment_index(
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
        "version": 3,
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

    result = _resolve_from_alignment_index(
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
    assert result["text"] == "Unmapped Line 0 This is the clean mapped line. Unmapped Line 2"
    assert result["sentence_indices"] == [0]
    assert result["matched_page_indices"] == [0]
    assert result["source_offsets"] == {"start": 10, "end": 40}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_returns_raw_lines_when_no_lines_are_mapped():
    alignment = {
        "version": 3,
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

    result = _resolve_from_alignment_index(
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
        "version": 3,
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

    result = _resolve_from_alignment_index(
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


def test_resolve_from_alignment_index_returns_none_when_no_line_matches():
    alignment = {
        "version": 3,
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

    result = _resolve_from_alignment_index(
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
        "version": 3,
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
