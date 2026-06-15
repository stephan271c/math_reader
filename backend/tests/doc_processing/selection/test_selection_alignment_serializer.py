"""Tests for low-level selection alignment shard serialization invariants."""

from __future__ import annotations

from typing import Any

import pytest

from doc_processing.layout.layout_region_types import DocumentFragmentSpan
from doc_processing.selection.alignment import (
    SelectionAlignmentBuildInvariantError,
    _serialize_page_shard_from_alignment_parts,
)
from doc_processing.selection.source_hashes import build_alignment_source_hashes


def _line_region(global_line_index: int | bool, text: str) -> dict[str, Any]:
    return {
        "global_line_index": global_line_index,
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0, 0, 100, 20],
        "text_excerpt": text,
        "match_mode": "inferred",
    }


def _fragment_for_line(
    global_line_index: int | bool, text: str
) -> DocumentFragmentSpan:
    return DocumentFragmentSpan(
        start=0,
        end=len(text),
        block_region={"page_index": 0, "block_index": 0},
        line_regions=(_line_region(global_line_index, text),),
    )


def _pdf_line(
    global_line_index: int | bool, text: str = "Known line."
) -> dict[str, Any]:
    return {
        "global_line_index": global_line_index,
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0, 20, 100, 40],
        "text": text,
    }


def _serialize(
    *,
    markdown_text: str,
    fragment_global_line_index: int | bool,
    pdf_lines: list[dict[str, Any]] | None,
):
    return _serialize_page_shard_from_alignment_parts(
        document_id="test-doc",
        page_index=0,
        source_hashes=build_alignment_source_hashes(
            markdown_text=markdown_text,
            ocr_blocks=[],
            source_pdf=b"%PDF-1.4 fake" if pdf_lines is not None else None,
        ),
        markdown_text=markdown_text,
        pdf_line_index=None if pdf_lines is None else {"lines": pdf_lines},
        fragment_spans=[_fragment_for_line(fragment_global_line_index, markdown_text)],
    )


def test_pdf_backed_serializer_rejects_missing_pdf_line_record() -> None:
    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=r"page 0 referenced missing PDF line 99",
    ):
        _serialize(
            markdown_text="Missing line.",
            fragment_global_line_index=99,
            pdf_lines=[_pdf_line(0)],
        )


@pytest.mark.parametrize("global_line_index", [True, False])
def test_pdf_backed_serializer_ignores_boolean_fragment_line_indices(
    global_line_index: bool,
) -> None:
    shard = _serialize(
        markdown_text="Boolean line.",
        fragment_global_line_index=global_line_index,
        pdf_lines=[_pdf_line(0)],
    )

    assert shard.alignment_json["lines"][0]["markdown_fragments"] == []
    assert shard.alignment_json["lines"][0]["match_modes"] == []


@pytest.mark.parametrize("pdf_line_index", [True, False])
def test_pdf_backed_serializer_rejects_integer_fragment_for_boolean_pdf_line_index(
    pdf_line_index: bool,
) -> None:
    fragment_global_line_index = int(pdf_line_index)

    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=(f"page 0 referenced missing PDF line {fragment_global_line_index}"),
    ):
        _serialize(
            markdown_text="Boolean PDF line.",
            fragment_global_line_index=fragment_global_line_index,
            pdf_lines=[_pdf_line(pdf_line_index)],
        )


def test_ocr_only_serializer_synthesizes_missing_line_record() -> None:
    md = "Missing line."
    shard = _serialize(
        markdown_text=md,
        fragment_global_line_index=99,
        pdf_lines=None,
    )

    assert shard.alignment_json["lines"] == [
        {
            "global_line_index": 99,
            "page_index": 0,
            "block_index": 0,
            "line_index": 0,
            "bbox_2d": [0, 0, 100, 20],
            "text": md,
            "markdown_fragments": [{"markdown_offsets": {"start": 0, "end": len(md)}}],
            "match_modes": ["inferred"],
        }
    ]
