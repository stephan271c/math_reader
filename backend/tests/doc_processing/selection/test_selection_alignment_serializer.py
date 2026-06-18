"""Tests for low-level selection alignment shard serialization invariants."""

from __future__ import annotations

from typing import Any, cast

import pytest

from doc_processing.layout.layout_region_types import DocumentFragmentSpan, LineRegion
from doc_processing.selection.alignment import (
    SelectionAlignmentBuildInvariantError,
    build_selection_alignment_page_shard_from_fragments,
)
from doc_processing.selection.source_hashes import build_alignment_source_hashes

_MISSING_LINE_KEY = object()


def _line_region(global_line_index: Any, text: str) -> LineRegion:
    region = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0, 0, 100, 20],
        "text_excerpt": text,
        "match_mode": "inferred",
    }
    if global_line_index is not _MISSING_LINE_KEY:
        region["global_line_index"] = global_line_index
    return cast(LineRegion, region)


def _fragment_for_line(global_line_index: Any, text: str) -> DocumentFragmentSpan:
    return DocumentFragmentSpan(
        start=0,
        end=len(text),
        pdf_block_region=None,
        ocr_block_region=None,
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
    fragment_global_line_index: Any,
    pdf_line_index: dict[str, Any],
):
    return build_selection_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        source_hashes=build_alignment_source_hashes(
            markdown_text=markdown_text,
            ocr_blocks=[[]],
            source_pdf=b"%PDF-1.4 fake",
        ),
        markdown_text=markdown_text,
        pdf_line_index=pdf_line_index,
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
            pdf_line_index={"lines": [_pdf_line(0)]},
        )


@pytest.mark.parametrize(
    ("global_line_index", "match"),
    [
        (_MISSING_LINE_KEY, r"page 0 has malformed global_line_index <missing>"),
        (None, r"page 0 has malformed global_line_index None"),
        (True, r"page 0 has malformed global_line_index True"),
        (False, r"page 0 has malformed global_line_index False"),
        ("0", r"page 0 has malformed global_line_index '0'"),
    ],
)
def test_pdf_backed_serializer_rejects_malformed_fragment_line_indices(
    global_line_index: Any,
    match: str,
) -> None:
    with pytest.raises(SelectionAlignmentBuildInvariantError, match=match):
        _serialize(
            markdown_text="Malformed line.",
            fragment_global_line_index=global_line_index,
            pdf_line_index={"lines": [_pdf_line(0)]},
        )


def test_pdf_backed_serializer_treats_empty_pdf_line_index_as_pdf_backed() -> None:
    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=r"page 0 referenced missing PDF line 0",
    ):
        _serialize(
            markdown_text="Falsy PDF line index.",
            fragment_global_line_index=0,
            pdf_line_index={},
        )


def test_pdf_backed_serializer_rejects_malformed_line_key_before_multiline_split() -> (
    None
):
    md = "Malformed line.\nKnown line."
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(
            _line_region(None, "Malformed line."),
            _line_region(0, "Known line."),
        ),
    )

    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=r"page 0 has malformed global_line_index None",
    ):
        build_selection_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=build_alignment_source_hashes(
                markdown_text=md,
                ocr_blocks=[[]],
                source_pdf=b"%PDF-1.4 fake",
            ),
            markdown_text=md,
            pdf_line_index={"lines": [_pdf_line(0, "Known line.")]},
            fragment_spans=[fragment],
        )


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
            pdf_line_index={"lines": [_pdf_line(pdf_line_index)]},
        )
