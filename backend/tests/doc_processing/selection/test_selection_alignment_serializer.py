"""Tests for low-level alignment shard serialization invariants."""

from __future__ import annotations

from typing import Any, cast

import pytest

from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import DocumentFragmentSpan, LineRegion
from doc_processing.layout.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    normalize_geometry_match_text,
)
from doc_processing.selection.alignment import (
    AlignmentBuildInvariantError,
    build_alignment_page_shard_from_fragments,
)
from doc_processing.selection.source_hashes import AlignmentSourceHashes

_MISSING_LINE_KEY = object()
_SYNTHETIC_SOURCE_HASHES = AlignmentSourceHashes(
    ocr_markdown_sha256="a" * 64,
    ocr_blocks_sha256="b" * 64,
    source_pdf_sha256="c" * 64,
)


def _line_region(global_line_index: Any, text: str) -> LineRegion:
    region = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0, 20, 100, 40],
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


def _pdf_line(global_line_index: Any, text: str = "Known line.") -> PdfLine:
    return PdfLine(
        global_line_index=global_line_index,
        page_index=0,
        block_index=0,
        line_index=0,
        bbox_2d=PdfRect.from_bbox([0, 20, 100, 40]),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def _pdf_line_index(*lines: PdfLine) -> PdfLineIndex:
    return PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=100.0, height=100.0)],
        lines=list(lines),
        page_to_lines={0: list(range(len(lines)))},
    )


def _serialize(
    *,
    markdown_text: str,
    fragment_global_line_index: Any,
    pdf_line_index: PdfLineIndex,
):
    return build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        source_hashes=_SYNTHETIC_SOURCE_HASHES,
        markdown_text=markdown_text,
        pdf_line_index=pdf_line_index,
        fragment_spans=[_fragment_for_line(fragment_global_line_index, markdown_text)],
    )


def test_pdf_backed_serializer_rejects_missing_pdf_line_record() -> None:
    with pytest.raises(
        AlignmentBuildInvariantError,
        match=r"page 0 referenced missing PDF line 99",
    ):
        _serialize(
            markdown_text="Missing line.",
            fragment_global_line_index=99,
            pdf_line_index=_pdf_line_index(_pdf_line(0)),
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
    with pytest.raises(AlignmentBuildInvariantError, match=match):
        _serialize(
            markdown_text="Malformed line.",
            fragment_global_line_index=global_line_index,
            pdf_line_index=_pdf_line_index(_pdf_line(0)),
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
        AlignmentBuildInvariantError,
        match=r"page 0 has malformed global_line_index None",
    ):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=_pdf_line_index(_pdf_line(0, "Known line.")),
            fragment_spans=[fragment],
        )


def test_pdf_backed_serializer_rejects_non_mapping_line_region() -> None:
    fragment = DocumentFragmentSpan(
        start=0,
        end=len("Malformed region."),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(cast(LineRegion, "bad"),),
    )

    with pytest.raises(
        AlignmentBuildInvariantError,
        match=r"fragment 0:17 line region 0 must be a mapping, got str",
    ):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text="Malformed region.",
            pdf_line_index=_pdf_line_index(_pdf_line(0, "Known line.")),
            fragment_spans=[fragment],
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("page_index", 1, r"has page_index 1, expected 0"),
        ("block_index", 1, r"has block_index 1, expected 0"),
        ("line_index", 1, r"has line_index 1, expected 0"),
        ("page_index", "0", r"has malformed page_index '0'"),
        ("block_index", True, r"has malformed block_index True"),
        ("line_index", "0", r"has malformed line_index '0'"),
    ],
)
def test_pdf_backed_serializer_rejects_inconsistent_line_region_identity(
    field: str,
    value: object,
    match: str,
) -> None:
    region = _line_region(0, "Known line.")
    region[field] = value  # type: ignore[literal-required]
    fragment = DocumentFragmentSpan(
        start=0,
        end=len("Known line."),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(region,),
    )

    with pytest.raises(AlignmentBuildInvariantError, match=match):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text="Known line.",
            pdf_line_index=_pdf_line_index(_pdf_line(0, "Known line.")),
            fragment_spans=[fragment],
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("match_mode", "unexpected", r"invalid match_mode 'unexpected'"),
        (
            "geometry_relation",
            "unexpected",
            r"invalid geometry_relation 'unexpected'",
        ),
    ],
)
def test_pdf_backed_serializer_rejects_invalid_region_classifiers(
    field: str,
    value: object,
    match: str,
) -> None:
    region = _line_region(0, "Known line.")
    region[field] = value  # type: ignore[literal-required]
    fragment = DocumentFragmentSpan(
        start=0,
        end=len("Known line."),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(region,),
    )

    with pytest.raises(AlignmentBuildInvariantError, match=match):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text="Known line.",
            pdf_line_index=_pdf_line_index(_pdf_line(0, "Known line.")),
            fragment_spans=[fragment],
        )


def test_pdf_backed_serializer_orders_regions_by_resolved_pdf_line_identity() -> None:
    md = "First line.\nSecond line."
    first_region = _line_region(0, "First line.")
    second_region = _line_region(1, "Second line.")
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(first_region, second_region),
    )

    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        source_hashes=_SYNTHETIC_SOURCE_HASHES,
        markdown_text=md,
        pdf_line_index=_pdf_line_index(
            _pdf_line(0, "First line."),
            _pdf_line(1, "Second line."),
        ),
        fragment_spans=[fragment],
    )

    first_offsets = shard.alignment_json["lines"][0]["markdown_fragments"][0][
        "markdown_offsets"
    ]
    second_offsets = shard.alignment_json["lines"][1]["markdown_fragments"][0][
        "markdown_offsets"
    ]
    assert md[first_offsets["start"] : first_offsets["end"]] == "First line."
    assert md[second_offsets["start"] : second_offsets["end"]] == "Second line."
