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
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    AlignmentPageSummary,
    AlignmentShardInvariantError,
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
    )


def _fragment_read_model(**overrides: Any) -> AlignmentFragmentReadModel:
    fields: dict[str, Any] = {
        "text": "Known line.",
        "markdown_start": 0,
        "markdown_end": 11,
        "sentence_indices": (0,),
    }
    fields.update(overrides)
    return AlignmentFragmentReadModel(**fields)


def _line_read_model(**overrides: Any) -> AlignmentLineReadModel:
    fields: dict[str, Any] = {
        "global_line_index": 0,
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": (0.0, 20.0, 100.0, 40.0),
        "text": "Known line.",
        "text_excerpt": "Known line.",
        "markdown_fragments": (_fragment_read_model(),),
        "match_modes": ("direct",),
    }
    fields.update(overrides)
    return AlignmentLineReadModel(**fields)


def _page_summary(**overrides: Any) -> AlignmentPageSummary:
    fields: dict[str, Any] = {
        "page_index": 0,
        "mapped_line_count": 1,
        "markdown_start_offset": 0,
        "markdown_end_offset": 11,
        "markdown_start_line": 0,
        "markdown_end_line": 0,
        "confidence": "high",
    }
    fields.update(overrides)
    return AlignmentPageSummary(**fields)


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


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"text": 1}, r"text"),
        ({"markdown_start": 0, "markdown_end": None}, r"both be set"),
        ({"markdown_start": None, "markdown_end": 1}, r"both be set"),
        ({"markdown_start": True, "markdown_end": 2}, r"offsets"),
        ({"markdown_start": 2, "markdown_end": 2}, r"markdown_start < markdown_end"),
        ({"markdown_start": 3, "markdown_end": 2}, r"markdown_start < markdown_end"),
        ({"sentence_indices": [0]}, r"sentence_indices"),
        ({"sentence_indices": (True,)}, r"sentence_indices"),
        ({"sentence_indices": ("0",)}, r"sentence_indices"),
    ],
)
def test_alignment_fragment_read_model_owns_invariants(
    overrides: dict[str, Any],
    match: str,
) -> None:
    with pytest.raises(AlignmentShardInvariantError, match=match):
        _fragment_read_model(**overrides)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"global_line_index": True}, r"global_line_index"),
        ({"page_index": "0"}, r"page_index"),
        ({"block_index": False}, r"block_index"),
        ({"line_index": None}, r"line_index"),
        ({"bbox_2d": [0.0, 20.0, 100.0, 40.0]}, r"bbox_2d"),
        ({"bbox_2d": (0.0, 20.0, 100.0)}, r"bbox_2d"),
        ({"bbox_2d": (0.0, 20.0, float("inf"), 40.0)}, r"bbox_2d"),
        ({"bbox_2d": (0.0, 20.0, True, 40.0)}, r"bbox_2d"),
        ({"text": 1}, r"text"),
        ({"text_excerpt": None}, r"text_excerpt"),
        ({"markdown_fragments": [_fragment_read_model()]}, r"markdown_fragments"),
        ({"markdown_fragments": ("bad",)}, r"markdown_fragments"),
        ({"match_modes": ["direct"]}, r"match_modes"),
        ({"match_modes": (1,)}, r"match_modes"),
    ],
)
def test_alignment_line_read_model_owns_invariants(
    overrides: dict[str, Any],
    match: str,
) -> None:
    with pytest.raises(AlignmentShardInvariantError, match=match):
        _line_read_model(**overrides)


def test_alignment_page_summary_accepts_mapped_and_unmapped_states() -> None:
    mapped = _page_summary()
    unmapped = _page_summary(
        mapped_line_count=0,
        markdown_start_offset=None,
        markdown_end_offset=None,
        markdown_start_line=None,
        markdown_end_line=None,
        confidence=None,
    )

    assert mapped.is_mapped is True
    assert mapped.as_read_model() == {
        "page_index": 0,
        "markdown_start_offset": 0,
        "markdown_end_offset": 11,
        "markdown_start_line": 0,
        "markdown_end_line": 0,
        "confidence": "high",
    }
    assert unmapped.is_mapped is False


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"markdown_end_offset": None}, r"complete markdown offsets"),
        ({"markdown_start_line": None}, r"complete markdown offsets"),
        ({"markdown_start_offset": True}, r"markdown_start_offset must be an int"),
        ({"markdown_end_line": "0"}, r"markdown_end_line must be an int"),
        (
            {"markdown_start_offset": 11, "markdown_end_offset": 11},
            r"markdown_start_offset < markdown_end_offset",
        ),
        (
            {"markdown_start_offset": 12, "markdown_end_offset": 11},
            r"markdown_start_offset < markdown_end_offset",
        ),
        (
            {"markdown_start_line": 2, "markdown_end_line": 1},
            r"markdown_start_line <= markdown_end_line",
        ),
        ({"confidence": "low"}, r"confidence must be high or medium"),
        (
            {
                "mapped_line_count": 0,
                "markdown_start_offset": 0,
                "markdown_end_offset": None,
                "markdown_start_line": None,
                "markdown_end_line": None,
                "confidence": None,
            },
            r"empty markdown bounds and confidence",
        ),
        (
            {
                "mapped_line_count": 0,
                "markdown_start_offset": None,
                "markdown_end_offset": None,
                "markdown_start_line": None,
                "markdown_end_line": None,
                "confidence": "medium",
            },
            r"empty markdown bounds and confidence",
        ),
        (
            {
                "mapped_line_count": 0,
                "markdown_start_offset": 0,
                "markdown_end_offset": 11,
                "markdown_start_line": 0,
                "markdown_end_line": 0,
                "confidence": "high",
            },
            r"empty markdown bounds and confidence",
        ),
    ],
)
def test_alignment_page_summary_owns_invariants(
    overrides: dict[str, Any],
    match: str,
) -> None:
    with pytest.raises(AlignmentShardInvariantError, match=match):
        _page_summary(**overrides)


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
