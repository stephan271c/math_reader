"""Tests for low-level alignment shard serialization invariants."""

from __future__ import annotations

from typing import Any, cast

import pytest

import doc_processing.selection.alignment as alignment_module
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import (
    DocumentFragmentSpan,
    LineAssignmentEvidence,
    LineRegion,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    normalize_geometry_match_text,
)
from doc_processing.selection.alignment import (
    AlignmentBuildInvariantError,
    _MarkdownLineNumberIndex,
    _markdown_line_number_for_char_offset,
    build_alignment_page_shard_from_fragments,
)
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    AlignmentPageSummary,
    AlignmentShardInvariantError,
    SelectionAlignmentIndex,
)
from doc_processing.selection.source_hashes import AlignmentSourceHashes

_SYNTHETIC_SOURCE_HASHES = AlignmentSourceHashes(
    ocr_markdown_sha256="a" * 64,
    ocr_blocks_sha256="b" * 64,
    source_pdf_sha256="c" * 64,
)


def _reference_markdown_line_number(
    markdown_text: str,
    offset: int,
    *,
    is_end_offset: bool,
) -> int:
    if not markdown_text:
        return 1
    clamped = max(0, min(offset, len(markdown_text)))
    if is_end_offset and clamped > 0:
        clamped -= 1
        while clamped > 0 and markdown_text[clamped] == "\n":
            clamped -= 1
    return markdown_text.count("\n", 0, clamped) + 1


@pytest.mark.parametrize(
    "markdown_text",
    [
        "",
        "a",
        "a\nb",
        "\nfirst\nsecond\n",
        "first\nsecond\n\n\n",
        "".join(f"page {page}\n\n" for page in range(200)),
    ],
)
def test_markdown_line_number_index_matches_prefix_scan_semantics(
    markdown_text: str,
) -> None:
    index = _MarkdownLineNumberIndex.build(markdown_text)

    for offset in range(-1, len(markdown_text) + 2):
        for is_end_offset in (False, True):
            assert _markdown_line_number_for_char_offset(
                index,
                offset,
                is_end_offset=is_end_offset,
            ) == _reference_markdown_line_number(
                markdown_text,
                offset,
                is_end_offset=is_end_offset,
            )


def _line_region(
    global_line_index: Any,
    text: str,
    *,
    page_index: int = 0,
) -> LineRegion:
    region = {
        "page_index": page_index,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0, 20, 100, 40],
        "text_excerpt": text,
        "match_mode": "inferred",
    }
    region["global_line_index"] = global_line_index
    return cast(LineRegion, region)


def _fragment_for_line(global_line_index: Any, text: str) -> DocumentFragmentSpan:
    return DocumentFragmentSpan(
        start=0,
        end=len(text),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(global_line_index, text),),
        evidence_kind="coarse",
    )


def _pdf_line(
    global_line_index: Any,
    text: str = "Known line.",
    *,
    page_index: int = 0,
) -> PdfLine:
    return PdfLine(
        global_line_index=global_line_index,
        page_index=page_index,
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
        "markdown_start_line": 1,
        "markdown_end_line": 1,
        "confidence": "high",
    }
    fields.update(overrides)
    return AlignmentPageSummary(**fields)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"text": 1}, r"text"),
        ({"markdown_start": 0, "markdown_end": None}, r"both be set"),
        ({"markdown_start": 2, "markdown_end": 2}, r"markdown_start < markdown_end"),
        ({"sentence_indices": [0]}, r"sentence_indices"),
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
        ({"bbox_2d": (0.0, 20.0, 100.0)}, r"bbox_2d"),
        ({"bbox_2d": (0.0, 20.0, float("inf"), 40.0)}, r"bbox_2d"),
        ({"text": 1}, r"text"),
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


def test_selection_alignment_index_matches_reference_span_scan_and_geometry() -> None:
    lines = (
        _line_read_model(
            global_line_index=20,
            page_index=1,
            line_index=2,
            bbox_2d=(1.0, 2.0, 30.0, 12.0),
            text="Cross-page line.",
            text_excerpt="Cross-page line.",
            markdown_fragments=(
                _fragment_read_model(markdown_start=8, markdown_end=18),
            ),
            match_modes=("inferred",),
        ),
        _line_read_model(
            global_line_index=4,
            page_index=0,
            line_index=1,
            bbox_2d=(2.0, 3.0, 32.0, 13.0),
            markdown_fragments=(
                _fragment_read_model(markdown_start=2, markdown_end=12),
                _fragment_read_model(markdown_start=5, markdown_end=7),
            ),
        ),
        _line_read_model(
            global_line_index=3,
            page_index=0,
            line_index=0,
            markdown_fragments=(
                _fragment_read_model(markdown_start=2, markdown_end=12),
            ),
        ),
        _line_read_model(
            global_line_index=30,
            page_index=2,
            markdown_fragments=(),
        ),
    )
    index = SelectionAlignmentIndex(lines=lines)

    for start, end in ((0, 2), (2, 5), (7, 8), (8, 12), (12, 18), (18, 20)):
        expected = tuple(
            sorted(
                (
                    line
                    for line in lines
                    if any(
                        fragment.markdown_start is not None
                        and fragment.markdown_end is not None
                        and fragment.markdown_start < end
                        and fragment.markdown_end > start
                        for fragment in line.markdown_fragments
                    )
                ),
                key=lambda line: (line.page_index, line.global_line_index),
            )
        )
        assert index.lines_for_markdown_span(start, end) == expected

    pdf_regions, line_regions = index.regions_for_markdown_span(8, 12)

    assert [region["page_index"] for region in pdf_regions] == [0, 0, 1]
    assert [region["global_line_index"] for region in line_regions] == [3, 4, 20]
    assert line_regions[-1]["match_mode"] == "inferred"
    assert line_regions[-1]["geometry_relation"] == "line_region"
    assert pdf_regions[-1] == {
        "page_index": 1,
        "bbox_2d": [1.0, 2.0, 30.0, 12.0],
        "coordinate_space": "pdf_page",
    }


@pytest.mark.parametrize(("start", "end"), [(-1, 2), (2, 2), (3, 2), (True, 2)])
def test_selection_alignment_index_rejects_invalid_span_queries(
    start: object,
    end: object,
) -> None:
    index = SelectionAlignmentIndex(lines=(_line_read_model(),))

    assert index.lines_for_markdown_span(start, end) == ()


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
    assert mapped.page_index == 0
    assert mapped.mapped_line_count == 1
    assert mapped.markdown_start_offset == 0
    assert mapped.markdown_end_offset == 11
    assert mapped.markdown_start_line == 1
    assert mapped.markdown_end_line == 1
    assert mapped.confidence == "high"
    assert unmapped.is_mapped is False


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"markdown_end_offset": None}, r"complete markdown offsets"),
        ({"markdown_start_offset": True}, r"markdown_start_offset must be an int"),
        (
            {"markdown_start_offset": 11, "markdown_end_offset": 11},
            r"markdown_start_offset < markdown_end_offset",
        ),
        (
            {"markdown_start_line": 2, "markdown_end_line": 1},
            r"markdown_start_line <= markdown_end_line",
        ),
        (
            {"markdown_start_line": 0, "markdown_end_line": 1},
            r"positive markdown line bounds",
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


def test_pdf_backed_serializer_rejects_non_mapping_line_region() -> None:
    fragment = DocumentFragmentSpan(
        start=0,
        end=len("Malformed region."),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(cast(LineRegion, "bad"),),
        evidence_kind="coarse",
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


def test_authoritative_line_slice_serializes_without_final_candidate_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    md = "Known line."
    region = _line_region(0, md)
    region["inference_reason"] = "anchor_interpolation"
    region["interpolation_anchor_status"] = "anchored"
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(region,),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=0,
                start=0,
                end=len(md),
                core_start=0,
                core_end=len(md),
            ),
        ),
    )
    monkeypatch.setattr(
        alignment_module,
        "line_span_candidates_for_lines",
        lambda *_args, **_kwargs: pytest.fail("authoritative slice was rematched"),
    )

    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        source_hashes=_SYNTHETIC_SOURCE_HASHES,
        markdown_text=md,
        pdf_line_index=_pdf_line_index(_pdf_line(0, md)),
        fragment_spans=[fragment],
    )

    [serialized] = shard.alignment_json["lines"][0]["markdown_fragments"]
    assert serialized == {
        "markdown_offsets": {"start": 0, "end": len(md)},
        "provenance": {
            "stages": ["anchored_interpolation"],
            "unanchored_interpolation": False,
        },
        "context": {
            "core_markdown_offsets": {"start": 0, "end": len(md)},
            "envelope_kind": "core",
        },
    }


def test_authoritative_line_slice_rejects_out_of_range_markdown_span() -> None:
    md = "Known line."
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md) + 1,
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(0, md),),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=0,
                start=0,
                end=len(md) + 1,
                core_start=0,
                core_end=len(md),
            ),
        ),
    )

    with pytest.raises(AlignmentBuildInvariantError, match="out of range"):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=_pdf_line_index(_pdf_line(0, md)),
            fragment_spans=[fragment],
        )


def test_authoritative_line_slices_reject_missing_assignment() -> None:
    md = "First.\nSecond."
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(0, "First."), _line_region(1, "Second.")),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=0,
                start=0,
                end=6,
                core_start=0,
                core_end=6,
            ),
        ),
    )

    with pytest.raises(
        AlignmentBuildInvariantError, match=r"missing assignments=\[1\]"
    ):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=_pdf_line_index(
                _pdf_line(0, "First."),
                _pdf_line(1, "Second."),
            ),
            fragment_spans=[fragment],
        )


def test_authoritative_line_slices_reject_duplicate_assignments() -> None:
    md = "Known line."
    assignment = LineAssignmentEvidence(
        global_line_index=0,
        start=0,
        end=len(md),
        core_start=0,
        core_end=len(md),
    )
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(0, md),),
        evidence_kind="authoritative_line_slices",
        line_assignments=(assignment, assignment),
    )

    with pytest.raises(AlignmentBuildInvariantError, match="duplicate line identities"):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=_pdf_line_index(_pdf_line(0, md)),
            fragment_spans=[fragment],
        )


def test_authoritative_line_slices_reject_duplicate_resolved_regions() -> None:
    md = "Known line."
    region = _line_region(0, md)
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(region, region),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=0,
                start=0,
                end=len(md),
                core_start=0,
                core_end=len(md),
            ),
        ),
    )

    with pytest.raises(AlignmentBuildInvariantError, match="duplicate line identities"):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=_pdf_line_index(_pdf_line(0, md)),
            fragment_spans=[fragment],
        )


def test_authoritative_line_slices_reject_unknown_assignment_identity() -> None:
    md = "Known line."
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(0, md),),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=7,
                start=0,
                end=len(md),
                core_start=0,
                core_end=len(md),
            ),
        ),
    )

    with pytest.raises(
        AlignmentBuildInvariantError, match=r"unknown assignments=\[7\]"
    ):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=_pdf_line_index(_pdf_line(0, md)),
            fragment_spans=[fragment],
        )


def test_authoritative_line_slices_reject_cross_page_line() -> None:
    md = "Known line."
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(0, md, page_index=1),),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=0,
                start=0,
                end=len(md),
                core_start=0,
                core_end=len(md),
            ),
        ),
    )

    with pytest.raises(AlignmentBuildInvariantError, match="line from another page"):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=PdfLineIndex(
                pages=[
                    PdfPageMeta(page_index=0, width=100.0, height=100.0),
                    PdfPageMeta(page_index=1, width=100.0, height=100.0),
                ],
                lines=[_pdf_line(0, md, page_index=1)],
            ),
            fragment_spans=[fragment],
        )


def test_authoritative_line_slices_sort_assignments_by_resolved_line_identity() -> None:
    md = "First.\nSecond."
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(1, "Second."), _line_region(0, "First.")),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=0,
                start=0,
                end=6,
                core_start=0,
                core_end=6,
            ),
            LineAssignmentEvidence(
                global_line_index=1,
                start=7,
                end=len(md),
                core_start=7,
                core_end=len(md),
            ),
        ),
    )

    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        source_hashes=_SYNTHETIC_SOURCE_HASHES,
        markdown_text=md,
        pdf_line_index=_pdf_line_index(
            _pdf_line(0, "First."),
            _pdf_line(1, "Second."),
        ),
        fragment_spans=[fragment],
    )

    assert [
        line["markdown_fragments"][0]["markdown_offsets"]
        for line in shard.alignment_json["lines"]
    ] == [{"start": 0, "end": 6}, {"start": 7, "end": len(md)}]


def test_authoritative_line_slice_rejects_core_removed_by_trimming() -> None:
    md = "   Known line."
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(_line_region(0, "Known line."),),
        evidence_kind="authoritative_line_slices",
        line_assignments=(
            LineAssignmentEvidence(
                global_line_index=0,
                start=0,
                end=len(md),
                core_start=0,
                core_end=3,
            ),
        ),
    )

    with pytest.raises(AlignmentBuildInvariantError, match="core became empty"):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            source_hashes=_SYNTHETIC_SOURCE_HASHES,
            markdown_text=md,
            pdf_line_index=_pdf_line_index(_pdf_line(0, "Known line.")),
            fragment_spans=[fragment],
        )


def test_pdf_backed_serializer_orders_regions_by_resolved_pdf_line_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    md = "First line.\nSecond line."
    first_region = _line_region(0, "First line.")
    second_region = _line_region(1, "Second line.")
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(md),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(first_region, second_region),
        evidence_kind="coarse",
    )
    candidate_generation_calls = 0
    original = alignment_module.line_span_candidates_for_lines

    def counted_candidates(*args: object, **kwargs: object) -> object:
        nonlocal candidate_generation_calls
        candidate_generation_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        alignment_module, "line_span_candidates_for_lines", counted_candidates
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
    assert candidate_generation_calls == 1
