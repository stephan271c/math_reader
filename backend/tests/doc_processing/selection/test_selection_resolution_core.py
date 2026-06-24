from __future__ import annotations

import pytest

from doc_processing.selection.resolution import (
    SelectionGeometry,
    SelectionGeometryError,
    SelectionAlignmentInvariantError,
    SelectionLineRegion,
    SelectionOffsets,
    SelectionPageGeometry,
    SelectionRectGeometry,
    SelectionResolutionResult,
    resolve_from_alignment_index,
)
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
    parse_alignment_line_read_models,
)
from tests.selection_builders import (
    alignment_line,
    alignment_page,
    mapped_fragment,
)


def _rect(
    x0: float = 0,
    y0: float = 0,
    x1: float = 100,
    y1: float = 20,
) -> SelectionRectGeometry:
    return SelectionRectGeometry(x0=x0, y0=y0, x1=x1, y1=y1)


def _page(
    *,
    page_index: int = 0,
    rects: tuple[SelectionRectGeometry, ...] | None = None,
) -> SelectionPageGeometry:
    return SelectionPageGeometry(
        page_index=page_index,
        rects=rects if rects is not None else (_rect(),),
    )


def _geometry(*pages: SelectionPageGeometry) -> SelectionGeometry:
    return SelectionGeometry.from_pages(pages)


def test_resolve_from_alignment_index_returns_typed_result() -> None:
    alignment = alignment_page(
        [
            alignment_line(
                "Raw Line",
                global_line_index=0,
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=_geometry(_page()),
        raw_text="Raw Line",
    )

    assert isinstance(result, SelectionResolutionResult)
    assert not isinstance(result, dict)
    assert result.text == "Raw Line"


def test_resolve_from_alignment_index_accepts_selection_geometry() -> None:
    alignment = alignment_page(
        [
            alignment_line(
                "For every n the sequence converges.",
                global_line_index=0,
                block_index=7,
                markdown_fragments=[
                    mapped_fragment(
                        "For every $n > 0$ the sequence converges.",
                        start=10,
                        end=53,
                        sentence_indices=[0],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=_geometry(_page()),
        raw_text="For every n the sequence converges.",
    )

    assert result is not None
    assert result.text == "For every $n > 0$ the sequence converges."
    assert result.source_offsets == SelectionOffsets(start=10, end=53)
    assert result.resolution_method == "alignment"


def test_resolve_from_alignment_index_rejects_raw_page_inputs() -> None:
    alignment = alignment_page(
        [
            alignment_line(
                "Raw Line",
                global_line_index=0,
                page_index=1,
            ),
        ]
    )

    with pytest.raises(SelectionGeometryError, match="requires SelectionGeometry"):
        resolve_from_alignment_index(
            alignment=alignment,
            pages=[
                {
                    "page_index": 1,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            raw_text="Raw Line",
        )


def test_selection_geometry_exposes_canonical_page_rect_mapping() -> None:
    geometry = SelectionGeometry.from_pages(
        (
            _page(page_index=2, rects=(_rect(x0=10, y0=20, x1=30, y1=40),)),
            _page(page_index=0, rects=(_rect(x0=0, y0=0, x1=100, y1=20),)),
        )
    )

    assert geometry.page_indices == {0, 2}
    rects_by_page = geometry.rects_by_page
    assert rects_by_page[0][0].as_tuple == (0, 0, 100, 20)
    assert rects_by_page[2][0].as_tuple == (10, 20, 30, 40)


def test_selection_geometry_direct_construction_accepts_valid_multi_page_geometry() -> (
    None
):
    geometry = SelectionGeometry(
        pages=(
            _page(page_index=0),
            _page(page_index=2, rects=(_rect(x0=10, y0=20, x1=30, y1=40),)),
        )
    )

    assert geometry.page_indices == {0, 2}


def test_selection_rect_geometry_accepts_valid_rectangle() -> None:
    rect = SelectionRectGeometry(x0=0, y0=1, x1=10, y1=20)

    assert rect.as_tuple == (0, 1, 10, 20)


@pytest.mark.parametrize(
    ("coordinates", "match"),
    [
        ({"x0": True, "y0": 0, "x1": 10, "y1": 20}, "finite numbers"),
        ({"x0": "0", "y0": 0, "x1": 10, "y1": 20}, "finite numbers"),
        ({"x0": float("nan"), "y0": 0, "x1": 10, "y1": 20}, "finite numbers"),
        ({"x0": float("inf"), "y0": 0, "x1": 10, "y1": 20}, "finite numbers"),
        ({"x0": 10, "y0": 0, "x1": 0, "y1": 20}, "x0 < x1"),
        ({"x0": 0, "y0": 20, "x1": 10, "y1": 0}, "y0 < y1"),
        ({"x0": 0, "y0": 0, "x1": 0, "y1": 20}, "x0 < x1"),
        ({"x0": 0, "y0": 0, "x1": 10, "y1": 0}, "y0 < y1"),
    ],
)
def test_selection_rect_geometry_rejects_malformed_coordinates(
    coordinates: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(SelectionGeometryError, match=match):
        SelectionRectGeometry(**coordinates)


@pytest.mark.parametrize(
    ("page_index", "match"),
    [
        (-1, "non-negative"),
        (True, "integer"),
        ("0", "integer"),
    ],
)
def test_selection_page_geometry_rejects_invalid_page_indices(
    page_index: object,
    match: str,
) -> None:
    with pytest.raises(SelectionGeometryError, match=match):
        SelectionPageGeometry(page_index=page_index, rects=(_rect(),))


def test_selection_page_geometry_rejects_empty_rect_tuple() -> None:
    with pytest.raises(SelectionGeometryError, match="non-empty tuple"):
        SelectionPageGeometry(page_index=0, rects=())


def test_selection_geometry_from_pages_rejects_raw_page_shapes() -> None:
    with pytest.raises(SelectionGeometryError, match="SelectionPageGeometry"):
        SelectionGeometry.from_pages([{"page_index": 0, "rects": []}])


def test_selection_geometry_rejects_empty_pages() -> None:
    with pytest.raises(SelectionGeometryError, match="non-empty tuple"):
        SelectionGeometry(pages=())


def test_selection_geometry_rejects_duplicate_page_geometry() -> None:
    with pytest.raises(SelectionGeometryError, match="duplicate page_index 0"):
        _geometry(
            _page(page_index=0, rects=(_rect(x0=0, y0=0, x1=100, y1=20),)),
            _page(page_index=0, rects=(_rect(x0=200, y0=200, x1=300, y1=300),)),
        )


def test_resolve_from_alignment_index_returns_none_when_no_line_matches() -> None:
    alignment = alignment_page(
        [
            alignment_line(
                "Unmapped Line 0",
                global_line_index=0,
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=_geometry(_page(rects=(_rect(x0=200, y0=200, x1=300, y1=300),))),
        raw_text="Some noisy text",
    )

    assert result is None


def test_resolve_from_alignment_index_accepts_selection_alignment_index() -> None:
    line = _typed_alignment_line("Raw Line")

    result = resolve_from_alignment_index(
        alignment=SelectionAlignmentIndex(lines=(line,)),
        pages=_geometry(_page()),
        raw_text="Raw Line",
    )

    assert result is not None
    assert result.text == "Raw Line"


def test_resolve_from_alignment_index_returns_none_for_empty_selection_alignment_index() -> (
    None
):
    result = resolve_from_alignment_index(
        alignment=SelectionAlignmentIndex(lines=()),
        pages=_geometry(_page()),
        raw_text="Raw Line",
    )

    assert result is None


def test_selection_offsets_own_span_invariants() -> None:
    assert SelectionOffsets(start=None, end=None).has_valid_span is False
    assert SelectionOffsets(start=0, end=1).has_valid_span is True


@pytest.mark.parametrize(
    "offsets",
    [
        {"start": None, "end": 1},
        {"start": 1, "end": None},
        {"start": True, "end": 2},
        {"start": 2, "end": 2},
        {"start": 3, "end": 2},
    ],
)
def test_selection_offsets_reject_invalid_states(offsets: dict[str, object]) -> None:
    with pytest.raises(SelectionAlignmentInvariantError):
        SelectionOffsets(**offsets)


def _line_region(**overrides: object) -> SelectionLineRegion:
    fields = {
        "page_index": 0,
        "block_index": 1,
        "line_index": 2,
        "global_line_index": 3,
        "bbox_2d": (0.0, 1.0, 2.0, 3.0),
        "text_excerpt": "Known line.",
        "match_modes": ("direct",),
    }
    fields.update(overrides)
    return SelectionLineRegion(**fields)


def test_selection_line_region_accepts_optional_identity_and_bbox_fields() -> None:
    region = _line_region(
        block_index=None,
        line_index=None,
        global_line_index=None,
        bbox_2d=None,
    )

    assert region.page_index == 0
    assert region.bbox_2d is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"page_index": None}, r"page_index"),
        ({"page_index": True}, r"page_index"),
        ({"page_index": "0"}, r"page_index"),
        ({"block_index": True}, r"block_index"),
        ({"line_index": "2"}, r"line_index"),
        ({"global_line_index": False}, r"global_line_index"),
        ({"bbox_2d": [0.0, 1.0, 2.0, 3.0]}, r"bbox_2d"),
        ({"bbox_2d": (0.0, 1.0, 2.0)}, r"bbox_2d"),
        ({"bbox_2d": (0.0, 1.0, float("nan"), 3.0)}, r"bbox_2d"),
        ({"bbox_2d": (0.0, 1.0, True, 3.0)}, r"bbox_2d"),
        ({"text_excerpt": None}, r"text_excerpt"),
        ({"match_modes": ["direct"]}, r"match_modes"),
        ({"match_modes": (1,)}, r"match_modes"),
    ],
)
def test_selection_line_region_rejects_invalid_states(
    overrides: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(SelectionAlignmentInvariantError, match=match):
        _line_region(**overrides)


def test_resolve_from_alignment_index_rejects_non_list_alignment_lines() -> None:
    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"alignment\.lines must be a list",
    ):
        resolve_from_alignment_index(
            alignment={"lines": {}},
            pages=_geometry(_page()),
            raw_text="Raw Line",
        )


def test_parse_alignment_line_read_models_translates_constructor_errors() -> None:
    line = alignment_line("Raw Line", global_line_index=0)
    line["text"] = 123

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"alignment\.lines\[0\].*text",
    ):
        parse_alignment_line_read_models(
            [line],
            markdown_text=None,
            error_cls=SelectionAlignmentInvariantError,
        )


def test_parse_alignment_line_read_models_translates_fragment_constructor_errors() -> (
    None
):
    line = alignment_line(
        "Raw Line",
        global_line_index=0,
        markdown_fragments=[{"text": 123}],
    )

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"alignment\.lines\[0\]\.markdown_fragments\[0\].*text",
    ):
        parse_alignment_line_read_models(
            [line],
            markdown_text=None,
            error_cls=SelectionAlignmentInvariantError,
        )


def test_parse_alignment_line_read_models_rejects_typed_tuple() -> None:
    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"alignment\.lines must be a list",
    ):
        parse_alignment_line_read_models(
            (_typed_alignment_line("Raw Line"),),
            markdown_text=None,
            error_cls=SelectionAlignmentInvariantError,
        )


def test_resolve_from_alignment_index_rejects_line_missing_bbox() -> None:
    line = alignment_line("Raw Line", global_line_index=0)
    del line["bbox_2d"]

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"alignment\.lines\[0\]\.bbox_2d",
    ):
        resolve_from_alignment_index(
            alignment=alignment_page([line]),
            pages=_geometry(_page()),
            raw_text="Raw Line",
        )


@pytest.mark.parametrize(
    "markdown_offsets",
    [
        {"start": 3, "end": 3},
        {"start": 3},
    ],
)
def test_resolve_from_alignment_index_rejects_invalid_markdown_offsets(
    markdown_offsets: dict[str, int],
) -> None:
    alignment = alignment_page(
        [
            alignment_line(
                "Raw Line",
                global_line_index=0,
                markdown_fragments=[
                    {
                        "text": "Raw Line",
                        "markdown_offsets": markdown_offsets,
                    }
                ],
            )
        ]
    )

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"markdown_offsets",
    ):
        resolve_from_alignment_index(
            alignment=alignment,
            pages=_geometry(_page()),
            raw_text="Raw Line",
        )


def test_resolve_from_alignment_index_rejects_null_markdown_offsets() -> None:
    alignment = alignment_page(
        [
            alignment_line(
                "Raw Line",
                global_line_index=0,
                markdown_fragments=[
                    {
                        "text": "Raw Line",
                        "markdown_offsets": None,
                    }
                ],
            )
        ]
    )

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"markdown_offsets",
    ):
        resolve_from_alignment_index(
            alignment=alignment,
            pages=_geometry(_page()),
            raw_text="Raw Line",
        )


def test_resolve_from_alignment_index_rejects_out_of_bounds_markdown_offsets() -> None:
    markdown_text = "Raw"
    alignment = alignment_page(
        [
            alignment_line(
                "Raw Line",
                global_line_index=0,
                markdown_fragments=[
                    {
                        "markdown_offsets": {
                            "start": 0,
                            "end": len(markdown_text) + 1,
                        }
                    }
                ],
            )
        ]
    )

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"markdown length",
    ):
        resolve_from_alignment_index(
            alignment=alignment,
            pages=_geometry(_page()),
            raw_text="Raw Line",
            markdown_text=markdown_text,
        )


def test_resolve_from_alignment_index_rejects_typed_out_of_bounds_markdown_offsets() -> (
    None
):
    markdown_text = "Raw"
    line = _typed_alignment_line(
        "Raw Line",
        markdown_start=0,
        markdown_end=len(markdown_text) + 1,
    )

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"markdown length",
    ):
        resolve_from_alignment_index(
            alignment=SelectionAlignmentIndex(lines=(line,)),
            pages=_geometry(_page()),
            raw_text="Raw Line",
            markdown_text=markdown_text,
        )


def _typed_alignment_line(
    text: str,
    *,
    markdown_start: int | None = None,
    markdown_end: int | None = None,
) -> AlignmentLineReadModel:
    fragments: tuple[AlignmentFragmentReadModel, ...]
    if markdown_start is None and markdown_end is None:
        fragments = ()
    else:
        fragments = (
            AlignmentFragmentReadModel(
                text=text,
                markdown_start=markdown_start,
                markdown_end=markdown_end,
                sentence_indices=(),
            ),
        )
    return AlignmentLineReadModel(
        global_line_index=0,
        page_index=0,
        block_index=0,
        line_index=0,
        bbox_2d=(0.0, 0.0, 100.0, 20.0),
        text=text,
        text_excerpt=text,
        markdown_fragments=fragments,
        match_modes=(),
    )


def test_resolve_from_alignment_index_rejects_negative_start_without_markdown_text() -> (
    None
):
    alignment = alignment_page(
        [
            alignment_line(
                "Raw Line",
                global_line_index=0,
                markdown_fragments=[
                    {
                        "markdown_offsets": {
                            "start": -1,
                            "end": 3,
                        }
                    }
                ],
            )
        ]
    )

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"0 <= start < end",
    ):
        resolve_from_alignment_index(
            alignment=alignment,
            pages=_geometry(_page()),
            raw_text="Raw Line",
        )


@pytest.mark.parametrize("sentence_index", [True, "0"])
def test_resolve_from_alignment_index_rejects_invalid_sentence_indices(
    sentence_index: object,
) -> None:
    alignment = alignment_page(
        [
            alignment_line(
                "Raw Line",
                global_line_index=0,
                markdown_fragments=[
                    {
                        "text": "Raw Line",
                        "markdown_offsets": {"start": 0, "end": 8},
                        "sentence_indices": [sentence_index],
                    }
                ],
            )
        ]
    )

    with pytest.raises(
        SelectionAlignmentInvariantError,
        match=r"sentence_indices",
    ):
        resolve_from_alignment_index(
            alignment=alignment,
            pages=_geometry(_page()),
            raw_text="Raw Line",
        )
