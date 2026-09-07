from dataclasses import replace

import pytest

from doc_processing.extraction.location_evidence import (
    StatementLocationAtom,
    project_statement_location_for_production,
)
from doc_processing.extraction.statement_location_contracts import (
    SHORT_MISMATCH_UNBOUNDED_ANOMALY,
    StatementLocationMethod,
)
from doc_processing.statement_location_contracts import (
    LocationSourceKind,
    ProductionGeometrySlice,
    ProductionStatementLocation,
    ProductionTextLocation,
)
from doc_processing.text_spans import TextSpan


def _atom(
    start: int,
    end: int,
    *,
    method: StatementLocationMethod = "weak_interval",
    canonical: bool = False,
    source_order: int = 0,
    **overrides: object,
) -> StatementLocationAtom:
    values = {
        "source_kind": "statement",
        "span": TextSpan(start, end),
        "method": method,
        "start_evidence": "raw_exact" if canonical else "ordered_alignment",
        "end_evidence": "raw_exact" if canonical else "matched_interval",
        "canonical": canonical,
        "fragment_shape": None if canonical else "internal",
        "source_order": source_order,
    }
    values.update(overrides)
    return StatementLocationAtom(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "method",
    ["exact_raw", "exact_normalized", "aligned_two_sided"],
)
def test_canonical_rich_methods_project_to_one_canonical_location(
    method: StatementLocationMethod,
) -> None:
    projection = project_statement_location_for_production(
        (_atom(10, 30, method=method, canonical=True),),
        source_kind="statement",
        canonical_offsets=(10, 30),
    )

    assert projection.outcome == "canonical"
    assert [(item.role, item.span) for item in projection.text_locations] == [
        ("canonical", TextSpan(10, 30))
    ]


@pytest.mark.parametrize("method", ["bounded_one_sided", "weak_interval"])
def test_noncanonical_rich_methods_project_to_best_effort_locations(
    method: StatementLocationMethod,
) -> None:
    projection = project_statement_location_for_production(
        (_atom(10, 20, method=method),),
        source_kind="statement",
        canonical_offsets=None,
    )

    assert projection.outcome == "best_effort"
    assert projection.text_locations[0].role == "best_effort"
    assert projection.text_locations[0].navigation is True
    assert projection.text_locations[0].atomic_chunk_protection is True


def test_unlocated_and_diagnostic_only_evidence_project_to_no_location() -> None:
    unsafe = _atom(
        10,
        20,
        anomalies=(SHORT_MISMATCH_UNBOUNDED_ANOMALY,),
    )

    empty = project_statement_location_for_production(
        (), source_kind="statement", canonical_offsets=None
    )
    diagnostic = project_statement_location_for_production(
        (unsafe,), source_kind="statement", canonical_offsets=None
    )

    assert empty.outcome == diagnostic.outcome == "unlocated"
    assert empty.text_locations == diagnostic.text_locations == ()


@pytest.mark.parametrize(
    "unsafe",
    [
        _atom(10, 20, tie_count=2),
        _atom(10, 20, candidate_truncated=True),
        _atom(10, 20, anomalies=(SHORT_MISMATCH_UNBOUNDED_ANOMALY,)),
    ],
)
def test_ambiguous_truncated_and_blocked_evidence_gain_no_capabilities(
    unsafe: StatementLocationAtom,
) -> None:
    projection = project_statement_location_for_production(
        (unsafe,), source_kind="statement", canonical_offsets=None
    )

    assert projection.text_locations == ()
    assert projection.geometry_slices == ()


@pytest.mark.parametrize(
    "unsafe_facts",
    [
        {"tie_count": 2},
        {"candidate_truncated": True},
        {"anomalies": (SHORT_MISMATCH_UNBOUNDED_ANOMALY,)},
    ],
)
def test_unsafe_canonical_evidence_is_not_published(
    unsafe_facts: dict[str, object],
) -> None:
    region = {
        "page_index": 0,
        "bbox_2d": [0.0, 0.0, 10.0, 10.0],
        "coordinate_space": "pdf_page",
    }
    canonical = _atom(
        10,
        30,
        method="exact_raw",
        canonical=True,
        pdf_regions=(region,),
        **unsafe_facts,
    )

    projection = project_statement_location_for_production(
        (canonical,),
        source_kind="statement",
        canonical_offsets=(10, 30),
    )

    assert projection.text_locations == ()
    assert projection.geometry_slices == ()


def test_unsafe_canonical_evidence_falls_back_to_a_safe_contiguous_atom() -> None:
    unsafe_canonical = _atom(
        0,
        100,
        method="exact_raw",
        canonical=True,
        tie_count=2,
    )
    safe_fragment = _atom(20, 40, source_order=1)

    projection = project_statement_location_for_production(
        (unsafe_canonical, safe_fragment),
        source_kind="statement",
        canonical_offsets=(0, 100),
    )

    [selected] = projection.text_locations
    assert selected.span == TextSpan(20, 40)
    assert selected.role == "best_effort"


@pytest.mark.parametrize("source_kind", ["statement", "proof"])
def test_separated_supported_islands_publish_with_their_own_geometry_without_a_hull(
    source_kind: LocationSourceKind,
) -> None:
    first_region = {"page_index": 0, "global_line_index": 1}
    second_region = {"page_index": 0, "global_line_index": 4}
    projection = project_statement_location_for_production(
        (
            _atom(
                40,
                50,
                source_order=1,
                source_kind=source_kind,
                line_regions=(second_region,),
            ),
            _atom(
                10,
                20,
                source_order=0,
                source_kind=source_kind,
                line_regions=(first_region,),
            ),
            _atom(25, 35, source_kind=source_kind, tie_count=2),
        ),
        source_kind=source_kind,
        canonical_offsets=None,
    )

    assert [location.span for location in projection.text_locations] == [
        TextSpan(10, 20),
        TextSpan(40, 50),
    ]
    assert [location.source_order for location in projection.text_locations] == [0, 1]
    assert projection.geometry_slices == (
        ProductionGeometrySlice(0, TextSpan(10, 20), line_regions=(first_region,)),
        ProductionGeometrySlice(1, TextSpan(40, 50), line_regions=(second_region,)),
    )


def test_canonical_dominates_fragments_but_retains_contained_geometry() -> None:
    region = {
        "page_index": 0,
        "bbox_2d": [0.0, 0.0, 10.0, 10.0],
        "coordinate_space": "pdf_page",
    }
    canonical = _atom(0, 100, method="exact_raw", canonical=True)
    fragment = _atom(20, 30, source_order=1, pdf_regions=(region,))

    projection = project_statement_location_for_production(
        (fragment, canonical),
        source_kind="statement",
        canonical_offsets=(0, 100),
    )

    assert [location.span for location in projection.text_locations] == [
        TextSpan(0, 100)
    ]
    assert projection.geometry_slices == (
        ProductionGeometrySlice(
            text_location_index=0,
            span=TextSpan(20, 30),
            pdf_regions=(region,),
        ),
    )


def test_whole_span_geometry_failure_does_not_discard_local_slices() -> None:
    line_region = {"page_index": 1, "global_line_index": 7}
    canonical = _atom(0, 100, method="exact_raw", canonical=True)
    first = _atom(10, 20, source_order=0, line_regions=(line_region,))
    second = _atom(70, 80, source_order=1, line_regions=(line_region,))

    projection = project_statement_location_for_production(
        (canonical, first, second),
        source_kind="statement",
        canonical_offsets=(0, 100),
    )

    assert [geometry.span for geometry in projection.geometry_slices] == [
        TextSpan(10, 20),
        TextSpan(70, 80),
    ]


def test_geometry_slice_must_be_contained_by_its_owning_location() -> None:
    location = ProductionTextLocation(
        source_kind="statement",
        source_order=0,
        span=TextSpan(10, 20),
        role="best_effort",
        navigation=True,
        atomic_chunk_protection=True,
    )
    geometry = ProductionGeometrySlice(
        text_location_index=0,
        span=TextSpan(5, 15),
        line_regions=({"page_index": 0},),
    )

    with pytest.raises(ValueError, match="contained"):
        ProductionStatementLocation((location,), (geometry,))


def test_canonical_location_must_equal_canonical_offsets() -> None:
    canonical = _atom(10, 30, method="exact_raw", canonical=True)

    with pytest.raises(ValueError, match="agree exactly"):
        project_statement_location_for_production(
            (canonical,),
            source_kind="statement",
            canonical_offsets=(10, 31),
        )


def test_rich_method_boundary_and_safety_facts_remain_upstream() -> None:
    rich = replace(
        _atom(10, 20),
        start_evidence="prefix_anchor",
        end_evidence="next_statement",
        tie_count=2,
        candidate_truncated=True,
    )

    assert rich.method == "weak_interval"
    assert rich.start_evidence == "prefix_anchor"
    assert rich.end_evidence == "next_statement"
    assert rich.tie_count == 2
    assert rich.candidate_truncated is True
