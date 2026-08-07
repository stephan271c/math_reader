from __future__ import annotations

from doc_processing.extraction.statement_location import CanonicalStatementLocation
from doc_processing.reconciliation.intervals import partition_overlapping_locations
from doc_processing.reconciliation import reconcile_statements
from doc_processing.text_spans import TextSpan
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


def _location(markdown: str, start: int, end: int) -> CanonicalStatementLocation:
    return CanonicalStatementLocation.from_exact_document_span(
        markdown, TextSpan(start, end)
    )


def test_even_100_character_overlap_is_divided_fifty_fifty() -> None:
    markdown = "x" * 300
    locations = {
        0: _location(markdown, 0, 200),
        1: _location(markdown, 100, 300),
    }

    result = partition_overlapping_locations(markdown, locations)

    assert result.partition_count == 1
    assert result.abstained_count == 0
    assert result.locations[0].span == TextSpan(0, 150)
    assert result.locations[1].span == TextSpan(150, 300)


def test_odd_overlap_gives_extra_character_to_right_statement() -> None:
    markdown = "x" * 301
    locations = {
        0: _location(markdown, 0, 201),
        1: _location(markdown, 100, 301),
    }

    result = partition_overlapping_locations(markdown, locations)

    assert result.locations[0].span == TextSpan(0, 150)
    assert result.locations[1].span == TextSpan(150, 301)
    assert 201 - 150 == 51


def test_nested_pair_uses_midpoint_of_actual_intersection() -> None:
    markdown = "x" * 100
    locations = {
        0: _location(markdown, 0, 100),
        1: _location(markdown, 10, 20),
    }

    result = partition_overlapping_locations(markdown, locations)

    assert result.locations[0].span == TextSpan(0, 15)
    assert result.locations[1].span == TextSpan(15, 20)
    assert all(
        locations[index].span.start
        <= location.span.start
        < location.span.end
        <= locations[index].span.end
        for index, location in result.locations.items()
    )


def test_depth_two_chain_is_deterministic_and_subset_preserving() -> None:
    markdown = "x" * 400
    forward = {
        2: _location(markdown, 200, 360),
        0: _location(markdown, 0, 150),
        1: _location(markdown, 100, 250),
    }
    reverse = dict(reversed(tuple(forward.items())))

    first = partition_overlapping_locations(markdown, forward)
    second = partition_overlapping_locations(markdown, reverse)

    assert first == second
    assert first.partition_count == second.partition_count == 2
    spans = [first.locations[index].span for index in range(3)]
    assert spans == [TextSpan(0, 125), TextSpan(125, 225), TextSpan(225, 360)]
    assert all(span.start < span.end for span in spans)
    assert all(left.end <= right.start for left, right in zip(spans, spans[1:]))
    assert all(
        forward[index].span.start <= span.start < span.end <= forward[index].span.end
        for index, span in enumerate(spans)
    )


def test_true_three_way_overlap_abstains() -> None:
    markdown = "x" * 300
    locations = {
        2: _location(markdown, 0, 300),
        0: _location(markdown, 0, 300),
        1: _location(markdown, 0, 300),
    }

    result = partition_overlapping_locations(markdown, locations)

    assert result.locations == {}
    assert result.partition_count == 0
    assert result.abstained_count == 3


def test_multiway_regression_never_assigns_outside_an_admitted_span() -> None:
    markdown = "x" * 100
    locations = {
        0: _location(markdown, 0, 100),
        1: _location(markdown, 10, 20),
        2: _location(markdown, 15, 90),
    }

    result = partition_overlapping_locations(markdown, locations)

    assert result.locations == {}
    assert result.abstained_count == 3


def test_infeasible_pair_abstains_instead_of_fabricating_nonempty_spans() -> None:
    markdown = "x"
    locations = {
        0: _location(markdown, 0, 1),
        1: _location(markdown, 0, 1),
    }

    result = partition_overlapping_locations(markdown, locations)

    assert result.locations == {}
    assert result.partition_count == 0
    assert result.abstained_count == 2


def test_abstention_rechecks_rows_that_become_adjacent() -> None:
    markdown = "x" * 3
    locations = {
        0: _location(markdown, 0, 2),
        1: _location(markdown, 2, 3),
        2: _location(markdown, 0, 1),
        3: _location(markdown, 1, 2),
    }

    result = partition_overlapping_locations(markdown, locations)

    assert result.abstained_count == 2
    assert result.locations[0].span == TextSpan(0, 1)
    assert result.locations[3].span == TextSpan(1, 2)


def test_geometry_abstention_preserves_llm_statement_identity_and_text() -> None:
    body = "Repeated LLM geometry still preserves every extracted statement identity."
    statements = [llm_statement(body, index) for index in range(3)]

    result = reconcile_statements(
        statements,
        markdown_text=body,
        llm_spans={index: (0, len(body)) for index in range(3)},
    )

    assert [row["statement"] for row in result.statements] == [body, body, body]
    assert [row["index"] for row in result.statements] == [0, 1, 2]
    assert result.statement_locations == ()
    assert all(not fragment.has_markdown for fragment in result.fragment_decisions)
    assert result.residual_geometry_abstention_count == 3


def test_identical_tex_bodies_competing_for_one_occurrence_have_null_geometry() -> None:
    body = "The repeated authored statement has enough exact tokens for one OCR match."

    result = reconcile_statements(
        [],
        markdown_text=body,
        tex_result=tex_result((tex_statement(0, body), tex_statement(1, body))),
    )

    assert len(result.statements) == 2
    assert result.statement_locations == ()
    assert all(not fragment.has_markdown for fragment in result.fragment_decisions)


def test_variant_tex_bodies_competing_for_same_occurrence_have_null_geometry() -> None:
    ocr_body = (
        "Every compact authored statement has enough distinct stable tokens for one "
        "safe OCR location in the final document."
    )
    variant = ocr_body.replace("safe OCR", "safe exact OCR")

    result = reconcile_statements(
        [],
        markdown_text=ocr_body,
        tex_result=tex_result((tex_statement(0, ocr_body), tex_statement(1, variant))),
    )

    assert len(result.statements) == 2
    assert result.statement_locations == ()
