from __future__ import annotations

from doc_processing.extraction.statement_location import CanonicalStatementLocation
from doc_processing.reconciliation.intervals import partition_overlapping_locations
from doc_processing.reconciliation import reconcile_statements
from doc_processing.text_spans import TextSpan
from tests.doc_processing.reconciliation.scenarios import tex_result, tex_statement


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

    partitioned, count = partition_overlapping_locations(markdown, locations)

    assert count == 1
    assert partitioned[0].span == TextSpan(0, 150)
    assert partitioned[1].span == TextSpan(150, 300)


def test_odd_overlap_gives_extra_character_to_right_statement() -> None:
    markdown = "x" * 301
    locations = {
        0: _location(markdown, 0, 201),
        1: _location(markdown, 100, 301),
    }

    partitioned, _ = partition_overlapping_locations(markdown, locations)

    assert partitioned[0].span == TextSpan(0, 150)
    assert partitioned[1].span == TextSpan(150, 301)
    assert 201 - 150 == 51


def test_multi_statement_component_is_deterministic_and_nonoverlapping() -> None:
    markdown = "x" * 400
    forward = {
        2: _location(markdown, 180, 360),
        0: _location(markdown, 0, 220),
        1: _location(markdown, 100, 300),
    }
    reverse = dict(reversed(tuple(forward.items())))

    first, first_count = partition_overlapping_locations(markdown, forward)
    second, second_count = partition_overlapping_locations(markdown, reverse)

    assert first == second
    assert first_count == second_count == 2
    spans = [first[index].span for index in range(3)]
    assert all(span.start < span.end for span in spans)
    assert all(left.end <= right.start for left, right in zip(spans, spans[1:]))


def test_identical_three_way_overlap_is_partitioned_proportionally() -> None:
    markdown = "x" * 300
    locations = {
        2: _location(markdown, 0, 300),
        0: _location(markdown, 0, 300),
        1: _location(markdown, 0, 300),
    }

    partitioned, count = partition_overlapping_locations(markdown, locations)

    assert count == 2
    assert [partitioned[index].span for index in range(3)] == [
        TextSpan(0, 100),
        TextSpan(100, 200),
        TextSpan(200, 300),
    ]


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
