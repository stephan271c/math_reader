from __future__ import annotations

import pytest

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchSourceScope,
    prepare_statement_search_scope,
    prepared_scope_key,
)
from doc_processing.extraction.statement_offsets import (
    enumerate_light_exact_span_matches,
    enumerate_offset_token_exact_span_matches,
)


@pytest.mark.parametrize(
    ("start", "end", "raw_text", "message"),
    [
        (-1, 0, "x", "ordered and non-negative"),
        (4, 3, "", "ordered and non-negative"),
        (2, 4, "x", "raw text length"),
    ],
)
def test_source_scope_rejects_invalid_bounds(
    start: int,
    end: int,
    raw_text: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        StatementSearchSourceScope(
            scope_id="part:one",
            raw_text=raw_text,
            document_start=start,
            document_end=end,
        )


def test_source_scope_fails_before_preparation_when_outside_document() -> None:
    source_scope = StatementSearchSourceScope(
        scope_id="part:one",
        raw_text="target",
        document_start=5,
        document_end=11,
    )

    with pytest.raises(ValueError, match="beyond the document"):
        prepare_statement_search_scope(
            PreparedStatementSearchContext(),
            document_markdown="short",
            source_scope=source_scope,
        )


def test_canonical_scope_key_is_stable_and_equal_text_parts_do_not_collide() -> None:
    markdown = "same\n\nsame"
    first_source = StatementSearchSourceScope("part:first", "same", 0, 4)
    second_source = StatementSearchSourceScope("part:second", "same", 6, 10)
    context = PreparedStatementSearchContext()

    first = prepare_statement_search_scope(
        context, document_markdown=markdown, source_scope=first_source
    )
    equivalent = prepare_statement_search_scope(
        context,
        document_markdown=markdown,
        source_scope=StatementSearchSourceScope("part:first", "same", 0, 4),
    )
    second = prepare_statement_search_scope(
        context, document_markdown=markdown, source_scope=second_source
    )

    assert first is equivalent
    assert prepared_scope_key(first) == ("part:first", 0, 4)
    assert prepared_scope_key(second) == ("part:second", 6, 10)
    assert prepared_scope_key(first) != prepared_scope_key(second)


@pytest.mark.parametrize(
    ("source", "query", "expected"),
    [
        ("THEOREM Alpha", "theorem alpha", (0, 13)),
        ("Theorem\n\nAlpha", "theorem alpha", (0, 14)),
        ("Straße", "STRASSE", (0, 6)),
        (r"$x_1 \in A$", r"$x_1 \in A$", (0, 11)),
    ],
)
def test_light_projection_round_trips_raw_offsets(
    source: str,
    query: str,
    expected: tuple[int, int],
) -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document", raw_text=source, document_start=0
    )
    prepared_query = context.prepare_query(query)

    start = scope.light.text.index(prepared_query.light_text)
    raw_span = scope.light.raw_span(start, start + len(prepared_query.light_text))

    assert raw_span == expected
    assert source[raw_span[0] : raw_span[1]] == source


def test_prepared_scope_retains_heading_and_repeated_occurrence_offsets() -> None:
    source = "# Theorem 1\nAlpha beta.\n\n# Theorem 2\nAlpha beta."
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(scope_id="part:1", raw_text=source, document_start=40)
    query = context.prepare_query("Alpha beta.")

    first = scope.light.text.index(query.light_text)
    second = scope.light.text.index(query.light_text, first + 1)

    assert scope.light.raw_span(first, first + len(query.light_text)) == (12, 23)
    assert scope.light.raw_span(second, second + len(query.light_text)) == (37, 48)
    assert scope.document_start == 40
    assert scope.document_end == 40 + len(source)


def test_offset_tokens_retain_raw_span_for_nfkc_length_expansion() -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(scope_id="document", raw_text="x²", document_start=0)

    assert [
        (token.value, token.raw_start, token.raw_end)
        for token in scope.offset_tokens.tokens
    ] == [("x", 0, 1), ("sup", 1, 2), ("2", 1, 2)]


def test_context_prepares_each_scope_and_distinct_query_once() -> None:
    context = PreparedStatementSearchContext()

    first_scope = context.prepare_scope(
        scope_id="part:1", raw_text="Repeated statement.", document_start=10
    )
    second_scope = context.prepare_scope(
        scope_id="part:1", raw_text="Repeated statement.", document_start=10
    )
    first_query = context.prepare_query("Repeated statement.")
    second_query = context.prepare_query("Repeated statement.")

    assert first_scope is second_scope
    assert first_query is second_query


def test_bounded_queries_reuse_projection_and_tokens() -> None:
    context = PreparedStatementSearchContext()
    source = "before target alpha beta after"
    scope = context.prepare_scope(
        scope_id="document", raw_text=source, document_start=0
    )
    projected = scope.projected_bounds(7, 24)
    token_range = scope.token_range(7, 24)

    assert scope.light.text[slice(*projected)] == "target alpha beta"
    assert scope.token_values[slice(*token_range)] == ("target", "alpha", "beta")


def test_prepared_views_materialize_token_values_once_for_hot_search_loops() -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document",
        raw_text="alpha beta gamma " * 100,
        document_start=0,
    )
    query = context.prepare_query("alpha beta gamma")

    assert scope.token_values is scope.token_values
    assert query.token_values is query.token_values


@pytest.mark.parametrize(
    ("source", "query", "strategy"),
    [
        ("Theorem alpha.", "Theorem alpha.", "direct"),
        ("THEOREM alpha.", "Theorem alpha.", "case_insensitive_direct"),
        ("Theorem\n alpha.", "Theorem alpha.", "compact_whitespace"),
    ],
)
def test_light_match_retains_distinct_raw_evidence(
    source: str,
    query: str,
    strategy: str,
) -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document", raw_text=source, document_start=0
    )

    matches = enumerate_light_exact_span_matches(scope, context.prepare_query(query))

    assert [(match.span, match.strategy) for match in matches] == [
        ((0, len(source)), strategy)
    ]


def test_offset_token_evidence_remains_separate_from_light_exact() -> None:
    source = "Proposition. x ∈ A implies x² is bounded."
    query_text = r"Proposition. x \in A implies x^2 is bounded."
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document", raw_text=source, document_start=0
    )
    query = context.prepare_query(query_text)

    assert enumerate_light_exact_span_matches(scope, query) == ()
    token_matches = enumerate_offset_token_exact_span_matches(scope, query)

    assert len(token_matches) == 1
    assert token_matches[0].span == (0, len(source) - 1)
    assert token_matches[0].strategy == "normalized_full"


@pytest.mark.parametrize(
    ("source", "query"),
    [
        ("Maß.", "Mas"),
        ("ß", "s"),
    ],
)
def test_light_match_does_not_slice_casefold_expansion(
    source: str,
    query: str,
) -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document", raw_text=source, document_start=0
    )

    assert enumerate_light_exact_span_matches(scope, context.prepare_query(query)) == ()


def test_light_match_preserves_outer_query_whitespace_for_direct_evidence() -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document", raw_text=" exact ", document_start=0
    )

    matches = enumerate_light_exact_span_matches(
        scope,
        context.prepare_query(" exact "),
    )

    assert [(match.span, match.strategy) for match in matches] == [((0, 7), "direct")]
