from __future__ import annotations

import pytest

import doc_processing.extraction.statement_offsets as statement_offsets_module
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchPreparationCounters,
)
from doc_processing.extraction.statement_offsets import (
    enumerate_light_exact_span_matches,
    enumerate_offset_token_exact_span_matches,
    find_prepared_statement_recovery_span_match,
)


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
    counters = StatementSearchPreparationCounters()
    context = PreparedStatementSearchContext(counters=counters)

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
    assert counters.scope_preparations == 1
    assert counters.query_preparations == 1


def test_bounded_queries_reuse_projection_and_tokens() -> None:
    counters = StatementSearchPreparationCounters()
    context = PreparedStatementSearchContext(counters=counters)
    source = "before target alpha beta after"
    scope = context.prepare_scope(
        scope_id="document", raw_text=source, document_start=0
    )
    preparation_counts = (
        counters.scope_preparations,
        counters.query_preparations,
    )

    projected = scope.projected_bounds(7, 24)
    token_range = scope.token_range(7, 24)

    assert scope.light.text[slice(*projected)] == "target alpha beta"
    assert scope.token_values[slice(*token_range)] == ("target", "alpha", "beta")
    assert preparation_counts == (
        counters.scope_preparations,
        counters.query_preparations,
    )
    assert counters.bounded_projection_queries == 1
    assert counters.bounded_token_queries == 1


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


def test_best_candidate_light_exact_skips_lower_tiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document", raw_text="Exact statement.", document_start=0
    )
    monkeypatch.setattr(
        statement_offsets_module,
        "enumerate_offset_token_exact_span_matches",
        lambda *_args, **_kwargs: pytest.fail("light exact evaluated token fallback"),
    )
    monkeypatch.setattr(
        statement_offsets_module,
        "enumerate_prefix_recovery_span_matches",
        lambda *_args, **_kwargs: pytest.fail(
            "light exact evaluated structural prefix fallback"
        ),
    )

    match = find_prepared_statement_recovery_span_match(
        scope,
        context.prepare_query("Exact statement."),
        context=context,
    )

    assert match is not None
    assert match.strategy == "direct"


def test_best_candidate_token_exact_skips_prefix_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "Proposition. x ∈ A implies x² is bounded."
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document", raw_text=source, document_start=0
    )
    monkeypatch.setattr(
        statement_offsets_module,
        "enumerate_prefix_recovery_span_matches",
        lambda *_args, **_kwargs: pytest.fail(
            "token exact evaluated structural prefix fallback"
        ),
    )

    match = find_prepared_statement_recovery_span_match(
        scope,
        context.prepare_query(r"Proposition. x \in A implies x^2 is bounded."),
        context=context,
    )

    assert match is not None
    assert match.strategy == "normalized_full"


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
