from __future__ import annotations

import pytest

from doc_processing.retrieval.search_normalization import (
    normalize_search_query,
    normalize_search_text,
    normalize_websearch_query,
)


def _tokens(value: str) -> set[str]:
    return set(value.split())


def test_greek_latex_unicode_and_plain_text_normalize_compatibly() -> None:
    assert normalize_search_text(r"\alpha") == "alpha"
    assert normalize_search_text("α") == "alpha"
    assert normalize_search_query("alpha") == "alpha"
    assert normalize_search_query(r"\alpha") == "alpha"
    assert normalize_search_query("α") == "alpha"


def test_relation_latex_ascii_and_unicode_normalize_compatibly() -> None:
    assert normalize_search_text(r"\leq") == "le"
    assert normalize_search_text("<=") == "le"
    assert normalize_search_text("≤") == "le"
    assert normalize_search_query(r"\leq") == "le"
    assert normalize_search_query("<=") == "le"
    assert normalize_search_query("≤") == "le"


def test_mathbb_and_rendered_real_numbers_have_semantic_overlap() -> None:
    latex_tokens = _tokens(normalize_search_text(r"\mathbb{R}"))
    rendered_tokens = _tokens(normalize_search_text("ℝ"))

    assert {"r", "real"}.issubset(latex_tokens)
    assert {"r", "real"}.issubset(rendered_tokens)


def test_set_queries_canonicalize_to_single_concept_terms() -> None:
    assert normalize_search_query(r"\mathbb{N}") == "natural"
    assert normalize_search_query("ℕ") == "natural"
    assert normalize_search_query("natural numbers") == "natural"
    assert normalize_search_query("naturals") == "natural"
    assert normalize_search_query(r"\mathbb{Q}") == "rational"
    assert normalize_search_query("ℚ") == "rational"
    assert normalize_search_query("rational numbers") == "rational"
    assert normalize_search_query("rationals") == "rational"
    assert normalize_search_query(r"\mathbb{R}") == "real"
    assert normalize_search_query("ℝ") == "real"
    assert normalize_search_query("real numbers") == "real"
    assert normalize_search_query("reals") == "real"
    assert normalize_search_query(r"\mathbb{Z}") == "integer"
    assert normalize_search_query("ℤ") == "integer"
    assert normalize_search_query("integer numbers") == "integer"
    assert normalize_search_query("integers") == "integer"
    assert normalize_search_query(r"\mathbb{C}") == "complex"
    assert normalize_search_query("ℂ") == "complex"
    assert normalize_search_query("complex numbers") == "complex"
    assert normalize_search_query("complexes") == "complex"


def test_websearch_query_preserves_phrases_negation_and_or() -> None:
    assert normalize_websearch_query('"alpha beta"') == '"alpha beta"'
    assert normalize_websearch_query("alpha -beta") == "alpha -beta"
    assert normalize_websearch_query("alpha OR beta") == "alpha OR beta"
    assert normalize_websearch_query("alpha or beta") == "alpha OR beta"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("operator theory", "operator theory"),
        ("alpha-beta", "alpha beta"),
        ("alpha - beta", "alpha beta"),
        ("alpha -beta", "alpha -beta"),
        ('-"quoted phrase"', '-"quoted phrase"'),
    ],
)
def test_websearch_query_recognizes_or_and_hyphen_only_at_operator_boundaries(
    query: str,
    expected: str,
) -> None:
    assert normalize_websearch_query(query) == expected


def test_websearch_query_normalizes_math_inside_preserved_syntax() -> None:
    assert (
        normalize_websearch_query(r'"\alpha \leq beta" OR \mathbb{R} -\gamma')
        == '"alpha le beta" OR real -gamma'
    )
    assert normalize_websearch_query(r'-"real numbers"') == '-"real"'
    assert normalize_websearch_query(r"\alpha OR \beta") == "alpha OR beta"


def test_websearch_query_drops_empty_segments() -> None:
    assert normalize_websearch_query("") == ""
    assert normalize_websearch_query("!?.") == ""
    assert normalize_websearch_query("OR alpha OR OR") == "alpha"


def test_websearch_query_canonicalizes_set_terms() -> None:
    assert normalize_websearch_query("real numbers") == "real"
    assert normalize_websearch_query(r"\mathbb{R}") == "real"
    assert normalize_websearch_query("ℝ") == "real"


def test_websearch_query_treats_unmatched_quote_as_phrase() -> None:
    assert normalize_websearch_query(r'"\alpha \leq beta') == '"alpha le beta"'


def test_set_text_canonicalizes_plain_plural_terms() -> None:
    cases = [
        ("The natural numbers are infinite.", "natural", "numbers"),
        ("The rationals are dense.", "rational", "rationals"),
        ("The reals are complete.", "real", "reals"),
        ("The integers form a ring.", "integer", "integers"),
        ("The complexes are algebraically closed.", "complex", "complexes"),
    ]

    for text, canonical_term, original_plural in cases:
        tokens = _tokens(normalize_search_text(text))

        assert canonical_term in tokens
        assert original_plural not in tokens


def test_statement_names_and_numbering_are_preserved() -> None:
    tokens = _tokens(normalize_search_text("Theorem 4.5. Let X be compact."))

    assert "theorem" in tokens
    assert {"4", "5"}.issubset(tokens)


def test_labels_and_references_keep_searchable_tokens() -> None:
    tokens = _tokens(normalize_search_text(r"\label{thm:main} see \ref{lem:aux}"))

    assert {"label", "thm", "main", "ref", "lem", "aux"}.issubset(tokens)
