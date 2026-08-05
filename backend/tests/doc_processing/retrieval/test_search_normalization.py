from __future__ import annotations

import pytest

from doc_processing.retrieval.search_normalization import (
    normalize_bm25_query,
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

    assert latex_tokens == {"r", "real", "set_real"}
    assert rendered_tokens == {"r", "real", "set_real"}


def test_set_queries_canonicalize_to_single_concept_terms() -> None:
    assert normalize_search_query(r"\mathbb{N}") == "set_natural"
    assert normalize_search_query("ℕ") == "set_natural"
    assert normalize_search_query("natural numbers") == "set_natural"
    assert normalize_search_query("naturals") == "set_natural"
    assert normalize_search_query(r"\mathbb{Q}") == "set_rational"
    assert normalize_search_query("ℚ") == "set_rational"
    assert normalize_search_query("rational numbers") == "set_rational"
    assert normalize_search_query("rationals") == "set_rational"
    assert normalize_search_query(r"\mathbb{R}") == "set_real"
    assert normalize_search_query("ℝ") == "set_real"
    assert normalize_search_query("real numbers") == "set_real"
    assert normalize_search_query("reals") == "set_real"
    assert normalize_search_query(r"\mathbb{Z}") == "set_integer"
    assert normalize_search_query("ℤ") == "set_integer"
    assert normalize_search_query("integer numbers") == "set_integer"
    assert normalize_search_query("integers") == "set_integer"
    assert normalize_search_query(r"\mathbb{C}") == "set_complex"
    assert normalize_search_query("ℂ") == "set_complex"
    assert normalize_search_query("complex numbers") == "set_complex"
    assert normalize_search_query("complexes") == "set_complex"


@pytest.mark.parametrize(
    ("latex", "rendered", "ascii", "expected"),
    [
        (r"\rightarrow", "→", "->", "math_to"),
        (r"\leftarrow", "←", None, "math_from"),
        (r"\leftrightarrow", "↔", "<->", "math_iff"),
        (r"\Rightarrow", "⇒", "=>", "math_implies"),
        (r"\mapsto", "↦", None, "math_mapsto"),
        (r"\in", "∈", None, "math_in"),
        (r"\times", "×", None, "math_times"),
        (r"\propto", "∝", None, "math_propto"),
    ],
)
def test_low_information_math_operators_use_non_prose_lexemes(
    latex: str,
    rendered: str,
    ascii: str | None,
    expected: str,
) -> None:
    assert normalize_search_text(latex) == expected
    assert normalize_search_query(rendered) == expected
    if ascii is not None:
        assert normalize_search_query(ascii) == expected


def test_shared_latex_cleanup_preserves_semantic_arrow_commands() -> None:
    assert normalize_search_text(r"x \rightarrow y") == "x math_to y"
    assert normalize_search_text(r"x \leftarrow y") == "x math_from y"
    assert normalize_search_text(r"x \leftrightarrow y") == "x math_iff y"


def test_extended_semantic_commands_match_rendered_forms() -> None:
    assert normalize_search_text(r"\varnothing") == "emptyset"
    assert normalize_search_query("∅") == "emptyset"
    assert normalize_search_text(r"\wedge \vee \lnot") == (
        "logic_and logic_or logic_not"
    )
    assert normalize_search_query("∧ ∨ ¬") == "logic_and logic_or logic_not"


def test_literal_strict_comparisons_are_retained() -> None:
    assert normalize_search_text("x < y > z") == "x lt y gt z"


def test_plain_prose_does_not_collide_with_namespaced_math_operators() -> None:
    assert normalize_search_query("from x to y in the proof") == (
        "from x to y in the proof"
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (r'"\alpha \leq beta" OR \mathbb{R} -\gamma', "alpha le beta set_real gamma"),
        ("“groups over ℝ” or x <= y", "groups over set_real x le y"),
        ('alpha-beta, !(gamma); "delta"', "alpha beta gamma delta"),
        ("operator theory", "operator theory"),
        ("!!!", ""),
        ("", ""),
    ],
)
def test_bm25_query_emits_plain_optional_math_terms(
    query: str,
    expected: str,
) -> None:
    assert normalize_bm25_query(query) == expected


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
        == '"alpha le beta" OR set_real -gamma'
    )
    assert normalize_websearch_query(r'-"real numbers"') == '-"set_real"'
    assert normalize_websearch_query(r"\alpha OR \beta") == "alpha OR beta"


def test_websearch_query_drops_empty_segments() -> None:
    assert normalize_websearch_query("") == ""
    assert normalize_websearch_query("!?.") == ""
    assert normalize_websearch_query("OR alpha OR OR") == "alpha"


def test_websearch_query_canonicalizes_set_terms() -> None:
    assert normalize_websearch_query("real numbers") == "set_real"
    assert normalize_websearch_query(r"\mathbb{R}") == "set_real"
    assert normalize_websearch_query("ℝ") == "set_real"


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

        assert {canonical_term, f"set_{canonical_term}"}.issubset(tokens)
        assert original_plural not in tokens


def test_statement_names_and_numbering_are_preserved() -> None:
    tokens = _tokens(normalize_search_text("Theorem 4.5. Let X be compact."))

    assert "theorem" in tokens
    assert {"4", "5"}.issubset(tokens)


def test_labels_and_references_keep_searchable_tokens() -> None:
    tokens = _tokens(normalize_search_text(r"\label{thm:main} see \ref{lem:aux}"))

    assert {"label", "thm", "main", "ref", "lem", "aux"}.issubset(tokens)


def test_search_reference_vocabulary_tracks_one_argument_scanner_commands() -> None:
    tokens = _tokens(
        normalize_search_text(
            r"\cpageref{page:key} \nameref{name:key} \crefrange{first}{last}"
        )
    )

    assert {"cpageref", "page", "key", "nameref", "name"}.issubset(tokens)
    assert {"first", "last"}.issubset(tokens)
    assert "crefrange" not in tokens
