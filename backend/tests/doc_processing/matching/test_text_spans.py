from __future__ import annotations

from doc_processing.matching.text_spans import (
    find_strict_full_text_span,
    find_strict_full_text_span_in_window,
    find_strict_full_text_span_match,
)


def test_strict_full_text_span_matches_exact_content() -> None:
    markdown = "Header\nExact statement.\nFooter"

    match = find_strict_full_text_span_match(markdown, "Exact statement.")

    assert match is not None
    assert match.span == (7, 23)
    assert match.strategy == "direct"


def test_strict_full_text_span_matches_direct_content_inside_punctuation() -> None:
    match = find_strict_full_text_span_match("(alpha beta)", "alpha beta")

    assert match is not None
    assert match.span == (1, 11)
    assert match.strategy == "direct"


def test_strict_full_text_span_matches_direct_content_inside_backticks() -> None:
    match = find_strict_full_text_span_match("`alpha beta`", "alpha beta")

    assert match is not None
    assert match.span == (1, 11)
    assert match.strategy == "direct"


def test_strict_full_text_span_matches_direct_content_before_punctuation() -> None:
    match = find_strict_full_text_span_match("alpha beta.", "alpha beta")

    assert match is not None
    assert match.span == (0, 10)
    assert match.strategy == "direct"


def test_strict_full_text_span_matches_case_insensitive_whitespace_content() -> None:
    markdown = "Header\nIf f is smooth,\nthen f vanishes.\nFooter"

    match = find_strict_full_text_span_match(
        markdown,
        "IF F IS SMOOTH, THEN F VANISHES.",
    )

    assert match is not None
    assert match.span == (7, 39)
    assert match.strategy == "compact_whitespace"


def test_strict_full_text_span_rejects_word_prefix_candidate() -> None:
    statement_words = [f"word{idx}" for idx in range(1, 31)]
    markdown = " ".join(statement_words[:24])

    assert find_strict_full_text_span(markdown, " ".join(statement_words)) is None


def test_strict_full_text_span_rejects_character_prefix_candidate() -> None:
    markdown = f"{'a' * 60} different"

    assert find_strict_full_text_span(markdown, f"{'a' * 70} suffix") is None


def test_strict_full_text_span_in_window_rejects_partial_prefix_match() -> None:
    statement_words = [f"word{idx}" for idx in range(1, 31)]
    markdown = " ".join(statement_words[:24])

    assert (
        find_strict_full_text_span_in_window(
            markdown,
            " ".join(statement_words),
            start_at=0,
            end_at=len(markdown),
        )
        is None
    )


def test_strict_full_text_span_in_window_rejects_left_window_edge_boundary() -> None:
    assert (
        find_strict_full_text_span_in_window(
            "xalpha beta",
            "alpha beta",
            start_at=1,
            end_at=11,
        )
        is None
    )


def test_strict_full_text_span_in_window_rejects_case_insensitive_window_edges() -> (
    None
):
    match = find_strict_full_text_span_match(
        "xALPHA BETAy",
        "alpha beta",
        start_at=1,
        end_at=11,
    )

    assert match is None


def test_strict_full_text_span_in_window_rejects_normalized_window_edges() -> None:
    match = find_strict_full_text_span_match(
        "xalpha\n betaY",
        "alpha beta",
        start_at=1,
        end_at=12,
    )

    assert match is None


def test_strict_full_text_span_in_window_accepts_real_text_boundaries() -> None:
    assert find_strict_full_text_span_in_window(
        "x alpha beta y",
        "alpha beta",
        start_at=2,
        end_at=12,
    ) == (2, 12)


def test_strict_full_text_span_in_window_rejects_embedded_token_inside_window() -> None:
    assert (
        find_strict_full_text_span_in_window(
            "xalpha betamaxz",
            "alpha beta",
            start_at=1,
            end_at=14,
        )
        is None
    )


def test_strict_full_text_span_rejects_embedded_token_direct_match() -> None:
    assert find_strict_full_text_span("alpha betamax", "alpha beta") is None


def test_strict_full_text_span_rejects_embedded_token_normalized_match() -> None:
    assert find_strict_full_text_span("alpha\nbetamax", "alpha beta") is None


def test_strict_full_text_span_returns_none_for_blank_text() -> None:
    assert find_strict_full_text_span("content", "   ") is None
