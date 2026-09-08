from __future__ import annotations

import pytest

from doc_processing.matching.text_spans import (
    find_strict_full_text_span,
    find_strict_full_text_span_match,
)


def test_strict_full_text_span_matches_exact_content() -> None:
    markdown = "Header\nExact statement.\nFooter"

    match = find_strict_full_text_span_match(markdown, "Exact statement.")

    assert match is not None
    assert match.span == (7, 23)
    assert match.strategy == "direct"


@pytest.mark.parametrize(
    ("markdown", "expected_span"),
    [
        pytest.param("(alpha beta)", (1, 11), id="paren-wrapper"),
        pytest.param("`alpha beta`", (1, 11), id="backtick-wrapper"),
        pytest.param("alpha beta.", (0, 10), id="trailing-punctuation"),
    ],
)
def test_strict_full_text_span_matches_direct_content_at_non_token_boundaries(
    markdown: str,
    expected_span: tuple[int, int],
) -> None:
    match = find_strict_full_text_span_match(markdown, "alpha beta")

    assert match is not None
    assert match.span == expected_span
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


def test_strict_full_text_span_reports_case_insensitive_direct_strategy() -> None:
    markdown = "Header\nIF F IS SMOOTH, THEN F VANISHES.\nFooter"

    match = find_strict_full_text_span_match(
        markdown,
        "If f is smooth, then f vanishes.",
    )

    assert match is not None
    assert match.span == (7, 39)
    assert markdown[match.span[0] : match.span[1]] == (
        "IF F IS SMOOTH, THEN F VANISHES."
    )
    assert match.strategy == "case_insensitive_direct"


@pytest.mark.parametrize(
    "windowed",
    [
        pytest.param(False, id="global-word-prefix-only"),
        pytest.param(True, id="windowed-word-prefix-only"),
    ],
)
def test_strict_full_text_span_rejects_word_prefix_candidate(
    windowed: bool,
) -> None:
    statement_words = [f"word{idx}" for idx in range(1, 31)]
    markdown = " ".join(statement_words[:24])
    end_at = len(markdown) if windowed else None

    assert (
        find_strict_full_text_span(
            markdown,
            " ".join(statement_words),
            start_at=0,
            end_at=end_at,
        )
        is None
    )


@pytest.mark.parametrize(
    ("markdown", "text", "start_at", "end_at"),
    [
        pytest.param(
            "xalpha beta",
            "alpha beta",
            1,
            11,
            id="direct-left-edge-inside-token",
        ),
        pytest.param(
            "xALPHA BETAy",
            "alpha beta",
            1,
            11,
            id="case-insensitive-both-edges-inside-token",
        ),
        pytest.param(
            "xalpha\n betaY",
            "alpha beta",
            1,
            12,
            id="compact-whitespace-right-edge-inside-token",
        ),
        pytest.param(
            "xalpha betamaxz",
            "alpha beta",
            1,
            14,
            id="direct-embedded-token-inside-window",
        ),
    ],
)
def test_strict_full_text_span_in_window_requires_real_token_boundaries(
    markdown: str,
    text: str,
    start_at: int,
    end_at: int,
) -> None:
    match = find_strict_full_text_span_match(
        markdown,
        text,
        start_at=start_at,
        end_at=end_at,
    )

    assert match is None


def test_strict_full_text_span_in_window_accepts_real_text_boundaries() -> None:
    assert find_strict_full_text_span(
        "x alpha beta y",
        "alpha beta",
        start_at=2,
        end_at=12,
    ) == (2, 12)


def test_strict_full_text_span_rejects_embedded_token_direct_match() -> None:
    assert find_strict_full_text_span("alpha betamax", "alpha beta") is None


def test_strict_full_text_span_rejects_embedded_token_normalized_match() -> None:
    assert find_strict_full_text_span("alpha\nbetamax", "alpha beta") is None


def test_strict_full_text_span_returns_none_for_blank_text() -> None:
    assert find_strict_full_text_span("content", "   ") is None


@pytest.mark.parametrize(
    ("markdown", "query", "start", "end", "expected"),
    [
        ("İ filler TARGET.", "target.", 9, 16, (9, 16)),
        ("prefix İ suffix", "i\u0307", 7, 8, (7, 8)),
        ("prefix i\u0307 suffix", "İ", 7, 9, (7, 9)),
        ("x ALPHA\nBETA. y", "alpha beta.", 2, 13, (2, 13)),
        ("x ALPHA\nBETA. y", "alpha beta.", 2, 12, None),
        ("x A.B\n(C) y", "a.b (c)", 2, 9, (2, 9)),
    ],
)
def test_prepared_search_preserves_raw_unicode_and_bounded_offsets(
    markdown, query, start, end, expected
) -> None:
    from doc_processing.matching.text_spans import PreparedStrictTextSearch

    prepared = PreparedStrictTextSearch(markdown)
    for _ in range(3):
        assert prepared.find_span(query, start_at=start, end_at=end) == expected
        assert (
            find_strict_full_text_span(markdown, query, start_at=start, end_at=end)
            == expected
        )


def test_prepared_case_search_lowers_document_only_once() -> None:
    from doc_processing.matching.text_spans import PreparedStrictTextSearch

    class CountedText(str):
        calls = 0

        def lower(self):
            self.calls += 1
            return super().lower()

    markdown = CountedText("Alpha Beta. " * 20)
    prepared = PreparedStrictTextSearch(markdown)
    for start in range(0, len(markdown), 12):
        assert prepared.find_span("alpha beta.", start_at=start, end_at=start + 11) == (
            start,
            start + 11,
        )
    assert markdown.calls == 1
