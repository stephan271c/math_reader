import pytest

from app.external_sources.wikipedia import (
    WikipediaHandleError,
    WikipediaZimError,
    _analyze_wikipedia_math,
    _bounded_window,
    wikipedia_math_is_complete,
)


@pytest.mark.parametrize(
    "atom",
    [
        "$abcdefghij$",
        "$$abcdefghij$$",
        r"\(abcdefghij\)",
        r"\[abcdefghij\]",
        "<math><mi>abcdefghij</mi></math>",
    ],
)
def test_bounded_window_never_splits_supported_math(atom: str) -> None:
    text = atom + " trailing words"

    content, offset = _bounded_window(text, offset=0, max_chars=5, hard_max_chars=100)

    assert content == atom
    assert offset == len(atom)
    assert wikipedia_math_is_complete(content)


@pytest.mark.parametrize(
    ("text", "expected_spans", "expected_complete"),
    [
        ("ordinary text", (), True),
        ("$x$", ((0, 3),), True),
        ("$$x$$", ((0, 5),), True),
        (r"\(x\) and \[y\]", ((0, 5), (10, 15)), True),
        ("$a$$$b$$", ((0, 3), (3, 8)), True),
        (r"\$escaped\$ and $x$", ((16, 19),), True),
        ('<MATH display="block"><mi>x</mi></MATH>', ((0, 39),), True),
        ("<mathematics>not math</mathematics>", (), True),
    ],
)
def test_math_analysis_owns_protected_spans_and_completeness(
    text: str,
    expected_spans: tuple[tuple[int, int], ...],
    expected_complete: bool,
) -> None:
    analysis = _analyze_wikipedia_math(text)

    assert analysis.protected_spans == expected_spans
    assert analysis.is_complete is expected_complete
    assert wikipedia_math_is_complete(text) is expected_complete


@pytest.mark.parametrize(
    "text",
    [
        "orphan </math> then $x$",
        r"orphan \) then $x$",
        r"orphan \] then $x$",
        "<math>unclosed then $x$",
        r"\(unclosed then $x$",
        r"\[unclosed then $x$",
        "$unclosed",
        "$$unclosed",
    ],
)
def test_math_analysis_reports_malformed_input(text: str) -> None:
    assert wikipedia_math_is_complete(text) is False


def test_bounded_window_prefers_paragraph_and_continues_exactly() -> None:
    text = "First paragraph.\n\nSecond paragraph has more words."

    chunks: list[str] = []
    offset = 0
    while offset < len(text):
        chunk, offset = _bounded_window(
            text, offset=offset, max_chars=25, hard_max_chars=100
        )
        chunks.append(chunk)

    assert chunks[0] == "First paragraph.\n\n"
    assert "".join(chunks) == text


def test_bounded_window_rejects_math_over_hard_cap() -> None:
    with pytest.raises(WikipediaZimError, match="hard window"):
        _bounded_window(
            "$" + "x" * 100 + "$",
            offset=0,
            max_chars=5,
            hard_max_chars=20,
        )


def test_bounded_window_rejects_offset_inside_math() -> None:
    with pytest.raises(WikipediaHandleError, match="inside mathematical"):
        _bounded_window(
            "$long-expression$ tail", offset=2, max_chars=5, hard_max_chars=30
        )
