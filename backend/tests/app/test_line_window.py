from __future__ import annotations

import pytest

from app.line_window import MAX_LINE_WINDOW_TOTAL_CHARS, render_line_window


def test_line_window_preserves_blank_and_final_lines() -> None:
    window = render_line_window(["Alpha", "", "Omega"], offset=2, limit=2)

    assert window.text == "00002 | \n00003 | Omega"
    assert window.canonical_text == "\nOmega"
    assert window.end_line == 3
    assert window.has_more is False
    assert window.next_offset is None
    assert window.truncated_by is None


def test_line_window_reports_line_and_total_character_limits() -> None:
    line_limited = render_line_window(["A", "B", "C"], offset=1, limit=2)
    assert line_limited.text == "00001 | A\n00002 | B"
    assert line_limited.canonical_text == "A\nB"
    assert line_limited.next_offset == 3
    assert line_limited.truncated_by == "line_limit"

    char_limited = render_line_window(["x" * 2_000] * 30, offset=1, limit=30)
    assert len(char_limited.text) <= MAX_LINE_WINDOW_TOTAL_CHARS
    assert char_limited.next_offset == 25
    assert char_limited.truncated_by == "total_chars"


@pytest.mark.parametrize("following_line", [False, True])
def test_line_window_visibly_consumes_one_overlong_source_line(
    following_line: bool,
) -> None:
    lines = ["x" * (MAX_LINE_WINDOW_TOTAL_CHARS + 1)]
    if following_line:
        lines.append("Beta")

    window = render_line_window(lines, offset=1, limit=2)

    assert len(window.text) <= MAX_LINE_WINDOW_TOTAL_CHARS
    assert window.text.endswith("[line truncated to fit total character limit]")
    assert window.canonical_text
    assert set(window.canonical_text) == {"x"}
    assert not window.canonical_text.startswith("00001 | ")
    assert "truncated" not in window.canonical_text
    assert window.end_line == 1
    assert window.next_offset == (2 if following_line else None)
    assert window.truncated_by == "total_chars"
