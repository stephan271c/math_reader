from __future__ import annotations

import pytest

from doc_processing.markdown.parsing import split_markdown_sentences


class TestSplitMarkdownSentences:
    def test_empty_string(self) -> None:
        assert split_markdown_sentences("") == []

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                "For every $n > 0$ the sequence converges.",
                [
                    (
                        "For every $n > 0$ the sequence converges.",
                        0,
                        len("For every $n > 0$ the sequence converges."),
                        0,
                    )
                ],
                id="single-period-sentence",
            ),
            pytest.param(
                "First sentence. Second sentence.",
                [
                    ("First sentence.", 0, 15, 0),
                    ("Second sentence.", 16, 32, 1),
                ],
                id="two-period-sentences-same-paragraph",
            ),
            pytest.param(
                "Paragraph one.\n\nParagraph two.",
                [
                    ("Paragraph one.", 0, 14, 0),
                    ("Paragraph two.", 16, 30, 1),
                ],
                id="blank-line-paragraph-boundary",
            ),
            pytest.param(
                "A. B. C.\n\nD! E?",
                [
                    ("A.", 0, 2, 0),
                    ("B.", 3, 5, 1),
                    ("C.", 6, 8, 2),
                    ("D!", 10, 12, 3),
                    ("E?", 13, 15, 4),
                ],
                id="multiple-paragraph-punctuation",
            ),
            pytest.param(
                "Is it? Yes! Absolutely.",
                [
                    ("Is it?", 0, 6, 0),
                    ("Yes!", 7, 11, 1),
                    ("Absolutely.", 12, 23, 2),
                ],
                id="question-exclamation-period",
            ),
        ],
    )
    def test_split_markdown_sentences_splits_basic_boundaries(
        self,
        text: str,
        expected: list[tuple[str, int, int, int]],
    ) -> None:
        spans = split_markdown_sentences(text)
        assert [
            (span.text, span.start, span.end, span.sentence_index) for span in spans
        ] == expected

    def test_fenced_code_not_split(self) -> None:
        text = "Before.\n\n```python\nprint('hello. world.')\n```\n\nAfter."
        spans = split_markdown_sentences(text)
        texts = [s.text for s in spans]
        assert "Before." in texts
        assert "After." in texts
        code_spans = [s for s in spans if "print" in s.text]
        assert len(code_spans) == 1

    def test_display_math_not_split(self) -> None:
        text = "Before.\n\n$$\nx = 1. y = 2.\n$$\n\nAfter."
        spans = split_markdown_sentences(text)
        texts = [s.text for s in spans]
        assert "Before." in texts
        assert "After." in texts
        math_spans = [s for s in spans if "x = 1" in s.text]
        assert len(math_spans) == 1

    def test_offsets_match_text(self) -> None:
        text = "Hello world. Goodbye world."
        spans = split_markdown_sentences(text)
        for span in spans:
            assert text[span.start : span.end] == span.text

    def test_closing_quote_stays_with_previous_sentence(self) -> None:
        text = '"First result." Second result.'
        spans = split_markdown_sentences(text)
        assert [span.text for span in spans] == ['"First result."', "Second result."]

    def test_closing_bracket_stays_with_previous_sentence(self) -> None:
        text = "(See Lemma 1.) Next result."
        spans = split_markdown_sentences(text)
        assert [span.text for span in spans] == ["(See Lemma 1.)", "Next result."]
