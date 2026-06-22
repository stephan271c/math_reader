from __future__ import annotations

from doc_processing.markdown.parsing import split_markdown_sentences


class TestSplitMarkdownSentences:
    def test_empty_string(self) -> None:
        assert split_markdown_sentences("") == []

    def test_single_sentence(self) -> None:
        text = "For every $n > 0$ the sequence converges."
        spans = split_markdown_sentences(text)
        assert len(spans) == 1
        assert spans[0].text == text.strip()
        assert spans[0].sentence_index == 0
        assert spans[0].start == 0
        assert spans[0].end == len(text)

    def test_two_sentences_same_paragraph(self) -> None:
        text = "First sentence. Second sentence."
        spans = split_markdown_sentences(text)
        assert len(spans) == 2
        assert spans[0].text == "First sentence."
        assert spans[1].text == "Second sentence."
        assert spans[0].sentence_index == 0
        assert spans[1].sentence_index == 1

    def test_blank_line_boundary(self) -> None:
        text = "Paragraph one.\n\nParagraph two."
        spans = split_markdown_sentences(text)
        assert len(spans) == 2
        assert spans[0].text == "Paragraph one."
        assert spans[1].text == "Paragraph two."

    def test_multiple_sentences_and_paragraphs(self) -> None:
        text = "A. B. C.\n\nD! E?"
        spans = split_markdown_sentences(text)
        assert [
            (span.text, span.start, span.end, span.sentence_index) for span in spans
        ] == [
            ("A.", 0, 2, 0),
            ("B.", 3, 5, 1),
            ("C.", 6, 8, 2),
            ("D!", 10, 12, 3),
            ("E?", 13, 15, 4),
        ]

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

    def test_sentence_indices_sequential(self) -> None:
        text = "A. B. C.\n\nD. E."
        spans = split_markdown_sentences(text)
        for i, span in enumerate(spans):
            assert span.sentence_index == i

    def test_question_and_exclamation(self) -> None:
        text = "Is it? Yes! Absolutely."
        spans = split_markdown_sentences(text)
        assert len(spans) == 3

    def test_closing_quote_stays_with_previous_sentence(self) -> None:
        text = '"First result." Second result.'
        spans = split_markdown_sentences(text)
        assert [span.text for span in spans] == ['"First result."', "Second result."]

    def test_closing_bracket_stays_with_previous_sentence(self) -> None:
        text = "(See Lemma 1.) Next result."
        spans = split_markdown_sentences(text)
        assert [span.text for span in spans] == ["(See Lemma 1.)", "Next result."]
