import unittest

from doc_processing.extraction.statement_offsets import (
    find_text_span_match,
    find_statement_span,
    find_statement_start_offset,
)


class StatementOffsetsTests(unittest.TestCase):
    def test_find_statement_start_offset_matches_whitespace_variation(self) -> None:
        markdown = "Header\n\nIf f is smooth,\nthen f vanishes at 0.\n\nFooter"
        statement = "If f is smooth, then"
        start = find_statement_start_offset(markdown, statement)
        self.assertIsNotNone(start)
        self.assertEqual(markdown[start : start + 2], "If")

        span = find_statement_span(markdown, statement)
        self.assertEqual(span, (8, 28))
        self.assertEqual(markdown[span[0] : span[1]], "If f is smooth,\nthen")

    def test_find_statement_start_offset_matches_case_insensitively(self) -> None:
        markdown = "Header\n\nIF F IS SMOOTH, THEN f vanishes at 0.\n\nFooter"
        statement = "If f is smooth, then"
        start = find_statement_start_offset(markdown, statement)
        self.assertIsNotNone(start)
        self.assertEqual(markdown[start : start + 2], "IF")

    def test_find_statement_start_offset_returns_none_for_blank_statement(self) -> None:
        self.assertIsNone(find_statement_start_offset("content", "   "))

    def test_find_statement_start_offset_honors_start_at(self) -> None:
        markdown = "Header\n\nRepeat statement.\n\nMiddle\n\nRepeat statement.\n"
        statement = "Repeat statement."
        first = find_statement_start_offset(markdown, statement)
        self.assertIsNotNone(first)

        second = find_statement_start_offset(markdown, statement, start_at=first + 1)
        self.assertIsNotNone(second)
        self.assertGreater(second, first)

    def test_find_text_span_match_marks_direct_match_as_not_prefix(self) -> None:
        match = find_text_span_match(
            "Header\nExact statement.\nFooter", "Exact statement."
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.span, (7, 23))
        self.assertEqual(match.strategy, "direct")
        self.assertFalse(match.is_prefix_fallback)

    def test_find_text_span_match_marks_compact_match_as_not_prefix(self) -> None:
        match = find_text_span_match(
            "Header\nIf f is smooth,\nthen f vanishes.\nFooter",
            "If f is smooth, then f vanishes.",
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.strategy, "compact_whitespace")
        self.assertFalse(match.is_prefix_fallback)

    def test_find_text_span_match_marks_word_prefix_fallback(self) -> None:
        statement_words = [f"word{idx}" for idx in range(1, 31)]
        markdown_words = [
            *statement_words[:24],
            "different25",
            *statement_words[25:],
        ]

        match = find_text_span_match(
            " ".join(markdown_words), " ".join(statement_words)
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.strategy, "word_prefix_24")
        self.assertTrue(match.is_prefix_fallback)

    def test_find_text_span_match_marks_character_prefix_fallback(self) -> None:
        statement = f"{'a' * 70} suffix"
        markdown = f"{'a' * 60} different"

        match = find_text_span_match(markdown, statement)

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.strategy, "char_prefix_60")
        self.assertTrue(match.is_prefix_fallback)


if __name__ == "__main__":
    unittest.main()
