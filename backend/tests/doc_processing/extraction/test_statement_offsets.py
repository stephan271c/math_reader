import unittest

from doc_processing.extraction.statement_offsets import (
    enumerate_statement_recovery_span_matches,
    find_statement_recovery_span_match,
)


class StatementOffsetsTests(unittest.TestCase):
    def test_recovery_match_preserves_raw_span_through_whitespace_variation(
        self,
    ) -> None:
        markdown = "Header\n\nIf f is smooth,\nthen f vanishes at 0.\n\nFooter"
        statement = "If f is smooth, then"
        match = find_statement_recovery_span_match(markdown, statement)

        assert match is not None
        span = match.span
        self.assertEqual(span, (8, 28))
        self.assertEqual(markdown[span[0] : span[0] + 2], "If")
        self.assertEqual(markdown[span[0] : span[1]], "If f is smooth,\nthen")

    def test_recovery_match_preserves_case_insensitive_raw_span(self) -> None:
        markdown = "Header\n\nIF F IS SMOOTH, THEN f vanishes at 0.\n\nFooter"
        statement = "If f is smooth, then"
        match = find_statement_recovery_span_match(markdown, statement)

        assert match is not None
        span = match.span
        self.assertEqual(markdown[span[0] : span[0] + 2], "IF")

    def test_recovery_match_returns_none_for_blank_text(self) -> None:
        self.assertIsNone(find_statement_recovery_span_match("content", "   "))

    def test_recovery_match_honors_start_at(self) -> None:
        markdown = "Header\n\nRepeat statement.\n\nMiddle\n\nRepeat statement.\n"
        statement = "Repeat statement."
        first = find_statement_recovery_span_match(markdown, statement)
        assert first is not None

        second = find_statement_recovery_span_match(
            markdown,
            statement,
            start_at=first.span[0] + 1,
        )
        assert second is not None
        self.assertGreater(second.span[0], first.span[0])

    def test_recovery_match_prefers_raw_exact_over_earlier_case_match(self) -> None:
        markdown = "THEOREM alpha.\nTheorem alpha."

        match = find_statement_recovery_span_match(markdown, "Theorem alpha.")

        assert match is not None
        self.assertEqual(match.strategy, "direct")
        self.assertEqual(match.span, (15, len(markdown)))

    def test_find_statement_recovery_span_match_marks_direct_match_as_not_prefix(
        self,
    ) -> None:
        match = find_statement_recovery_span_match(
            "Header\nExact statement.\nFooter", "Exact statement."
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.span, (7, 23))
        self.assertEqual(match.strategy, "direct")
        self.assertFalse(match.is_prefix_fallback)

    def test_find_statement_recovery_span_match_marks_compact_match_as_not_prefix(
        self,
    ) -> None:
        match = find_statement_recovery_span_match(
            "Header\nIf f is smooth,\nthen f vanishes.\nFooter",
            "If f is smooth, then f vanishes.",
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.strategy, "compact_whitespace")
        self.assertFalse(match.is_prefix_fallback)

    def test_find_statement_recovery_span_match_marks_word_prefix_fallback(
        self,
    ) -> None:
        statement_words = [f"word{idx}" for idx in range(1, 31)]
        markdown_words = [
            *statement_words[:24],
            "different25",
            *statement_words[25:],
        ]

        match = find_statement_recovery_span_match(
            " ".join(markdown_words), " ".join(statement_words)
        )

        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.strategy, "word_prefix_24")
        self.assertTrue(match.is_prefix_fallback)

    def test_find_statement_recovery_span_match_marks_character_prefix_fallback(
        self,
    ) -> None:
        statement = f"{'a' * 70} suffix"
        markdown = f"{'a' * 60} different"

        match = find_statement_recovery_span_match(markdown, statement)

        self.assertIsNone(match)

    def test_recovery_enumerator_matches_inside_bounds(
        self,
    ) -> None:
        markdown = "Before. Target statement. After."

        matches = enumerate_statement_recovery_span_matches(
            markdown,
            "Target statement.",
            start_at=markdown.index("Target"),
            end_at=markdown.index(" After"),
        )

        self.assertEqual(matches[0].span, (8, 25))

    def test_recovery_enumerator_ignores_match_before_start(
        self,
    ) -> None:
        markdown = "Repeat statement. Middle. Repeat statement."
        second_start = markdown.rindex("Repeat")

        matches = enumerate_statement_recovery_span_matches(
            markdown,
            "Repeat statement.",
            start_at=second_start,
            end_at=len(markdown),
        )

        self.assertEqual(matches[0].span, (second_start, len(markdown)))

    def test_recovery_enumerator_ignores_match_after_end(
        self,
    ) -> None:
        markdown = "Before. Target statement."

        matches = enumerate_statement_recovery_span_matches(
            markdown,
            "Target statement.",
            start_at=0,
            end_at=markdown.index("Target"),
        )

        self.assertEqual(matches, ())

    def test_recovery_enumerator_marks_prefix_at_window_edge(
        self,
    ) -> None:
        statement_words = [f"word{idx}" for idx in range(1, 31)]
        markdown = " ".join(statement_words[:24])

        matches = enumerate_statement_recovery_span_matches(
            markdown,
            " ".join(statement_words),
            start_at=0,
            end_at=len(markdown),
        )

        self.assertTrue(matches[0].is_prefix_fallback)
        self.assertEqual(matches[0].span[1], len(markdown.rstrip()))

    def test_recovery_enumerator_marks_prefix_before_window_edge(
        self,
    ) -> None:
        statement_words = [f"word{idx}" for idx in range(1, 31)]
        markdown_words = [
            *statement_words[:24],
            "different25",
            *statement_words[25:],
        ]
        markdown = " ".join(markdown_words)

        matches = enumerate_statement_recovery_span_matches(
            markdown,
            " ".join(statement_words),
            start_at=0,
            end_at=len(markdown),
        )

        expected_end = len(" ".join(statement_words[:24]))
        self.assertTrue(matches[0].is_prefix_fallback)
        self.assertEqual(matches[0].span, (0, expected_end))
        self.assertLess(matches[0].span[1], len(markdown.rstrip()))


if __name__ == "__main__":
    unittest.main()
