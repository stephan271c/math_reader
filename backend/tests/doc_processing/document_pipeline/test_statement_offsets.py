import unittest

from doc_processing.document_pipeline.statement_offsets import (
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
        assert span is not None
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


if __name__ == "__main__":
    unittest.main()
