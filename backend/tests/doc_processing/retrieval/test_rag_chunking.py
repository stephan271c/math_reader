import unittest

import pymupdf

from doc_processing.layout.pdf_line_index import build_pdf_line_index
from doc_processing.retrieval.rag_chunking import build_rag_chunks


class RagChunkingTests(unittest.TestCase):
    def _build_pdf(self, pages: list[list[str]]) -> tuple[bytes, dict]:
        document = pymupdf.open()
        for page_lines in pages:
            page = document.new_page(width=900, height=400)
            y = 72.0
            for line in page_lines:
                page.insert_text((48, y), line, fontsize=12)
                y += 18.0
        pdf_bytes = document.tobytes()
        document.close()

        line_index = build_pdf_line_index(pdf_bytes)
        self.assertIsNotNone(line_index)
        assert line_index is not None
        return pdf_bytes, line_index

    def _assert_atomic(self, chunks: list[dict], start: int, end: int) -> None:
        for chunk in chunks:
            chunk_start = chunk["source_offsets"]["start"]
            chunk_end = chunk["source_offsets"]["end"]
            overlaps = chunk_start < end and chunk_end > start
            if overlaps:
                self.assertLessEqual(chunk_start, start)
                self.assertGreaterEqual(chunk_end, end)

    def test_build_rag_chunks_keeps_statement_atomic(self) -> None:
        statement = (
            "Theorem 2.1. Suppose alpha beta gamma delta epsilon zeta eta theta iota "
            "kappa lambda mu nu xi omicron pi rho sigma tau."
        )
        pdf_bytes, line_index = self._build_pdf(
            [
                [],
                [],
                [
                    "Section 1",
                    "Intro paragraph with enough text to force recursive splitting near the next header.",
                    "Section 2",
                    statement,
                    "Tail paragraph with additional narrative after the theorem statement.",
                ],
            ]
        )
        statement_line = next(
            line for line in line_index["lines"] if line["text"] == statement
        )
        markdown = "\n".join(
            [
                "# Section 1",
                "",
                "Intro paragraph with enough text to force recursive splitting near the next header.",
                "",
                "## Section 2",
                "",
                statement,
                "",
                "Tail paragraph with additional narrative after the theorem statement.",
                "",
                "## Section 3",
                "",
                "Closing paragraph for the final section.",
                "",
            ]
        )
        start = markdown.index(statement)
        resolved = {
            "statements": [
                {
                    "index": 7,
                    "statement": statement,
                    "document_offsets": {"start": start, "end": start + len(statement)},
                    "highlight_regions": [],
                }
            ]
        }
        ocr_blocks = {
            "pages": [
                [],
                [],
                [
                    {
                        "index": 4,
                        "content": statement,
                        "bbox_2d": statement_line["bbox_2d"],
                    }
                ],
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            document_id="doc-1",
            ocr_blocks=ocr_blocks,
            source_pdf=pdf_bytes,
            max_chars=120,
            min_chunk_chars=40,
        )

        self.assertGreater(len(chunks), 1)
        self._assert_atomic(chunks, start, start + len(statement))
        self.assertEqual(
            sum(1 for chunk in chunks if 7 in chunk["statement_indices"]), 1
        )
        statement_chunk = next(
            chunk for chunk in chunks if 7 in chunk["statement_indices"]
        )
        self.assertEqual(
            statement_chunk["bbox_regions"],
            [
                {
                    "page_index": 2,
                    "block_index": 4,
                    "global_block_index": 0,
                    "bbox_2d": statement_line["bbox_2d"],
                    "polygon": None,
                    "text_excerpt": statement[:220],
                }
            ],
        )
        self.assertEqual(
            statement_chunk["line_regions"],
            [
                {
                    "page_index": statement_line["page_index"],
                    "block_index": statement_line["block_index"],
                    "line_index": statement_line["line_index"],
                    "global_line_index": statement_line["global_line_index"],
                    "bbox_2d": statement_line["bbox_2d"],
                    "polygon": statement_line["polygon"],
                    "text_excerpt": statement[:220],
                    "match_mode": "direct",
                    "geometry_relation": "contained",
                }
            ],
        )
        self.assertEqual(
            statement_chunk["metadata_json"]["bbox_regions"],
            statement_chunk["bbox_regions"],
        )
        self.assertEqual(
            statement_chunk["metadata_json"]["line_regions"],
            statement_chunk["line_regions"],
        )

    def test_build_rag_chunks_keeps_inline_and_display_math_atomic(self) -> None:
        inline_math = "$a_1 + a_2 + a_3 = b$"
        display_math = "$$\nE = mc^2 + \\int_0^1 x^2 \\, dx\n$$"
        markdown = "\n".join(
            [
                "# Notes",
                "",
                "Opening paragraph that is intentionally a bit longer so splitting has work to do.",
                "",
                f"A sentence with inline math {inline_math} placed near likely chunk boundaries.",
                "",
                "Another paragraph before the display equation.",
                "",
                display_math,
                "",
                "Final paragraph after the equation to ensure there are multiple chunks.",
                "",
            ]
        )

        chunks = build_rag_chunks(
            markdown, {"statements": []}, max_chars=110, min_chunk_chars=30
        )

        self.assertGreater(len(chunks), 1)
        self._assert_atomic(
            chunks,
            markdown.index(inline_math),
            markdown.index(inline_math) + len(inline_math),
        )
        self._assert_atomic(
            chunks,
            markdown.index(display_math),
            markdown.index(display_math) + len(display_math),
        )

    def test_build_rag_chunks_marks_oversized_atomic_statement_and_math(self) -> None:
        statement = (
            "Theorem. "
            "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
            "nu xi omicron pi rho sigma tau upsilon phi chi psi omega."
        )
        display_math = (
            "$$\na_1 + a_2 + a_3 + a_4 + a_5 + a_6 + a_7 + a_8 + a_9 + a_10 = b\n$$"
        )
        markdown = f"{statement}\n\n{display_math}"
        resolved = {
            "statements": [
                {
                    "index": 42,
                    "statement": statement,
                    "document_offsets": {"start": 0, "end": len(statement)},
                    "highlight_regions": [],
                }
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            max_chars=40,
            min_chunk_chars=0,
        )

        statement_chunk = next(
            chunk for chunk in chunks if 42 in chunk["statement_indices"]
        )
        self.assertTrue(statement_chunk["oversized"])
        self.assertEqual(statement_chunk["text"], statement)
        self.assertEqual(statement_chunk["metadata_json"]["oversized"], True)

        math_chunk = next(
            chunk for chunk in chunks if "display_math" in chunk["math_spans"]
        )
        self.assertTrue(math_chunk["oversized"])
        self.assertEqual(math_chunk["text"], display_math)
        self.assertEqual(math_chunk["metadata_json"]["math_spans"], ["display_math"])

    def test_build_rag_chunks_prefers_heading_boundaries_before_lower_level_splits(
        self,
    ) -> None:
        markdown = "\n".join(
            [
                "# First",
                "",
                "Paragraph one carries enough text to make the first section non-trivial for splitting.",
                "",
                "## Second",
                "",
                "Paragraph two also carries enough text to make the recursive split choose a section break.",
                "",
                "## Third",
                "",
                "Paragraph three closes the document.",
                "",
            ]
        )

        chunks = build_rag_chunks(
            markdown, {"statements": []}, max_chars=105, min_chunk_chars=0
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any(chunk["text"].startswith("## Second") for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
