import math
import unittest

import pymupdf

from doc_processing.layout.bbox_index import GlmOcrTextBlock
from doc_processing.layout.document_layout import (
    build_document_layout_context,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.pdf_line_index import PdfLineIndex, build_pdf_line_index
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import build_rag_chunks, run_rag_chunking


class RagChunkingTests(unittest.TestCase):
    def _layout_context(
        self,
        markdown: str,
        *,
        ocr_blocks: list | None = None,
        source_pdf: bytes | None = None,
    ):
        if source_pdf is None:
            source_pdf, _line_index = self._build_pdf([[], []])
        return build_document_layout_context(
            document_id="doc-1",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
        )

    def _ocr_1000_bbox_from_pdf_bbox(
        self,
        line_index: PdfLineIndex,
        bbox: list[float] | PdfRect,
        *,
        page_index: int,
    ) -> list[int]:
        page = next(page for page in line_index.pages if page.page_index == page_index)
        values = bbox.to_list() if isinstance(bbox, PdfRect) else bbox
        return [
            math.floor(values[0] / page.width * 1000.0),
            math.floor(values[1] / page.height * 1000.0),
            math.ceil(values[2] / page.width * 1000.0),
            math.ceil(values[3] / page.height * 1000.0),
        ]

    def _ocr_block(
        self, *, index: int, content: str, bbox_2d: list[int]
    ) -> GlmOcrTextBlock:
        bbox = list(bbox_2d)
        return {
            "index": index,
            "label": "text",
            "native_label": "paragraph",
            "bbox_2d": bbox,
            "polygon": [
                [bbox[0], bbox[1]],
                [bbox[2], bbox[1]],
                [bbox[2], bbox[3]],
                [bbox[0], bbox[3]],
            ],
            "content": content,
        }

    def _build_pdf(self, pages: list[list[str]]) -> tuple[bytes, PdfLineIndex]:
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

    def _build_single_statement_chunks(
        self,
        statement_payload: dict,
        markdown: str,
        *,
        max_chars: int = 200,
    ) -> list[dict]:
        resolved = {"statements": [statement_payload]}
        return build_rag_chunks(
            markdown,
            resolved,
            layout_context=self._layout_context(markdown),
            max_chars=max_chars,
            min_chunk_chars=0,
        )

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
            line for line in line_index.lines if line.text == statement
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
                    "type": "Theorem",
                    "author_label": "2.1",
                    "statement": statement,
                    "markdown_start_offset": start,
                    "markdown_end_offset": start + len(statement),
                    "pdf_regions": [],
                    "references": [6],
                    "used_by": [8],
                }
            ]
        }
        ocr_blocks = [
            [],
            [],
            [
                self._ocr_block(
                    index=4,
                    content=statement,
                    bbox_2d=self._ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        statement_line.bbox_2d,
                        page_index=statement_line.page_index,
                    ),
                )
            ],
        ]
        expected_pdf_bbox = statement_line.bbox_2d.to_list()

        chunks = build_rag_chunks(
            markdown,
            resolved,
            document_id="doc-1",
            layout_context=self._layout_context(
                markdown,
                ocr_blocks=ocr_blocks,
                source_pdf=pdf_bytes,
            ),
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
        self.assertEqual(statement_chunk["statements"][0]["name"], "Theorem 2.1")
        self.assertEqual(
            statement_chunk["statements"][0]["references"],
            [6],
        )
        self.assertEqual(statement_chunk["statements"][0]["used_by"], [8])
        self.assertEqual(statement_chunk["page_indices"], [2])
        self.assertEqual(statement_chunk["page_start_index"], 2)
        self.assertEqual(statement_chunk["page_end_index"], 2)
        self.assertEqual(len(statement_chunk["pdf_regions"]), 1)
        self.assertEqual(statement_chunk["pdf_regions"][0]["page_index"], 2)
        self.assertEqual(statement_chunk["pdf_regions"][0]["page_number"], 3)
        for actual, expected in zip(
            statement_chunk["pdf_regions"][0]["bbox_2d"],
            expected_pdf_bbox,
            strict=True,
        ):
            self.assertAlmostEqual(actual, expected, delta=1.0)
        self.assertEqual(statement_chunk["pdf_regions"][0]["source"], "ocr_block")
        self.assertEqual(len(statement_chunk["line_regions"]), 1)
        self.assertEqual(
            statement_chunk["line_regions"][0]["global_line_index"],
            statement_line.global_line_index,
        )
        self.assertEqual(statement_chunk["line_regions"][0]["page_number"], 3)
        self.assertEqual(statement_chunk["line_regions"][0]["source"], "alignment")
        self.assertEqual(
            statement_chunk["line_regions"][0]["geometry_relation"], "contained"
        )

    def test_build_rag_chunks_resolves_line_regions_from_statement_highlights(
        self,
    ) -> None:
        statement = "Theorem 4.1. PDF fallback regions still align to lines."
        pdf_bytes, line_index = self._build_pdf(
            [["Opening line", statement, "Closing line"]]
        )
        statement_line = next(
            line for line in line_index.lines if line.text == statement
        )
        markdown = f"Intro text.\n\n{statement}\n\nTail text."
        start = markdown.index(statement)
        resolved = {
            "statements": [
                {
                    "index": 4,
                    "type": "Theorem",
                    "author_label": "4.1",
                    "statement": statement,
                    "markdown_start_offset": start,
                    "markdown_end_offset": start + len(statement),
                    "pdf_regions": [
                        {
                            "page_index": statement_line.page_index,
                            "bbox_2d": statement_line.bbox_2d.to_list(),
                            "coordinate_space": "pdf_page",
                        }
                    ],
                    "references": [],
                }
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            document_id="doc-1",
            layout_context=self._layout_context(markdown, source_pdf=pdf_bytes),
            max_chars=200,
            min_chunk_chars=0,
        )

        statement_chunk = next(
            chunk for chunk in chunks if 4 in chunk["statement_indices"]
        )
        self.assertEqual(len(statement_chunk["pdf_regions"]), 1)
        self.assertEqual(
            statement_chunk["pdf_regions"][0]["source"], "statement_highlight"
        )
        self.assertEqual(len(statement_chunk["line_regions"]), 1)
        self.assertEqual(
            statement_chunk["line_regions"][0]["global_line_index"],
            statement_line.global_line_index,
        )
        self.assertEqual(statement_chunk["line_regions"][0]["source"], "alignment")

    def test_build_rag_chunks_keeps_statement_and_proof_atomic(self) -> None:
        statement = "Theorem 2.1. Every compact operator has a spectral radius."
        proof = (
            "Proof. Choose approximate eigenvectors and pass to a convergent "
            "subsequence to identify the required spectral value."
        )
        markdown = "\n".join(
            [
                "# Opening",
                "",
                "Introductory text before the theorem gives the splitter room to work.",
                "",
                statement,
                "",
                proof,
                "",
                "Additional closing discussion after the proof creates another boundary.",
                "",
            ]
        )
        statement_start = markdown.index(statement)
        proof_start = markdown.index(proof)
        proof_region = {
            "page_index": 1,
            "bbox_2d": [10, 20, 30, 40],
            "coordinate_space": "pdf_page",
        }
        resolved = {
            "statements": [
                {
                    "index": 12,
                    "type": "Theorem",
                    "author_label": "2.1",
                    "labels": [{"label": "spectral radius"}],
                    "statement": statement,
                    "markdown_start_offset": statement_start,
                    "markdown_end_offset": statement_start + len(statement),
                    "pdf_regions": [
                        {
                            "page_index": 0,
                            "bbox_2d": [1, 2, 3, 4],
                            "coordinate_space": "pdf_page",
                        }
                    ],
                    "line_regions": [{"page_index": 0, "global_line_index": 4}],
                    "proof": proof,
                    "proof_markdown_start_offset": proof_start,
                    "proof_markdown_end_offset": proof_start + len(proof),
                    "proof_pdf_regions": [proof_region],
                    "proof_line_regions": [{"page_index": 1, "global_line_index": 6}],
                    "references": [2],
                    "used_by": [14],
                }
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            layout_context=self._layout_context(markdown),
            max_chars=180,
            min_chunk_chars=0,
        )

        self.assertGreater(len(chunks), 1)
        self._assert_atomic(chunks, statement_start, proof_start + len(proof))
        statement_chunk = next(
            chunk for chunk in chunks if 12 in chunk["statement_indices"]
        )
        self.assertIn(statement, statement_chunk["text"])
        self.assertIn(proof, statement_chunk["text"])
        self.assertEqual(statement_chunk["statement_indices"], [12])
        self.assertEqual(statement_chunk["page_indices"], [0, 1])
        self.assertEqual(len(statement_chunk["pdf_regions"]), 2)
        context = statement_chunk["statements"][0]
        self.assertEqual(context["statement_index"], 12)
        self.assertEqual(context["name"], "Theorem 2.1")
        self.assertEqual(context["statement"], statement)
        self.assertEqual(context["markdown_start_offset"], statement_start)
        self.assertEqual(
            context["markdown_end_offset"], statement_start + len(statement)
        )
        self.assertEqual(context["markdown_start_line"], 5)
        self.assertEqual(context["markdown_end_line"], 5)
        self.assertEqual(
            context["pdf_regions"], resolved["statements"][0]["pdf_regions"]
        )
        self.assertEqual(
            context["line_regions"], resolved["statements"][0]["line_regions"]
        )
        self.assertEqual(context["proof"], proof)
        self.assertEqual(context["proof_markdown_start_offset"], proof_start)
        self.assertEqual(context["proof_markdown_end_offset"], proof_start + len(proof))
        self.assertEqual(context["proof_markdown_start_line"], 7)
        self.assertEqual(context["proof_markdown_end_line"], 7)
        self.assertEqual(context["proof_pdf_regions"], [proof_region])
        self.assertEqual(
            context["proof_line_regions"], [{"page_index": 1, "global_line_index": 6}]
        )
        self.assertEqual(context["references"], [2])
        self.assertEqual(context["used_by"], [14])

    def test_build_rag_chunks_rejects_ocr_space_pdf_region_payloads(self) -> None:
        statement = "Theorem. OCR-space regions are not PDF highlights."
        ocr_region = {
            "page_index": 0,
            "bbox_2d": [10, 20, 100, 40],
            "coordinate_space": "ocr_1000",
        }

        for field_name in ("pdf_regions", "proof_pdf_regions"):
            with self.subTest(field_name=field_name):
                resolved = {
                    "statements": [
                        {
                            "index": 3,
                            "statement": statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(statement),
                            field_name: [ocr_region],
                        }
                    ]
                }

                with self.assertRaisesRegex(ValueError, field_name):
                    build_rag_chunks(
                        statement,
                        resolved,
                        layout_context=self._layout_context(statement),
                        max_chars=200,
                        min_chunk_chars=0,
                    )

    def test_build_rag_chunks_rejects_pdf_regions_missing_coordinate_space(
        self,
    ) -> None:
        statement = "Theorem. Ambiguous regions are not PDF highlights."
        ambiguous_region = {
            "page_index": 0,
            "bbox_2d": [10, 20, 100, 40],
        }

        for field_name in ("pdf_regions", "proof_pdf_regions"):
            with self.subTest(field_name=field_name):
                resolved = {
                    "statements": [
                        {
                            "index": 3,
                            "statement": statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(statement),
                            field_name: [ambiguous_region],
                        }
                    ]
                }

                with self.assertRaisesRegex(ValueError, field_name):
                    build_rag_chunks(
                        statement,
                        resolved,
                        layout_context=self._layout_context(statement),
                        max_chars=200,
                        min_chunk_chars=0,
                    )

    def test_build_rag_chunks_emits_oversized_statement_proof_atomic_unit(
        self,
    ) -> None:
        statement = "Lemma 5.1. " + " ".join(f"alpha{i}" for i in range(20))
        proof = "Proof. " + " ".join(f"beta{i}" for i in range(20))
        markdown = f"{statement}\n\n{proof}"
        proof_start = markdown.index(proof)
        resolved = {
            "statements": [
                {
                    "index": 5,
                    "type": "Lemma",
                    "author_label": "5.1",
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "proof": proof,
                    "proof_markdown_start_offset": proof_start,
                    "proof_markdown_end_offset": proof_start + len(proof),
                }
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            layout_context=self._layout_context(markdown),
            max_chars=40,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], markdown)
        self.assertEqual(chunks[0]["statement_indices"], [5])
        self.assertTrue(chunks[0]["oversized"])
        self.assertEqual(chunks[0]["statements"][0]["statement"], statement)
        self.assertEqual(chunks[0]["statements"][0]["proof"], proof)

    def test_build_rag_chunks_preserves_strict_statement_metadata_lists(self) -> None:
        statement = "Proposition 3.4. The statement metadata is strict."
        proof = "Proof. The proof metadata is strict too."
        markdown = "\n\n".join([statement, proof])
        proof_start = markdown.index(proof)
        chunks = self._build_single_statement_chunks(
            {
                "index": 34,
                "type": "Proposition",
                "author_label": "3.4",
                "statement": statement,
                "markdown_start_offset": 0,
                "markdown_end_offset": len(statement),
                "proof": proof,
                "proof_markdown_start_offset": proof_start,
                "proof_markdown_end_offset": proof_start + len(proof),
                "references": [1, 2],
                "used_by": [5],
                "page_start_index": 0,
                "page_end_index": 1,
                "page_indices": [0, 1],
                "proof_page_start_index": 1,
                "proof_page_end_index": 1,
                "proof_page_indices": [1],
            },
            markdown,
        )

        statement_chunk = next(
            chunk for chunk in chunks if 34 in chunk["statement_indices"]
        )
        context = statement_chunk["statements"][0]
        self.assertEqual(context["references"], [1, 2])
        self.assertEqual(context["used_by"], [5])
        self.assertEqual(context["page_indices"], [0, 1])
        self.assertEqual(context["proof_page_indices"], [1])
        self.assertNotIn("page_start_index", context)
        self.assertNotIn("page_end_index", context)
        self.assertNotIn("proof_page_start_index", context)
        self.assertNotIn("proof_page_end_index", context)

    def test_build_rag_chunks_defaults_missing_or_null_statement_metadata_lists(
        self,
    ) -> None:
        cases = [
            {},
            {
                "references": None,
                "used_by": None,
                "page_indices": None,
                "proof_page_indices": None,
            },
        ]
        for extra_fields in cases:
            with self.subTest(extra_fields=extra_fields):
                statement = "Lemma 6. Optional metadata may be absent."
                payload = {
                    "index": 6,
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    **extra_fields,
                }

                chunks = self._build_single_statement_chunks(payload, statement)

                statement_chunk = next(
                    chunk for chunk in chunks if 6 in chunk["statement_indices"]
                )
                context = statement_chunk["statements"][0]
                self.assertEqual(context["references"], [])
                self.assertEqual(context["used_by"], [])
                self.assertEqual(context["page_indices"], [])
                self.assertEqual(context["proof_page_indices"], [])
                self.assertIsNone(context["proof_markdown_start_offset"])
                self.assertIsNone(context["proof_markdown_end_offset"])

    def test_build_rag_chunks_rejects_non_list_statement_metadata(self) -> None:
        statement = "Lemma 7. Reference metadata must be a list."
        with self.assertRaisesRegex(ValueError, r"references must be a list"):
            self._build_single_statement_chunks(
                {
                    "index": 7,
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "references": "1",
                },
                statement,
            )

    def test_build_rag_chunks_rejects_blank_markdown_non_list_statement_metadata(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, r"references must be a list"):
            self._build_single_statement_chunks(
                {
                    "index": 70,
                    "statement": "Lemma 70. Blank markdown still validates metadata.",
                    "markdown_start_offset": 0,
                    "markdown_end_offset": 1,
                    "references": "1",
                },
                "   ",
            )

    def test_build_rag_chunks_rejects_invalid_statement_metadata_list_items(
        self,
    ) -> None:
        cases = [
            ("references", [True], r"references\[0\] must be an integer"),
            ("references", ["1"], r"references\[0\] must be an integer"),
            (
                "proof_page_indices",
                [{}],
                r"proof_page_indices\[0\] must be an integer",
            ),
            ("page_indices", [-1], r"page_indices\[0\] must be non-negative"),
            (
                "proof_page_indices",
                [-1],
                r"proof_page_indices\[0\] must be non-negative",
            ),
        ]
        for field_name, value, expected_message in cases:
            with self.subTest(field_name=field_name, value=value):
                statement = f"Lemma 8. {field_name} metadata must be strict."
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._build_single_statement_chunks(
                        {
                            "index": 8,
                            "statement": statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(statement),
                            field_name: value,
                        },
                        statement,
                    )

    def test_build_rag_chunks_rejects_invalid_statement_page_bound_hints(
        self,
    ) -> None:
        cases = [
            ({"page_start_index": "bad"}, r"RAG statement 9 page_start_index"),
            (
                {"page_end_index": -2},
                r"RAG statement 9 page_end_index must be non-negative",
            ),
            (
                {"proof_page_start_index": True},
                r"RAG statement 9 proof_page_start_index must be an integer",
            ),
            (
                {"page_start_index": 3, "page_end_index": 2},
                r"RAG statement 9 page hints must satisfy "
                r"page_start_index <= page_end_index",
            ),
            (
                {"proof_page_start_index": 4, "proof_page_end_index": 3},
                r"RAG statement 9 page hints must satisfy "
                r"proof_page_start_index <= proof_page_end_index",
            ),
        ]
        for extra_fields, expected_message in cases:
            with self.subTest(extra_fields=extra_fields):
                statement = "Lemma 9. Page boundary metadata must be strict."
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._build_single_statement_chunks(
                        {
                            "index": 9,
                            "statement": statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(statement),
                            **extra_fields,
                        },
                        statement,
                    )

    def test_build_rag_chunks_rejects_malformed_statement_boundary_fields(
        self,
    ) -> None:
        statement = "Lemma 8. Boundary fields should be typed once."
        cases = [
            ("markdown_start_line", True, r"markdown_start_line must be an integer"),
            (
                "proof_markdown_end_line",
                "7",
                r"proof_markdown_end_line must be an integer",
            ),
            ("part_file", 123, r"part_file must be a string"),
            (
                "line_regions",
                [{"page_index": True, "global_line_index": 1}],
                r"line_regions\[0\].page_index must be a strict non-negative integer",
            ),
        ]
        for field_name, value, expected_message in cases:
            with self.subTest(field_name=field_name):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._build_single_statement_chunks(
                        {
                            "index": 8,
                            "statement": statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(statement),
                            field_name: value,
                        },
                        statement,
                    )

    def test_build_rag_chunks_rejects_invalid_statement_line_hints(self) -> None:
        statement = "Lemma 81. Line hints are one-based and ordered."
        cases = [
            (
                {"markdown_start_line": 0},
                r"markdown_start_line must be a one-based line",
            ),
            (
                {"markdown_end_line": -1},
                r"markdown_end_line must be a one-based line",
            ),
            (
                {"markdown_start_line": 3, "markdown_end_line": 2},
                r"line hints must satisfy markdown_start_line <= markdown_end_line",
            ),
            (
                {"proof_markdown_start_line": 0},
                r"proof_markdown_start_line must be a one-based line",
            ),
            (
                {"proof_markdown_start_line": 5, "proof_markdown_end_line": 4},
                (
                    r"line hints must satisfy proof_markdown_start_line "
                    r"<= proof_markdown_end_line"
                ),
            ),
        ]
        for extra_fields, expected_message in cases:
            with self.subTest(extra_fields=extra_fields):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._build_single_statement_chunks(
                        {
                            "index": 81,
                            "statement": statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(statement),
                            **extra_fields,
                        },
                        statement,
                    )

    def test_build_rag_chunks_rejects_malformed_region_values(self) -> None:
        statement = "Lemma 82. Region geometry is validated at parse time."
        cases = [
            (
                "pdf_regions",
                [
                    {
                        "page_index": -1,
                        "bbox_2d": [1, 2, 3, 4],
                        "coordinate_space": "pdf_page",
                    }
                ],
                r"pdf_regions\[0\].page_index must be a non-negative integer",
            ),
            (
                "proof_pdf_regions",
                [
                    {
                        "page_index": 0,
                        "bbox_2d": [3, 2, 1, 4],
                        "coordinate_space": "pdf_page",
                    }
                ],
                r"proof_pdf_regions\[0\].bbox_2d is invalid",
            ),
            (
                "pdf_regions",
                [
                    {
                        "page_index": 0,
                        "bbox_2d": [1, 2, math.inf, 4],
                        "coordinate_space": "pdf_page",
                    }
                ],
                r"pdf_regions\[0\].bbox_2d is invalid",
            ),
            (
                "line_regions",
                [{"page_index": -1, "global_line_index": 7}],
                r"line_regions\[0\].page_index must be a strict non-negative integer",
            ),
            (
                "proof_line_regions",
                [{"page_index": 0, "bbox_2d": [1, 5, 3, 4]}],
                r"proof_line_regions\[0\].bbox_2d is invalid",
            ),
        ]
        for field_name, value, expected_message in cases:
            with self.subTest(field_name=field_name, value=value):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._build_single_statement_chunks(
                        {
                            "index": 82,
                            "statement": statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(statement),
                            field_name: value,
                        },
                        statement,
                    )

    def test_build_rag_chunks_rejects_malformed_line_region_locators(self) -> None:
        statement = "Lemma 83. Line region locators follow the app contract."
        cases = [
            (
                {"global_line_index": 7},
                r"RAG statement 83 .*line_regions\[0\].page_index is required",
            ),
            (
                {"page_index": 0},
                (
                    r"RAG statement 83 .*line_regions\[0\] must include bbox_2d, "
                    r"global_line_index, or both block_index and line_index"
                ),
            ),
            (
                {"page_index": 0, "global_line_index": -1},
                (
                    r"RAG statement 83 .*line_regions\[0\].global_line_index "
                    r"must be a strict non-negative integer"
                ),
            ),
            (
                {"page_index": 0, "block_index": 1},
                (
                    r"RAG statement 83 .*line_regions\[0\] must include both "
                    r"block_index and line_index or neither"
                ),
            ),
            (
                {"page_index": 0, "block_index": -1, "line_index": 0},
                (
                    r"RAG statement 83 .*line_regions\[0\].block_index "
                    r"must be a strict non-negative integer"
                ),
            ),
        ]
        for field_name in ("line_regions", "proof_line_regions"):
            for region, expected_message in cases:
                field_message = expected_message.replace("line_regions", field_name)
                with self.subTest(field_name=field_name, region=region):
                    with self.assertRaisesRegex(ValueError, field_message):
                        self._build_single_statement_chunks(
                            {
                                "index": 83,
                                "statement": statement,
                                "markdown_start_offset": 0,
                                "markdown_end_offset": len(statement),
                                field_name: [region],
                            },
                            statement,
                        )

    def test_build_rag_chunks_validates_regions_before_blank_markdown_return(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, r"RAG statement 80 pdf_regions"):
            self._build_single_statement_chunks(
                {
                    "index": 80,
                    "statement": "Lemma 80. Blank markdown still validates regions.",
                    "markdown_start_offset": 0,
                    "markdown_end_offset": 1,
                    "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                },
                "   ",
            )

    def test_build_rag_chunks_rejects_duplicate_statement_metadata_list_items(
        self,
    ) -> None:
        statement = "Lemma 9. Duplicate references reveal bad upstream metadata."
        with self.assertRaisesRegex(
            ValueError, r"references contains duplicate value 2"
        ):
            self._build_single_statement_chunks(
                {
                    "index": 9,
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "references": [2, 2],
                },
                statement,
            )

    def test_build_rag_chunks_rejects_invalid_proof_offsets(self) -> None:
        statement = "Proposition 3.4. The statement is still atomic."
        proof = "Proof. Invalid proof offsets should fail fast."
        markdown = "\n\n".join([statement, proof, "Tail text after the proof."])
        proof_start = markdown.index(proof)
        base_payload = {
            "index": 34,
            "type": "Proposition",
            "author_label": "3.4",
            "statement": statement,
            "markdown_start_offset": 0,
            "markdown_end_offset": len(statement),
            "proof": proof,
        }
        cases = [
            (
                {"proof_markdown_start_offset": True},
                r"proof offsets must include both",
            ),
            (
                {
                    "proof_markdown_start_offset": True,
                    "proof_markdown_end_offset": proof_start + len(proof),
                },
                r"proof_markdown_start_offset must be an integer",
            ),
            (
                {
                    "proof_markdown_start_offset": proof_start,
                    "proof_markdown_end_offset": "end",
                },
                r"proof_markdown_end_offset must be an integer",
            ),
            (
                {
                    "proof_markdown_start_offset": proof_start,
                },
                r"proof offsets must include both",
            ),
            (
                {
                    "proof_markdown_start_offset": None,
                },
                r"proof offsets must include both",
            ),
            (
                {
                    "proof_markdown_start_offset": proof_start + len(proof),
                    "proof_markdown_end_offset": proof_start,
                },
                r"proof offsets must satisfy",
            ),
            (
                {
                    "proof_markdown_start_offset": -1,
                    "proof_markdown_end_offset": proof_start + len(proof),
                },
                r"proof_markdown_start_offset must be non-negative",
            ),
            (
                {
                    "proof_markdown_start_offset": proof_start,
                    "proof_markdown_end_offset": len(markdown) + 100,
                },
                r"proof_markdown_end_offset is out of range",
            ),
        ]

        for extra_fields, expected_message in cases:
            with self.subTest(extra_fields=extra_fields):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._build_single_statement_chunks(
                        {
                            **base_payload,
                            **extra_fields,
                        },
                        markdown,
                        max_chars=70,
                    )

    def test_build_rag_chunks_rejects_blank_markdown_invalid_proof_offsets(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError, r"proof_markdown_end_offset is out of range"
        ):
            self._build_single_statement_chunks(
                {
                    "index": 71,
                    "statement": "Lemma 71. Blank markdown still validates proofs.",
                    "markdown_start_offset": 0,
                    "markdown_end_offset": 1,
                    "proof": "Proof. The offset pair cannot fit blank markdown.",
                    "proof_markdown_start_offset": 0,
                    "proof_markdown_end_offset": 1,
                },
                "",
            )

    def test_build_rag_chunks_allows_missing_proof_offsets(self) -> None:
        statement = "Proposition 3.5. Missing proof offsets mean no proof span."
        cases = [
            {},
            {
                "proof_markdown_start_offset": None,
                "proof_markdown_end_offset": None,
            },
        ]
        for extra_fields in cases:
            with self.subTest(extra_fields=extra_fields):
                chunks = self._build_single_statement_chunks(
                    {
                        "index": 35,
                        "type": "Proposition",
                        "author_label": "3.5",
                        "statement": statement,
                        "markdown_start_offset": 0,
                        "markdown_end_offset": len(statement),
                        "proof": "Proof. This proof has no trusted offsets.",
                        **extra_fields,
                    },
                    statement,
                )

                statement_chunk = next(
                    chunk for chunk in chunks if 35 in chunk["statement_indices"]
                )
                context = statement_chunk["statements"][0]
                self.assertIsNone(context["proof_markdown_start_offset"])
                self.assertIsNone(context["proof_markdown_end_offset"])

    def test_build_rag_chunks_accepts_compact_whitespace_statement_span(self) -> None:
        ocr_statement = "Lemma 1. Let x be fixed.\n\n$$\nx=1\n$$"
        extracted_statement = "Lemma 1. Let x be fixed.\n$$\nx=1\n$$"
        resolved = {
            "statements": [
                {
                    "index": 1,
                    "type": "Lemma",
                    "author_label": "1",
                    "statement": extracted_statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(ocr_statement),
                }
            ]
        }

        chunks = build_rag_chunks(
            ocr_statement,
            resolved,
            layout_context=self._layout_context(ocr_statement),
            max_chars=20,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["statement_indices"], [1])
        self.assertEqual(chunks[0]["text"], ocr_statement)

    def test_build_rag_chunks_accepts_guarded_near_identity_statement_span(
        self,
    ) -> None:
        cases = [
            (
                "Proposition 1. We have $r < \\frac{1}{3} n$ .",
                "Proposition 1. We have $r < \\frac{1}{3} n$.",
            ),
            (
                "Lemma 2. Let \\underline {{a}}^{\\prime} be fixed.",
                "Lemma 2. Let \\underline {{a}}^\\prime be fixed.",
            ),
            (
                "Lemma 3. The $G(\\underline {{a}},\\underline {{b}})-$ orbits "
                "are finite.",
                "Lemma 3. The $G(\\underline {{a}},\\underline {{b}})-$orbits "
                "are finite.",
            ),
        ]

        for index, (ocr_statement, extracted_statement) in enumerate(cases, start=1):
            with self.subTest(index=index):
                resolved = {
                    "statements": [
                        {
                            "index": index,
                            "statement": extracted_statement,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(ocr_statement),
                        }
                    ]
                }

                chunks = build_rag_chunks(
                    ocr_statement,
                    resolved,
                    layout_context=self._layout_context(ocr_statement),
                    max_chars=30,
                    min_chunk_chars=0,
                )

                self.assertEqual(len(chunks), 1)
                self.assertEqual(chunks[0]["statement_indices"], [index])

    def test_build_rag_chunks_rejects_ocr_spaced_latex_token_drift(self) -> None:
        ocr_statement = "Lemma 1. The invariant is \\mathrm{p d i m}_{R}."
        extracted_statement = "Lemma 1. The invariant is \\mathrm{p dim}_{R}."
        resolved = {
            "statements": [
                {
                    "index": 1,
                    "statement": extracted_statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(ocr_statement),
                }
            ]
        }

        chunks = build_rag_chunks(
            ocr_statement,
            resolved,
            layout_context=self._layout_context(ocr_statement),
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["statement_indices"], [])

    def test_build_rag_chunks_rejects_missing_statement_index(self) -> None:
        statement = "Lemma 1. Statement identity is required."
        resolved = {
            "statements": [
                {
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                }
            ]
        }

        with self.assertRaisesRegex(
            ValueError, "RAG statement at position 0 is missing integer index"
        ):
            build_rag_chunks(
                statement,
                resolved,
                layout_context=self._layout_context(statement),
                max_chars=100,
                min_chunk_chars=0,
            )

    def test_build_rag_chunks_rejects_non_list_statement_payload(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "RAG statements payload must be a list"
        ):
            build_rag_chunks(
                "Lemma 1. Payload shape is strict.",
                {"statements": {"index": 1}},
                layout_context=self._layout_context(
                    "Lemma 1. Payload shape is strict."
                ),
                max_chars=100,
                min_chunk_chars=0,
            )

    def test_build_rag_chunks_rejects_non_object_statement_item(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "RAG statement at position 0 is not an object"
        ):
            build_rag_chunks(
                "Lemma 1. Payload item shape is strict.",
                {"statements": ["not an object"]},
                layout_context=self._layout_context(
                    "Lemma 1. Payload item shape is strict."
                ),
                max_chars=100,
                min_chunk_chars=0,
            )

    def test_build_rag_chunks_rejects_bool_statement_index(self) -> None:
        statement = "Lemma 1. Bool is not a statement identity."
        resolved = {
            "statements": [
                {
                    "index": True,
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                }
            ]
        }

        with self.assertRaisesRegex(
            ValueError, "RAG statement at position 0 has invalid bool index"
        ):
            build_rag_chunks(
                statement,
                resolved,
                layout_context=self._layout_context(statement),
                max_chars=100,
                min_chunk_chars=0,
            )

    def test_build_rag_chunks_rejects_duplicate_statement_index(self) -> None:
        first = "Lemma 1. First statement."
        second = "Lemma 2. Second statement."
        markdown = f"{first}\n\n{second}"
        second_start = markdown.index(second)
        resolved = {
            "statements": [
                {
                    "index": 5,
                    "statement": first,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(first),
                },
                {
                    "index": 5,
                    "statement": second,
                    "markdown_start_offset": second_start,
                    "markdown_end_offset": second_start + len(second),
                },
            ]
        }

        with self.assertRaisesRegex(
            ValueError, "RAG statement index 5 appears more than once"
        ):
            build_rag_chunks(
                markdown,
                resolved,
                layout_context=self._layout_context(markdown),
                max_chars=100,
                min_chunk_chars=0,
            )

    def test_build_rag_chunks_rejects_missing_statement_text(self) -> None:
        statement = "Lemma 1. Statement text is required."
        resolved = {
            "statements": [
                {
                    "index": 1,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                }
            ]
        }

        with self.assertRaisesRegex(
            ValueError, "RAG statement index 1 is missing non-empty statement text"
        ):
            build_rag_chunks(
                statement,
                resolved,
                layout_context=self._layout_context(statement),
                max_chars=100,
                min_chunk_chars=0,
            )

    def test_build_rag_chunks_rejects_blank_statement_text(self) -> None:
        resolved = {
            "statements": [
                {
                    "index": 1,
                    "statement": "   ",
                    "markdown_start_offset": 0,
                    "markdown_end_offset": 3,
                }
            ]
        }

        with self.assertRaisesRegex(
            ValueError, "RAG statement index 1 is missing non-empty statement text"
        ):
            build_rag_chunks(
                "   ",
                resolved,
                layout_context=self._layout_context("   "),
                max_chars=100,
                min_chunk_chars=0,
            )

    def test_build_rag_chunks_skips_missing_statement_offsets(self) -> None:
        repeated = "Lemma 1. Repeated statement text."
        markdown = f"{repeated}\n\n{repeated}"
        resolved = {"statements": [{"index": 1, "statement": repeated}]}

        chunks = build_rag_chunks(
            markdown,
            resolved,
            layout_context=self._layout_context(markdown),
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertTrue(chunks)
        self.assertTrue(all(1 not in chunk["statement_indices"] for chunk in chunks))

    def test_build_rag_chunks_skips_statement_offset_text_mismatch(self) -> None:
        statement = "Lemma 1. Expected statement text."
        other = "Remark. Different text occupies this span."
        markdown = f"{other}\n\n{statement}"
        resolved = {
            "statements": [
                {
                    "index": 1,
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(other),
                }
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            layout_context=self._layout_context(markdown),
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertTrue(chunks)
        self.assertTrue(all(1 not in chunk["statement_indices"] for chunk in chunks))

    def test_build_rag_chunks_skips_partial_prefix_span(self) -> None:
        prefix = "Definition 1.2."
        statement = f"{prefix} " + " ".join(f"term{i}" for i in range(80))
        markdown = f"{prefix}\n\nClosing text after the partial span."
        resolved = {
            "statements": [
                {
                    "index": 12,
                    "type": "Definition",
                    "author_label": "1.2",
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(prefix),
                }
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            layout_context=self._layout_context(markdown),
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertTrue(chunks)
        self.assertTrue(all(12 not in chunk["statement_indices"] for chunk in chunks))

    def test_build_rag_chunks_skips_statement_offsets_when_markdown_blank(
        self,
    ) -> None:
        statement = "Lemma 1. Blank markdown must not bypass validation."
        resolved = {
            "statements": [
                {
                    "index": 1,
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                }
            ]
        }

        self.assertEqual(
            build_rag_chunks(
                "",
                resolved,
                layout_context=self._layout_context(""),
                max_chars=100,
                min_chunk_chars=0,
            ),
            [],
        )

    def test_run_rag_chunking_reports_statement_span_validation_manifest(self) -> None:
        exact = "Lemma 1. Exact statement."
        compact_ocr = "Lemma 2. Compact\n\nwhitespace statement."
        compact_statement = "Lemma 2. Compact\nwhitespace statement."
        fuzzy_ocr = r"Lemma 3. Let \underline {{a}}^{\prime} be fixed."
        fuzzy_statement = r"Lemma 3. Let \underline {{a}}^\prime be fixed."
        partial_prefix = "Definition 4."
        partial_statement = f"{partial_prefix} " + " ".join(
            f"condition{idx}" for idx in range(30)
        )
        other = "Remark. Different text occupies this span."
        markdown = "\n\n".join([exact, compact_ocr, fuzzy_ocr, partial_prefix, other])
        compact_start = markdown.index(compact_ocr)
        fuzzy_start = markdown.index(fuzzy_ocr)
        partial_start = markdown.index(partial_prefix)
        other_start = markdown.index(other)
        resolved = {
            "statements": [
                {
                    "index": 1,
                    "type": "Lemma",
                    "author_label": "1",
                    "statement": exact,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(exact),
                },
                {
                    "index": 2,
                    "type": "Lemma",
                    "author_label": "2",
                    "statement": compact_statement,
                    "markdown_start_offset": compact_start,
                    "markdown_end_offset": compact_start + len(compact_ocr),
                },
                {
                    "index": 3,
                    "type": "Lemma",
                    "author_label": "3",
                    "statement": fuzzy_statement,
                    "markdown_start_offset": fuzzy_start,
                    "markdown_end_offset": fuzzy_start + len(fuzzy_ocr),
                },
                {
                    "index": 4,
                    "type": "Definition",
                    "author_label": "4",
                    "statement": partial_statement,
                    "markdown_start_offset": partial_start,
                    "markdown_end_offset": partial_start + len(partial_prefix),
                },
                {
                    "index": 5,
                    "type": "Lemma",
                    "author_label": "5",
                    "statement": "Lemma. Unrelated text rejects this span.",
                    "markdown_start_offset": other_start,
                    "markdown_end_offset": other_start + len(other),
                },
                {
                    "index": 6,
                    "type": "Lemma",
                    "author_label": "6",
                    "statement": "Lemma 6. Missing offsets are untrusted.",
                },
            ]
        }

        result = run_rag_chunking(
            document_id="doc-1",
            markdown_text=markdown,
            resolved_payload=resolved,
            layout_context=self._layout_context(markdown),
            config=RAGChunkingConfig(max_chars=500, min_chunk_chars=0),
        )

        manifest = result["rag_manifest"]["statement_span_validation"]
        self.assertEqual(manifest["accepted_count"], 3)
        self.assertEqual(manifest["skipped_count"], 3)
        self.assertEqual(
            manifest["match_kind_counts"],
            {
                "exact": 1,
                "compact_whitespace": 1,
                "fuzzy": 1,
                "partial": 1,
                "mismatch": 1,
                "invalid_offsets": 1,
            },
        )
        self.assertEqual(
            [
                (item["statement_index"], item["kind"])
                for item in manifest["skipped_examples"]
            ],
            [(4, "partial"), (5, "mismatch"), (6, "invalid_offsets")],
        )
        self.assertEqual(result["chunks"][0]["statement_indices"], [1, 2, 3])

    def test_build_rag_chunks_allows_blank_text_without_statements(self) -> None:
        self.assertEqual(
            build_rag_chunks(
                "   ",
                {},
                layout_context=self._layout_context("   "),
                max_chars=100,
                min_chunk_chars=0,
            ),
            [],
        )
        self.assertEqual(
            build_rag_chunks(
                "   ",
                {"statements": []},
                layout_context=self._layout_context("   "),
                max_chars=100,
                min_chunk_chars=0,
            ),
            [],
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
            markdown,
            {"statements": []},
            layout_context=self._layout_context(markdown),
            max_chars=110,
            min_chunk_chars=30,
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
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "pdf_regions": [],
                }
            ]
        }

        chunks = build_rag_chunks(
            markdown,
            resolved,
            layout_context=self._layout_context(markdown),
            max_chars=40,
            min_chunk_chars=0,
        )

        statement_chunk = next(
            chunk for chunk in chunks if 42 in chunk["statement_indices"]
        )
        self.assertTrue(statement_chunk["oversized"])
        self.assertEqual(statement_chunk["text"], statement)

        math_chunk = next(
            chunk for chunk in chunks if "display_math" in chunk["math_spans"]
        )
        self.assertTrue(math_chunk["oversized"])
        self.assertEqual(math_chunk["text"], display_math)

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
            markdown,
            {"statements": []},
            layout_context=self._layout_context(markdown),
            max_chars=105,
            min_chunk_chars=0,
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any(chunk["text"].startswith("## Second") for chunk in chunks))

    def test_build_rag_chunks_emits_markdown_offsets_and_one_based_lines(self) -> None:
        markdown = "alpha\nbeta gamma\nthird"

        chunks = build_rag_chunks(
            markdown,
            {"statements": []},
            layout_context=self._layout_context(markdown),
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], markdown)
        self.assertIn("search_text", chunks[0])
        self.assertIn("alpha", chunks[0]["search_text"])
        self.assertEqual(chunks[0]["markdown_start_offset"], 0)
        self.assertEqual(chunks[0]["markdown_end_offset"], len(markdown))
        self.assertEqual(chunks[0]["markdown_start_line"], 1)
        self.assertEqual(chunks[0]["markdown_end_line"], 3)
        self.assertEqual(chunks[0]["page_indices"], [])
        self.assertEqual(chunks[0]["pdf_regions"], [])
        self.assertEqual(chunks[0]["line_regions"], [])


if __name__ == "__main__":
    unittest.main()
