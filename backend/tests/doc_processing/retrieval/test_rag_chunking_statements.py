from __future__ import annotations

import json
import unittest

from app.documents.regions import AppLineRegion, AppPdfRegion
from app.statement_index.schemas import StatementIndexRecord
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import build_rag_chunks, run_rag_chunking
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
)
from tests.doc_processing.retrieval.rag_chunking_scenarios import (
    build_layout_context,
    build_pdf,
    make_ocr_block,
    make_rag_statement_source_record,
    make_statement_record,
    ocr_1000_bbox_from_pdf_bbox,
)


def assert_span_is_atomic(chunks: list[dict], start: int, end: int) -> None:
    for chunk in chunks:
        chunk_start = chunk["source_offsets"]["start"]
        chunk_end = chunk["source_offsets"]["end"]
        if chunk_start < end and chunk_end > start:
            assert chunk_start <= start
            assert chunk_end >= end


def build_single_statement_chunks(
    statement_record: StatementIndexRecord,
    markdown: str,
    *,
    max_chars: int = 200,
) -> list[dict]:
    return build_rag_chunks(
        markdown,
        [statement_record],
        layout_context=build_layout_context(markdown),
        max_chars=max_chars,
        min_chunk_chars=0,
    )


class TestRagStatementChunking(unittest.TestCase):
    def test_unlocated_llm_statement_keeps_ocr_chunks_without_ownership(self) -> None:
        markdown = "OCR-backed introductory text remains searchable."
        unlocated = make_rag_statement_source_record(
            statement_index=41,
            statement_text="Theorem 41. Extracted text without safe OCR offsets.",
        )

        result = run_rag_chunking(
            markdown_text=markdown,
            statement_records=[unlocated],
            layout_context=build_layout_context(markdown),
            config=RAGChunkingConfig(max_chars=200, min_chunk_chars=0),
        )

        self.assertEqual([chunk["text"] for chunk in result.chunks], [markdown])
        self.assertEqual(result.chunks[0]["statement_indices"], [])

    def test_tex_statement_without_ocr_span_gets_searchable_standalone_chunk(
        self,
    ) -> None:
        markdown = "OCR-backed introductory text."
        tex_text = "**Theorem 42.** Every $x \\in X$ has a unique image."
        tex_statement = make_rag_statement_source_record(
            statement_index=42,
            statement_text=tex_text,
            statement_text_origin="tex",
        )

        result = run_rag_chunking(
            markdown_text=markdown,
            statement_records=[tex_statement],
            layout_context=build_layout_context(markdown),
            config=RAGChunkingConfig(max_chars=200, min_chunk_chars=0),
        )

        self.assertEqual(result.chunker.version, "2")
        self.assertEqual(len(result.chunks), 2)
        tex_chunk = result.chunks[-1]
        self.assertEqual(tex_chunk["chunk_id"], "statement_tex_000042")
        self.assertEqual(tex_chunk["text"], tex_text)
        self.assertIn("unique image", tex_chunk["search_text"])
        self.assertIsNone(tex_chunk["source_offsets"])
        for field_name in (
            "markdown_start_offset",
            "markdown_end_offset",
            "markdown_start_line",
            "markdown_end_line",
            "page_start_index",
            "page_end_index",
        ):
            self.assertIsNone(tex_chunk[field_name])
        self.assertEqual(tex_chunk["page_indices"], [])
        self.assertEqual(tex_chunk["pdf_regions"], [])
        self.assertEqual(tex_chunk["line_regions"], [])
        self.assertEqual(tex_chunk["statement_indices"], [42])
        self.assertEqual(tex_chunk["math_spans"], [])
        self.assertFalse(tex_chunk["oversized"])
        self.assertEqual(
            result.statement_span_validation.to_manifest_metadata()["skipped_count"],
            0,
        )

    def test_tex_statement_chunk_is_emitted_when_ocr_markdown_is_blank(self) -> None:
        tex_statement = make_rag_statement_source_record(
            statement_index=7,
            statement_text="**Lemma 7.** A TeX-only statement remains searchable.",
            statement_text_origin="tex",
        )

        result = run_rag_chunking(
            markdown_text="",
            statement_records=[tex_statement],
            layout_context=build_layout_context(""),
            config=RAGChunkingConfig(max_chars=20, min_chunk_chars=0),
        )

        self.assertEqual(
            [chunk["chunk_id"] for chunk in result.chunks],
            ["statement_tex_000007"],
        )
        self.assertTrue(result.chunks[0]["oversized"])

    def test_build_rag_chunks_keeps_statement_atomic(self) -> None:
        statement = (
            "Theorem 2.1. Suppose alpha beta gamma delta epsilon zeta eta theta iota "
            "kappa lambda mu nu xi omicron pi rho sigma tau."
        )
        pdf_bytes, line_index = build_pdf(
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
        statement_record = make_statement_record(
            statement_index=7,
            statement_type="Theorem",
            author_label="2.1",
            statement_text=statement,
            markdown_start_offset=start,
            markdown_end_offset=start + len(statement),
            references=[6],
            used_by=[8],
        )
        ocr_blocks = [
            [],
            [],
            [
                make_ocr_block(
                    index=4,
                    content=statement,
                    bbox_2d=ocr_1000_bbox_from_pdf_bbox(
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
            [statement_record],
            layout_context=build_layout_context(
                markdown,
                ocr_blocks=ocr_blocks,
                source_pdf=pdf_bytes,
            ),
            max_chars=120,
            min_chunk_chars=40,
        )

        self.assertGreater(len(chunks), 1)
        assert_span_is_atomic(chunks, start, start + len(statement))
        self.assertEqual(
            sum(1 for chunk in chunks if 7 in chunk["statement_indices"]), 1
        )
        statement_chunk = next(
            chunk for chunk in chunks if 7 in chunk["statement_indices"]
        )
        self.assertNotIn("statements", statement_chunk)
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
        pdf_bytes, line_index = build_pdf([["Opening line", statement, "Closing line"]])
        statement_line = next(
            line for line in line_index.lines if line.text == statement
        )
        markdown = f"Intro text.\n\n{statement}\n\nTail text."
        start = markdown.index(statement)
        statement_record = make_statement_record(
            statement_index=4,
            statement_type="Theorem",
            author_label="4.1",
            statement_text=statement,
            markdown_start_offset=start,
            markdown_end_offset=start + len(statement),
            pdf_regions=[
                AppPdfRegion(
                    page_index=statement_line.page_index,
                    bbox_2d=tuple(statement_line.bbox_2d.to_list()),
                )
            ],
        )

        chunks = build_rag_chunks(
            markdown,
            [statement_record],
            layout_context=build_layout_context(markdown, source_pdf=pdf_bytes),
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

    def test_build_rag_chunks_uses_persisted_alignment_line_boxes(self) -> None:
        statement = "Theorem 4.2. Persisted line geometry is authoritative."
        pdf_bytes, line_index = build_pdf([[statement]])
        line = line_index.lines[0]
        markdown = statement
        alignment_index = SelectionAlignmentIndex(
            lines=(
                AlignmentLineReadModel(
                    global_line_index=line.global_line_index,
                    page_index=line.page_index,
                    block_index=line.block_index,
                    line_index=line.line_index,
                    bbox_2d=tuple(line.bbox_2d.to_list()),
                    text=line.text,
                    text_excerpt=line.text,
                    markdown_fragments=(
                        AlignmentFragmentReadModel(
                            text=None,
                            markdown_start=0,
                            markdown_end=len(markdown),
                            sentence_indices=(),
                        ),
                    ),
                    match_modes=("direct",),
                ),
            )
        )
        statement_record = make_statement_record(
            statement_index=42,
            statement_text=statement,
            markdown_start_offset=0,
            markdown_end_offset=len(markdown),
        )

        chunks = build_rag_chunks(
            markdown,
            [statement_record],
            layout_context=build_layout_context(
                markdown,
                source_pdf=pdf_bytes,
                alignment_index=alignment_index,
            ),
            max_chars=200,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["pdf_regions"][0]["source"], "alignment")
        self.assertEqual(chunks[0]["pdf_regions"][0]["bbox_2d"], line.bbox_2d.to_list())
        self.assertNotIn("global_block_index", chunks[0]["pdf_regions"][0])
        self.assertEqual(
            chunks[0]["line_regions"][0]["global_line_index"],
            line.global_line_index,
        )
        self.assertEqual(
            chunks[0]["line_regions"][0]["bbox_2d"], line.bbox_2d.to_list()
        )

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
                proof,
                "",
                statement,
                "",
                "Additional closing discussion after the proof creates another boundary.",
                "",
            ]
        )
        statement_start = markdown.index(statement)
        proof_start = markdown.index(proof)
        self.assertLess(proof_start, statement_start)
        pdf_region = AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0))
        line_region = AppLineRegion(
            page_index=0,
            bbox_2d=None,
            global_line_index=4,
        )
        proof_pdf_region = AppPdfRegion(
            page_index=1,
            bbox_2d=(10.0, 20.0, 30.0, 40.0),
        )
        proof_line_region = AppLineRegion(
            page_index=1,
            bbox_2d=None,
            global_line_index=6,
        )
        statement_record = make_statement_record(
            statement_index=12,
            statement_type="Theorem",
            author_label="2.1",
            labels=[{"label": "spectral radius"}],
            statement_text=statement,
            markdown_start_offset=statement_start,
            markdown_end_offset=statement_start + len(statement),
            pdf_regions=[pdf_region],
            line_regions=[line_region],
            proof_text=proof,
            proof_markdown_start_offset=proof_start,
            proof_markdown_end_offset=proof_start + len(proof),
            proof_pdf_regions=[proof_pdf_region],
            proof_line_regions=[proof_line_region],
            references=[2],
            used_by=[14],
        )

        chunks = build_rag_chunks(
            markdown,
            [statement_record],
            layout_context=build_layout_context(markdown),
            max_chars=180,
            min_chunk_chars=0,
        )

        self.assertGreater(len(chunks), 1)
        assert_span_is_atomic(
            chunks,
            proof_start,
            statement_start + len(statement),
        )
        statement_chunk = next(
            chunk for chunk in chunks if 12 in chunk["statement_indices"]
        )
        self.assertIn(statement, statement_chunk["text"])
        self.assertIn(proof, statement_chunk["text"])
        self.assertEqual(statement_chunk["statement_indices"], [12])
        self.assertEqual(statement_chunk["page_indices"], [0, 1])
        self.assertEqual(len(statement_chunk["pdf_regions"]), 2)
        self.assertNotIn("statements", statement_chunk)

    def test_build_rag_chunks_emits_oversized_statement_proof_atomic_unit(
        self,
    ) -> None:
        statement = "Lemma 5.1. " + " ".join(f"alpha{i}" for i in range(20))
        proof = "Proof. " + " ".join(f"beta{i}" for i in range(20))
        markdown = f"{statement}\n\n{proof}"
        proof_start = markdown.index(proof)
        statement_record = make_statement_record(
            statement_index=5,
            statement_type="Lemma",
            author_label="5.1",
            statement_text=statement,
            markdown_start_offset=0,
            markdown_end_offset=len(statement),
            proof_text=proof,
            proof_markdown_start_offset=proof_start,
            proof_markdown_end_offset=proof_start + len(proof),
        )

        chunks = build_rag_chunks(
            markdown,
            [statement_record],
            layout_context=build_layout_context(markdown),
            max_chars=40,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], markdown)
        self.assertEqual(chunks[0]["statement_indices"], [5])
        self.assertTrue(chunks[0]["oversized"])
        self.assertNotIn("statements", chunks[0])

    def test_build_rag_chunks_does_not_emit_discarded_statement_graph(self) -> None:
        statement = "Proposition 3.4. The statement metadata is strict."
        proof = "Proof. The proof metadata is strict too."
        markdown = "\n\n".join([statement, proof])
        proof_start = markdown.index(proof)
        chunks = build_single_statement_chunks(
            make_statement_record(
                statement_index=34,
                statement_type="Proposition",
                author_label="3.4",
                statement_text=statement,
                markdown_start_offset=0,
                markdown_end_offset=len(statement),
                proof_text=proof,
                proof_markdown_start_offset=proof_start,
                proof_markdown_end_offset=proof_start + len(proof),
                references=[1, 2],
                used_by=[5],
                page_start_index=0,
                page_end_index=1,
                page_indices=[0, 1],
                proof_page_start_index=1,
                proof_page_end_index=1,
                proof_page_indices=[1],
            ),
            markdown,
        )

        statement_chunk = next(
            chunk for chunk in chunks if 34 in chunk["statement_indices"]
        )
        self.assertEqual(statement_chunk["statement_indices"], [34])
        self.assertNotIn("statements", statement_chunk)

    def test_build_rag_chunks_defaults_missing_statement_metadata_lists(
        self,
    ) -> None:
        statement = "Lemma 6. Optional metadata may be absent."
        chunks = build_single_statement_chunks(
            make_statement_record(
                statement_index=6,
                statement_text=statement,
                markdown_start_offset=0,
                markdown_end_offset=len(statement),
            ),
            statement,
        )

        statement_chunk = next(
            chunk for chunk in chunks if 6 in chunk["statement_indices"]
        )
        self.assertEqual(statement_chunk["statement_indices"], [6])
        self.assertNotIn("statements", statement_chunk)

    def test_build_rag_chunks_ignores_unconsumed_statement_hints(self) -> None:
        statement = "Lemma 8. Exact offsets are the RAG overlap authority."
        expected = build_single_statement_chunks(
            make_statement_record(
                statement_index=8,
                statement_text=statement,
                markdown_start_offset=0,
                markdown_end_offset=len(statement),
            ),
            statement,
        )
        actual = build_single_statement_chunks(
            make_statement_record(
                statement_index=8,
                statement_text=statement,
                markdown_start_offset=0,
                markdown_end_offset=len(statement),
                markdown_start_line=5,
                markdown_end_line=6,
                page_start_index=2,
                page_end_index=2,
                page_indices=[2],
                proof_markdown_start_line=7,
                proof_markdown_end_line=7,
                proof_page_start_index=3,
                proof_page_end_index=3,
                proof_page_indices=[3],
            ),
            statement,
        )

        self.assertEqual(actual, expected)

    def test_build_rag_chunks_rejects_invalid_proof_offsets(self) -> None:
        statement = "Proposition 3.4. The statement is still atomic."
        proof = "Proof. Invalid proof offsets should fail fast."
        markdown = "\n\n".join([statement, proof, "Tail text after the proof."])
        proof_start = markdown.index(proof)
        cases = [
            (
                {"proof_markdown_start_offset": proof_start},
                r"source offsets must be both present",
            ),
            (
                {
                    "proof_markdown_start_offset": True,
                    "proof_markdown_end_offset": proof_start + len(proof),
                },
                r"start_offset must be an integer",
            ),
            (
                {
                    "proof_markdown_start_offset": proof_start + len(proof),
                    "proof_markdown_end_offset": proof_start,
                },
                r"requires start_offset < end_offset",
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
                    build_single_statement_chunks(
                        make_statement_record(
                            statement_index=34,
                            statement_type="Proposition",
                            author_label="3.4",
                            statement_text=statement,
                            markdown_start_offset=0,
                            markdown_end_offset=len(statement),
                            proof_text=proof,
                            **extra_fields,
                        ),
                        markdown,
                        max_chars=70,
                    )

    def test_build_rag_chunks_rejects_blank_markdown_invalid_proof_offsets(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError, r"proof_markdown_end_offset is out of range"
        ):
            build_single_statement_chunks(
                make_statement_record(
                    statement_index=71,
                    statement_text="Lemma 71. Blank markdown still validates proofs.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    proof_text="Proof. The offset pair cannot fit blank markdown.",
                    proof_markdown_start_offset=0,
                    proof_markdown_end_offset=1,
                ),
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
                chunks = build_single_statement_chunks(
                    make_statement_record(
                        statement_index=35,
                        statement_type="Proposition",
                        author_label="3.5",
                        statement_text=statement,
                        markdown_start_offset=0,
                        markdown_end_offset=len(statement),
                        proof_text="Proof. This proof has no trusted offsets.",
                        **extra_fields,
                    ),
                    statement,
                )

                statement_chunk = next(
                    chunk for chunk in chunks if 35 in chunk["statement_indices"]
                )
                self.assertEqual(statement_chunk["statement_indices"], [35])
                self.assertNotIn("statements", statement_chunk)

    def test_build_rag_chunks_accepts_compact_whitespace_statement_span(self) -> None:
        ocr_statement = "Lemma 1. Let x be fixed.\n\n$$\nx=1\n$$"
        extracted_statement = "Lemma 1. Let x be fixed.\n$$\nx=1\n$$"
        statement_record = make_statement_record(
            statement_index=1,
            statement_type="Lemma",
            author_label="1",
            statement_text=extracted_statement,
            markdown_start_offset=0,
            markdown_end_offset=len(ocr_statement),
        )

        chunks = build_rag_chunks(
            ocr_statement,
            [statement_record],
            layout_context=build_layout_context(ocr_statement),
            max_chars=20,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["statement_indices"], [1])
        self.assertEqual(chunks[0]["text"], ocr_statement)

    def test_build_rag_chunks_rejects_ocr_spaced_latex_token_drift(self) -> None:
        ocr_statement = "Lemma 1. The invariant is \\mathrm{p d i m}_{R}."
        extracted_statement = "Lemma 1. The invariant is \\mathrm{p dim}_{R}."
        statement_record = make_statement_record(
            statement_index=1,
            statement_text=extracted_statement,
            markdown_start_offset=0,
            markdown_end_offset=len(ocr_statement),
        )

        chunks = build_rag_chunks(
            ocr_statement,
            [statement_record],
            layout_context=build_layout_context(ocr_statement),
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["statement_indices"], [])

    def test_build_rag_chunks_skips_statement_offsets_when_markdown_blank(
        self,
    ) -> None:
        statement = "Lemma 1. Blank markdown must not bypass validation."
        statement_record = make_statement_record(
            statement_index=1,
            statement_text=statement,
            markdown_start_offset=0,
            markdown_end_offset=len(statement),
        )

        self.assertEqual(
            build_rag_chunks(
                "",
                [statement_record],
                layout_context=build_layout_context(""),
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
        statement_records = [
            make_statement_record(
                statement_index=1,
                statement_type="Lemma",
                author_label="1",
                statement_text=exact,
                markdown_start_offset=0,
                markdown_end_offset=len(exact),
            ),
            make_statement_record(
                statement_index=2,
                statement_type="Lemma",
                author_label="2",
                statement_text=compact_statement,
                markdown_start_offset=compact_start,
                markdown_end_offset=compact_start + len(compact_ocr),
            ),
            make_statement_record(
                statement_index=3,
                statement_type="Lemma",
                author_label="3",
                statement_text=fuzzy_statement,
                markdown_start_offset=fuzzy_start,
                markdown_end_offset=fuzzy_start + len(fuzzy_ocr),
            ),
            make_statement_record(
                statement_index=4,
                statement_type="Definition",
                author_label="4",
                statement_text=partial_statement,
                markdown_start_offset=partial_start,
                markdown_end_offset=partial_start + len(partial_prefix),
            ),
            make_statement_record(
                statement_index=5,
                statement_type="Lemma",
                author_label="5",
                statement_text="Lemma. Unrelated text rejects this span.",
                markdown_start_offset=other_start,
                markdown_end_offset=other_start + len(other),
            ),
            make_statement_record(
                statement_index=6,
                statement_type="Lemma",
                author_label="6",
                statement_text="Lemma 6. Missing offsets are untrusted.",
            ),
        ]

        config = RAGChunkingConfig(max_chars=500, min_chunk_chars=0)
        result = run_rag_chunking(
            markdown_text=markdown,
            statement_records=statement_records,
            layout_context=build_layout_context(markdown),
            config=config,
        )

        manifest = result.statement_span_validation.to_manifest_metadata()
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
        self.assertEqual(result.chunks[0]["statement_indices"], [1, 2, 3])
        self.assertEqual(result.chunker.version, "2")
        self.assertEqual(result.chunker.config, config)
        self.assertEqual(
            result.chunker.config.to_manifest_config(),
            {"max_chars": 500, "min_chunk_chars": 0},
        )
        self.assertFalse(
            {
                "source_ocr_markdown_sha256",
                "source_ocr_blocks_sha256",
                "source_pdf_sha256",
                "chunker_version",
                "chunker_config",
            }
            & set(result.chunks[0])
        )

    def test_statement_span_validation_examples_are_deterministic_and_bounded(
        self,
    ) -> None:
        markdown = "Lemma 99. This statement has valid persisted offsets."
        accepted_record = make_statement_record(
            statement_index=99,
            statement_text=markdown,
            markdown_start_offset=0,
            markdown_end_offset=len(markdown),
        )
        rejected_records = [
            make_statement_record(
                statement_index=index,
                statement_type="Lemma",
                author_label=str(index),
                statement_text=f"Lemma {index}. Missing offsets are rejected.",
            )
            for index in range(9)
        ]
        rejected_records.extend(
            [
                make_statement_record(
                    statement_index=9,
                    statement_type="Lemma",
                    author_label=label,
                    statement_text=f"Lemma {label}. Missing offsets are rejected.",
                )
                for label in ("A", "B")
            ]
        )
        rejected_records.append(
            make_statement_record(
                statement_index=10,
                statement_type="Lemma",
                author_label="10",
                statement_text="Lemma 10. Missing offsets are rejected.",
            )
        )
        layout_context = build_layout_context(markdown)
        config = RAGChunkingConfig(max_chars=500, min_chunk_chars=0)

        def manifest_for(records: list[StatementIndexRecord]) -> dict:
            return run_rag_chunking(
                markdown_text=markdown,
                statement_records=records,
                layout_context=layout_context,
                config=config,
            ).statement_span_validation.to_manifest_metadata()

        forward = manifest_for([accepted_record, *rejected_records])
        reordered = manifest_for([*reversed(rejected_records), accepted_record])

        self.assertEqual(
            json.dumps(reordered, separators=(",", ":")),
            json.dumps(forward, separators=(",", ":")),
        )
        self.assertEqual(forward["accepted_count"], 1)
        self.assertEqual(forward["skipped_count"], 12)
        self.assertEqual(len(forward["skipped_examples"]), 10)
        self.assertEqual(
            [
                (item["statement_index"], item["name"])
                for item in forward["skipped_examples"]
            ],
            [
                *((index, f"Lemma {index}") for index in range(9)),
                (9, "Lemma A"),
            ],
        )
