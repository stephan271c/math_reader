from __future__ import annotations

import json
import unittest
from typing import Literal

from app.documents.regions import AppLineRegion, AppPdfRegion
from app.statement_index.location_evidence import (
    GeometrySlice,
    StatementLocationEvidence,
    TextLocation,
)
from app.statement_index.schemas import StatementIndexRecord
from app.rag.chunking.contracts import RAGChunkingConfig
from app.rag.chunking.parsed_statement_metadata import ParsedStatementMetadata
from app.rag.chunking.rag_chunking import build_rag_chunks, run_rag_chunking
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
)
from doc_processing.text_spans import TextSpan
from tests.app.rag.chunking.rag_chunking_scenarios import (
    build_layout_context,
    build_pdf,
    make_ocr_block,
    make_rag_statement_source_record,
    make_statement_record,
    ocr_1000_bbox_from_pdf_bbox,
)


def _text_location(
    *,
    source_kind: Literal["statement", "proof"],
    span: TextSpan,
    role: Literal["canonical", "best_effort"] = "best_effort",
    source_order: int = 0,
    navigation: bool = True,
    atomic_chunk_protection: bool = True,
) -> TextLocation:
    return TextLocation(
        source_kind=source_kind,
        span=span,
        role=role,
        source_order=source_order,
        navigation=navigation,
        atomic_chunk_protection=atomic_chunk_protection,
    )


def _location_evidence(
    *locations: TextLocation,
    pdf_regions_by_location: tuple[tuple[AppPdfRegion, ...], ...] = (),
    line_regions_by_location: tuple[tuple[AppLineRegion, ...], ...] = (),
) -> StatementLocationEvidence:
    geometry_slices: list[GeometrySlice] = []
    for index, location in enumerate(locations):
        pdf_regions = (
            pdf_regions_by_location[index]
            if index < len(pdf_regions_by_location)
            else ()
        )
        line_regions = (
            line_regions_by_location[index]
            if index < len(line_regions_by_location)
            else ()
        )
        if pdf_regions or line_regions:
            geometry_slices.append(
                GeometrySlice(
                    text_location_index=index,
                    span=location.span,
                    pdf_regions=pdf_regions,
                    line_regions=line_regions,
                )
            )
    return StatementLocationEvidence(
        text_locations=locations,
        geometry_slices=tuple(geometry_slices),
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

    def test_build_rag_chunks_ignores_statement_geometry_snapshots(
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
        self.assertEqual(statement_chunk["pdf_regions"], [])
        self.assertEqual(statement_chunk["line_regions"], [])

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
        gap = "\n\n".join(
            f"Independent lemma {index} occupies the unsupported gap."
            for index in range(6)
        )
        markdown = "\n".join(
            [
                "# Opening",
                "",
                "Introductory text before the theorem gives the splitter room to work.",
                "",
                proof,
                "",
                gap,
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
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertGreater(len(chunks), 1)
        assert_span_is_atomic(chunks, proof_start, proof_start + len(proof))
        assert_span_is_atomic(chunks, statement_start, statement_start + len(statement))
        owner_chunks = [chunk for chunk in chunks if 12 in chunk["statement_indices"]]
        self.assertEqual(len(owner_chunks), 2)
        self.assertFalse(
            any(
                statement in chunk["text"] and proof in chunk["text"]
                for chunk in chunks
            )
        )
        self.assertTrue(any(chunk["statement_indices"] == [] for chunk in chunks))
        self.assertEqual(
            {tuple(chunk["page_indices"]) for chunk in owner_chunks},
            {()},
        )

    def test_build_rag_chunks_emits_oversized_contiguous_proof_atom(
        self,
    ) -> None:
        statement = "Lemma 5.1. A short statement."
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

        self.assertEqual(len(chunks), 2)
        proof_chunk = next(chunk for chunk in chunks if proof in chunk["text"])
        self.assertEqual(proof_chunk["text"], proof)
        self.assertEqual(proof_chunk["statement_indices"], [5])
        self.assertTrue(proof_chunk["oversized"])
        assert_span_is_atomic(chunks, proof_start, proof_start + len(proof))

    def test_chunk_overlapping_both_parts_records_stable_part_order(self) -> None:
        statement = "Theorem 62. A short statement."
        proof = "Proof. A short proof."
        markdown = f"{statement}\n\n{proof}"
        proof_start = markdown.index(proof)
        record = make_statement_record(
            statement_index=62,
            statement_text=statement,
            markdown_start_offset=0,
            markdown_end_offset=len(statement),
            proof_text=proof,
            proof_markdown_start_offset=proof_start,
            proof_markdown_end_offset=proof_start + len(proof),
        )

        chunks = build_rag_chunks(
            markdown,
            [record],
            layout_context=build_layout_context(markdown),
            max_chars=200,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(
            chunks[0]["statement_part_memberships"],
            [{"statement_index": 62, "parts": ["statement", "proof"]}],
        )

    def test_delayed_theorem_proof_does_not_own_intervening_lemmas(self) -> None:
        theorem = "Theorem 4.5. Main theorem body."
        lemmas = [
            f"Lemma 4.{number}. Independent lemma body." for number in range(6, 10)
        ]
        proof = "Proof of Theorem 4.5. Delayed proof body."
        pieces = [theorem]
        for index, lemma in enumerate(lemmas):
            pieces.extend([f"Intervening discussion {index} stays independent.", lemma])
        pieces.append(proof)
        markdown = "\n\n".join(pieces)
        proof_start = markdown.index(proof)
        theorem_record = make_rag_statement_source_record(
            statement_index=45,
            statement_text=theorem,
            markdown_start_offset=0,
            markdown_end_offset=len(theorem),
            proof_markdown_start_offset=proof_start,
            proof_markdown_end_offset=proof_start + len(proof),
            proof_location=_location_evidence(
                _text_location(
                    source_kind="proof",
                    span=TextSpan(proof_start, proof_start + len(proof)),
                    source_order=0,
                    atomic_chunk_protection=True,
                ),
            ),
        )
        lemma_records = [
            make_rag_statement_source_record(
                statement_index=number,
                statement_text=lemma,
                markdown_start_offset=markdown.index(lemma),
                markdown_end_offset=markdown.index(lemma) + len(lemma),
            )
            for number, lemma in zip(range(46, 50), lemmas, strict=True)
        ]

        result = run_rag_chunking(
            markdown_text=markdown,
            statement_records=[theorem_record, *lemma_records],
            layout_context=build_layout_context(markdown),
            config=RAGChunkingConfig(max_chars=48, min_chunk_chars=0),
        )
        chunks = list(result.chunks)

        theorem_owner_chunks = [
            chunk for chunk in chunks if 45 in chunk["statement_indices"]
        ]
        self.assertEqual(len(theorem_owner_chunks), 2)
        self.assertTrue(any(theorem in chunk["text"] for chunk in theorem_owner_chunks))
        self.assertTrue(any(proof in chunk["text"] for chunk in theorem_owner_chunks))
        for lemma in lemmas:
            lemma_chunk = next(chunk for chunk in chunks if lemma in chunk["text"])
            self.assertNotIn(45, lemma_chunk["statement_indices"])
        self.assertEqual(
            result.location_diagnostics.canonical_location_count,
            6,
        )
        self.assertEqual(result.location_diagnostics.protected_span_count, 6)
        self.assertEqual(result.location_diagnostics.unlocated_row_count, 0)

    def test_ineligible_atom_does_not_protect_or_associate(self) -> None:
        markdown = "A best-effort estimate is present but explicitly ineligible."
        record = make_rag_statement_source_record(
            statement_index=53,
            statement_text="Different extracted text.",
            statement_location=_location_evidence(
                _text_location(
                    source_kind="statement",
                    span=TextSpan(2, 28),
                    atomic_chunk_protection=False,
                ),
            ),
        )

        chunks = build_rag_chunks(
            markdown,
            [record],
            layout_context=build_layout_context(markdown),
            max_chars=20,
            min_chunk_chars=0,
        )

        self.assertTrue(all(chunk["statement_indices"] == [] for chunk in chunks))

    def test_canonical_span_ignores_its_partial_geometry_snapshot(self) -> None:
        markdown = "Canonical statement with partial geometry."
        span = TextSpan(0, len(markdown))
        geometry_span = TextSpan(
            markdown.index("statement"),
            markdown.index("statement") + len("statement"),
        )
        evidence_location = _text_location(
            source_kind="statement",
            span=span,
            role="canonical",
            atomic_chunk_protection=True,
        )
        record = make_rag_statement_source_record(
            statement_index=55,
            statement_text=markdown,
            markdown_start_offset=span.start,
            markdown_end_offset=span.end,
            statement_location=StatementLocationEvidence(
                text_locations=(evidence_location,),
                geometry_slices=(
                    GeometrySlice(
                        text_location_index=0,
                        span=geometry_span,
                        pdf_regions=(AppPdfRegion(page_index=7, bbox_2d=(1, 2, 3, 4)),),
                        line_regions=(
                            AppLineRegion(
                                page_index=7,
                                bbox_2d=(1, 2, 3, 4),
                                global_line_index=7,
                            ),
                        ),
                    ),
                ),
            ),
        )

        metadata = ParsedStatementMetadata.from_record(
            record,
            document_markdown=markdown,
        )

        self.assertEqual(len(metadata.protected_atoms), 1)
        projected = metadata.protected_atoms[0]
        self.assertEqual(projected.span, span)
        self.assertEqual(projected.role, "canonical")
        self.assertFalse(hasattr(projected, "pdf_regions"))
        self.assertFalse(hasattr(projected, "line_regions"))

    def test_accepted_product_range_remains_atomic_despite_text_diagnostic(
        self,
    ) -> None:
        markdown = "Lemma 7. Different current Markdown text."
        record = make_rag_statement_source_record(
            statement_index=7,
            statement_text="Lemma 7. Original canonical statement text.",
            markdown_start_offset=0,
            markdown_end_offset=len(markdown),
            statement_location=_location_evidence(
                _text_location(
                    source_kind="statement",
                    span=TextSpan(0, len(markdown)),
                    atomic_chunk_protection=True,
                ),
            ),
        )

        metadata = ParsedStatementMetadata.from_record(
            record,
            document_markdown=markdown,
        )

        self.assertFalse(metadata.statement_span_validation.accepted)
        self.assertEqual(metadata.statement_span, TextSpan(0, len(markdown)))
        self.assertEqual(len(metadata.protected_atoms), 1)
        self.assertEqual(metadata.protected_atoms[0].role, "canonical")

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

    def test_accepted_near_equivalent_statement_remains_atomic(self) -> None:
        ocr_statement = (
            r"Example 5.2.15. Let \underline {{a}}^{\prime} be the chosen object."
        )
        extracted_statement = (
            r"Example 5.2.15. Let \underline {{a}}^\prime be the chosen object."
        )
        record = make_statement_record(
            statement_index=5215,
            statement_type="Example",
            author_label="5.2.15",
            statement_text=extracted_statement,
            markdown_start_offset=0,
            markdown_end_offset=len(ocr_statement),
        )

        chunks = build_rag_chunks(
            ocr_statement,
            [record],
            layout_context=build_layout_context(ocr_statement),
            max_chars=20,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["statement_indices"], [5215])
        self.assertTrue(chunks[0]["oversized"])

    def test_build_rag_chunks_trusts_accepted_ocr_spaced_latex_range(self) -> None:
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
        self.assertEqual(chunks[0]["statement_indices"], [1])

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
        self.assertEqual(manifest["skipped_count"], 2)
        self.assertEqual(
            manifest["match_kind_counts"],
            {
                "exact": 1,
                "compact_whitespace": 1,
                "fuzzy": 1,
                "partial": 1,
                "mismatch": 1,
                "invalid_offsets": 0,
            },
        )
        self.assertEqual(
            [
                (item["statement_index"], item["kind"])
                for item in manifest["skipped_examples"]
            ],
            [(4, "partial"), (5, "mismatch")],
        )
        self.assertEqual(result.chunks[0]["statement_indices"], [1, 2, 3, 4, 5])
        self.assertEqual(result.chunker.version, "5")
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
                markdown_start_offset=0,
                markdown_end_offset=len(markdown),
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
                    markdown_start_offset=0,
                    markdown_end_offset=len(markdown),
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
                markdown_start_offset=0,
                markdown_end_offset=len(markdown),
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
