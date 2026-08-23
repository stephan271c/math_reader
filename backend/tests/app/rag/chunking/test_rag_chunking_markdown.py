from __future__ import annotations

import unittest

from app.rag.chunking.contracts import RAGChunkingConfig
from app.rag.chunking.rag_chunking import build_rag_chunks
from tests.app.rag.chunking.rag_chunking_scenarios import (
    build_layout_context,
    make_statement_record,
)


def assert_span_is_atomic(chunks: list[dict], start: int, end: int) -> None:
    for chunk in chunks:
        chunk_start = chunk["markdown_start_offset"]
        chunk_end = chunk["markdown_end_offset"]
        if chunk_start < end and chunk_end > start:
            assert chunk_start <= start
            assert chunk_end >= end


def _statement_parts(chunk: dict, statement_index: int) -> list[str] | None:
    return next(
        (
            membership["parts"]
            for membership in chunk["statement_part_memberships"]
            if membership["statement_index"] == statement_index
        ),
        None,
    )


class TestRagMarkdownChunking(unittest.TestCase):
    def test_rag_chunking_config_validates_values(self) -> None:
        invalid_values = [
            ("max_chars", {"max_chars": 0}, r"max_chars must be positive"),
            (
                "min_chunk_chars",
                {"min_chunk_chars": -1},
                r"min_chunk_chars must be non-negative",
            ),
        ]
        for field_name, kwargs, expected_message in invalid_values:
            with self.subTest(field_name=field_name, value=kwargs[field_name]):
                with self.assertRaisesRegex(ValueError, expected_message):
                    RAGChunkingConfig(**kwargs)

        invalid_types = [
            ("max_chars", {"max_chars": True}, r"max_chars must be an int"),
            ("max_chars", {"max_chars": "250"}, r"max_chars must be an int"),
            (
                "min_chunk_chars",
                {"min_chunk_chars": 1.5},
                r"min_chunk_chars must be an int",
            ),
            (
                "min_chunk_chars",
                {"min_chunk_chars": False},
                r"min_chunk_chars must be an int",
            ),
        ]
        for field_name, kwargs, expected_message in invalid_types:
            with self.subTest(field_name=field_name, value=kwargs[field_name]):
                with self.assertRaisesRegex(TypeError, expected_message):
                    RAGChunkingConfig(**kwargs)

    def test_rag_chunking_config_serializes_plan_config(self) -> None:
        config = RAGChunkingConfig(max_chars=250, min_chunk_chars=25)

        self.assertEqual(
            config.to_plan_config(),
            {"max_chars": 250, "min_chunk_chars": 25},
        )

    def test_build_rag_chunks_allows_blank_text_without_statements(self) -> None:
        self.assertEqual(
            build_rag_chunks(
                "   ",
                [],
                layout_context=build_layout_context("   "),
                max_chars=100,
                min_chunk_chars=0,
            ),
            [],
        )
        self.assertEqual(
            build_rag_chunks(
                "   ",
                [],
                layout_context=build_layout_context("   "),
                max_chars=100,
                min_chunk_chars=0,
            ),
            [],
        )

    def test_build_rag_chunks_validates_scalar_config(self) -> None:
        for kwargs, expected_message in [
            ({"max_chars": 0, "min_chunk_chars": 0}, r"max_chars must be positive"),
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, expected_message):
                    build_rag_chunks(
                        "Some text.",
                        [],
                        layout_context=build_layout_context("Some text."),
                        **kwargs,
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
            [],
            layout_context=build_layout_context(markdown),
            max_chars=110,
            min_chunk_chars=30,
        )

        self.assertGreater(len(chunks), 1)
        assert_span_is_atomic(
            chunks,
            markdown.index(inline_math),
            markdown.index(inline_math) + len(inline_math),
        )
        assert_span_is_atomic(
            chunks,
            markdown.index(display_math),
            markdown.index(display_math) + len(display_math),
        )

    def test_build_rag_chunks_keeps_oversized_atomic_statement_and_math(self) -> None:
        statement = (
            "Theorem. "
            "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
            "nu xi omicron pi rho sigma tau upsilon phi chi psi omega."
        )
        display_math = (
            "$$\na_1 + a_2 + a_3 + a_4 + a_5 + a_6 + a_7 + a_8 + a_9 + a_10 = b\n$$"
        )
        markdown = f"{statement}\n\n{display_math}"
        statement_record = make_statement_record(
            statement_index=42,
            statement_text=statement,
            markdown_start_offset=0,
            markdown_end_offset=len(statement),
        )

        chunks = build_rag_chunks(
            markdown,
            [statement_record],
            layout_context=build_layout_context(markdown),
            max_chars=40,
            min_chunk_chars=0,
        )

        statement_chunk = next(
            chunk for chunk in chunks if _statement_parts(chunk, 42) is not None
        )
        self.assertGreater(len(statement_chunk["text"]), 40)
        self.assertEqual(statement_chunk["text"], statement)

        math_chunk = next(chunk for chunk in chunks if display_math in chunk["text"])
        self.assertGreater(len(math_chunk["text"]), 40)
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
            [],
            layout_context=build_layout_context(markdown),
            max_chars=105,
            min_chunk_chars=0,
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any(chunk["text"].startswith("## Second") for chunk in chunks))

    def test_build_rag_chunks_emits_only_minimal_location_fields(self) -> None:
        markdown = "alpha\nbeta gamma\nthird"

        chunks = build_rag_chunks(
            markdown,
            [],
            layout_context=build_layout_context(markdown),
            max_chars=100,
            min_chunk_chars=0,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], markdown)
        self.assertIn("search_text", chunks[0])
        self.assertIn("alpha", chunks[0]["search_text"])
        self.assertEqual(chunks[0]["markdown_start_offset"], 0)
        self.assertEqual(chunks[0]["markdown_end_offset"], len(markdown))
        self.assertEqual(
            set(chunks[0]),
            {
                "chunk_id",
                "text",
                "search_text",
                "markdown_start_offset",
                "markdown_end_offset",
                "statement_part_memberships",
            },
        )

    def test_build_rag_chunks_emits_lines_for_aligned_multiline_statement(
        self,
    ) -> None:
        statement = "Theorem 2.1. First line.\nSecond line."
        markdown = f"Preface line.\n\n{statement}\n\nTail line."
        statement_start = markdown.index(statement)
        statement_end = statement_start + len(statement)
        statement_record = make_statement_record(
            statement_index=21,
            statement_text=statement,
            markdown_start_offset=statement_start,
            markdown_end_offset=statement_end,
        )

        chunks = build_rag_chunks(
            markdown,
            [statement_record],
            layout_context=build_layout_context(markdown),
            max_chars=20,
            min_chunk_chars=0,
        )

        statement_chunk = next(
            chunk for chunk in chunks if _statement_parts(chunk, 21) is not None
        )
        self.assertEqual(markdown[statement_end], "\n")
        self.assertEqual(statement_chunk["markdown_start_offset"], statement_start)
        self.assertEqual(statement_chunk["markdown_end_offset"], statement_end)
        self.assertEqual(_statement_parts(statement_chunk, 21), ["statement"])

    def test_build_rag_chunks_emits_lines_for_separate_statement_and_proof_atoms(
        self,
    ) -> None:
        statement = "Theorem 2.1. First line.\nSecond line."
        proof = "Proof. First step.\nSecond step."
        markdown = f"Preface line.\n\n{statement}\n{proof}\n\nTail line."
        statement_start = markdown.index(statement)
        statement_end = statement_start + len(statement)
        proof_start = markdown.index(proof)
        proof_end = proof_start + len(proof)
        statement_record = make_statement_record(
            statement_index=22,
            statement_text=statement,
            markdown_start_offset=statement_start,
            markdown_end_offset=statement_end,
            proof_text=proof,
            proof_markdown_start_offset=proof_start,
            proof_markdown_end_offset=proof_end,
        )

        chunks = build_rag_chunks(
            markdown,
            [statement_record],
            layout_context=build_layout_context(markdown),
            max_chars=20,
            min_chunk_chars=0,
        )

        owner_chunks = [
            chunk for chunk in chunks if _statement_parts(chunk, 22) is not None
        ]
        self.assertEqual(len(owner_chunks), 2)
        statement_chunk, proof_chunk = owner_chunks
        self.assertEqual(statement_chunk["markdown_start_offset"], statement_start)
        self.assertEqual(statement_chunk["markdown_end_offset"], statement_end)
        self.assertEqual(_statement_parts(statement_chunk, 22), ["statement"])
        self.assertEqual(proof_chunk["markdown_start_offset"], proof_start)
        self.assertGreaterEqual(proof_chunk["markdown_end_offset"], proof_end)
        self.assertEqual(_statement_parts(proof_chunk, 22), ["proof"])

    def test_statement_record_order_does_not_change_rag_output(self) -> None:
        statements = [
            "Theorem one has a short conclusion.",
            "Lemma two supplies the supporting fact.",
            "Corollary three finishes the argument.",
        ]
        markdown = "\n\n".join(statements)
        records = []
        for statement_index, statement in zip((30, 10, 20), statements, strict=True):
            start = markdown.index(statement)
            records.append(
                make_statement_record(
                    statement_index=statement_index,
                    statement_text=statement,
                    markdown_start_offset=start,
                    markdown_end_offset=start + len(statement),
                )
            )
        layout_context = build_layout_context(markdown)

        forward = build_rag_chunks(
            markdown,
            records,
            layout_context=layout_context,
            max_chars=55,
            min_chunk_chars=0,
        )
        shuffled = build_rag_chunks(
            markdown,
            [records[2], records[0], records[1]],
            layout_context=layout_context,
            max_chars=55,
            min_chunk_chars=0,
        )

        self.assertEqual(shuffled, forward)
