import unittest
from dataclasses import asdict, fields

import doc_processing.markdown.structure as markdown_structure
from doc_processing.markdown.splitting import parse_markdown_text
from doc_processing.markdown.planning import (
    ChunkSpan,
    ProtectedSpan,
    build_chunk_plan,
    build_logical_block_spans,
    collect_markdown_blocks,
    collect_fence_spans,
    collect_math_spans,
    merge_under_minimum_spans,
    parse_markdown_structure,
    plan_chunk_spans,
    split_text_with_protected_block_spans,
)


class MarkdownPlanningTests(unittest.TestCase):
    def test_structure_collects_headings_blocks_and_boundaries_outside_fences(
        self,
    ) -> None:
        markdown = "\n".join(
            [
                "# Title",
                "",
                "First paragraph. Second sentence.",
                "",
                "```python",
                "# not a heading",
                "fake. sentence.",
                "```",
                "",
                "Setext Title",
                "------------",
                "Body text.",
                "",
            ]
        )

        structure = parse_markdown_structure(markdown)

        headings = [block for block in structure.blocks if block.kind == "heading"]
        self.assertEqual(
            [(block.heading_level, block.heading_text) for block in headings],
            [(1, "Title"), (2, "Setext Title")],
        )
        self.assertEqual(
            [block.kind for block in structure.blocks],
            ["heading", "paragraph", "fence", "heading", "paragraph"],
        )
        fake_heading_start = markdown.index("# not a heading")
        self.assertNotIn(fake_heading_start, structure.boundary_positions["heading"])
        fake_sentence_boundary = markdown.index("sentence.") + len("sentence. ")
        self.assertNotIn(
            fake_sentence_boundary, structure.boundary_positions["sentence"]
        )

    def test_fence_spans_match_commonmark_rules(self) -> None:
        markdown = "\n".join(
            [
                "> ```python",
                "> quoted fence",
                "> ```",
                "",
                "    ```python",
                "not fenced",
                "    ```",
                "",
            ]
        )

        spans = collect_fence_spans(markdown)

        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].kind, "fence")
        self.assertEqual(
            markdown[spans[0].start : spans[0].end].splitlines()[0],
            "> ```python",
        )
        self.assertNotIn("not fenced", markdown[spans[0].start : spans[0].end])

    def test_adjacent_fences_remain_distinct_blocks_and_chunks(self) -> None:
        markdown = "```\n" + ("a" * 10) + "\n```\n```\n" + ("b" * 10) + "\n```"

        fence_spans = collect_fence_spans(markdown)
        fence_blocks = [
            block
            for block in collect_markdown_blocks(markdown)
            if block.kind == "fence"
        ]
        chunks = split_text_with_protected_block_spans(
            markdown,
            max(block.end - block.start for block in fence_blocks),
        )

        self.assertEqual(len(fence_spans), 2)
        self.assertEqual(len(fence_blocks), 2)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(
            all(markdown[chunk.start : chunk.end] == chunk.text for chunk in chunks)
        )
        self.assertFalse(any(chunk.is_protected for chunk in chunks))

    def test_chunk_plan_can_split_adjacent_fenced_blocks(self) -> None:
        markdown = "```\n" + ("a" * 10) + "\n```\n```\n" + ("b" * 10) + "\n```"

        plan = build_chunk_plan(markdown, max_chars=19)

        self.assertEqual(len(plan.spans), 2)
        self.assertEqual([span.start for span in plan.spans], [0, 19])
        self.assertTrue(all(not span.oversized for span in plan.spans))
        self.assertTrue(all(span.end - span.start <= 19 for span in plan.spans))
        self.assertIn("aaaaaaaaaa", markdown[plan.spans[0].start : plan.spans[0].end])
        self.assertIn("bbbbbbbbbb", markdown[plan.spans[1].start : plan.spans[1].end])

    def test_section_dataclass_asdict_has_no_structure_back_reference(self) -> None:
        section = parse_markdown_text("# H\nBody\n")[0]

        serialized = asdict(section)

        self.assertNotIn("_structure", serialized)
        self.assertNotIn("_structure", {field.name for field in fields(section)})
        self.assertEqual(serialized["heading"], "H")

    def test_math_spans_skip_escaped_dollars_and_fenced_blocks(self) -> None:
        markdown = "\n".join(
            [
                r"Escaped dollar \$x$ is not math, but $a+b$ is.",
                "```",
                "$inside_fence$",
                "```",
                "$$",
                "E = mc^2",
                "$$",
                "",
            ]
        )
        fence_spans = collect_fence_spans(markdown)

        math_spans = collect_math_spans(markdown, excluded=fence_spans)

        self.assertEqual(
            [span.kind for span in math_spans],
            ["inline_math", "display_math"],
        )
        self.assertEqual(markdown[math_spans[0].start : math_spans[0].end], "$a+b$")
        self.assertIn("E = mc^2", markdown[math_spans[1].start : math_spans[1].end])
        self.assertTrue(
            all(
                "$inside_fence$" not in markdown[span.start : span.end]
                for span in math_spans
            )
        )

    def test_planner_prefers_heading_boundaries(self) -> None:
        markdown = "\n".join(
            [
                "# First",
                "",
                "Paragraph one carries enough text to make splitting useful.",
                "",
                "## Second",
                "",
                "Paragraph two also carries enough text to choose a section break.",
                "",
                "## Third",
                "",
                "Paragraph three closes the document.",
                "",
            ]
        )
        structure = parse_markdown_structure(markdown)

        spans = plan_chunk_spans(
            markdown,
            max_chars=95,
            min_chunk_chars=0,
            boundary_positions=structure.boundary_positions,
            protected_spans=structure.protected_spans,
        )

        self.assertGreaterEqual(len(spans), 2)
        self.assertTrue(
            any(
                markdown[span.start : span.end].startswith("## Second")
                for span in spans
            )
        )

    def test_planner_avoids_protected_spans_and_marks_oversized_units(self) -> None:
        protected_text = "Protected " + " ".join(f"token{i}" for i in range(20))
        markdown = f"Intro paragraph.\n\n{protected_text}\n\nTail paragraph."
        protected_start = markdown.index(protected_text)
        protected_end = protected_start + len(protected_text)
        structure = parse_markdown_structure(
            markdown,
            extra_protected_spans=[
                ProtectedSpan(protected_start, protected_end, "statement")
            ],
        )

        spans = plan_chunk_spans(
            markdown,
            max_chars=50,
            min_chunk_chars=0,
            boundary_positions=structure.boundary_positions,
            protected_spans=structure.protected_spans,
        )

        overlapping = [
            span
            for span in spans
            if span.start < protected_end and span.end > protected_start
        ]
        self.assertEqual(len(overlapping), 1)
        self.assertLessEqual(overlapping[0].start, protected_start)
        self.assertGreaterEqual(overlapping[0].end, protected_end)
        self.assertTrue(overlapping[0].oversized)

    def test_merge_under_minimum_spans_trims_and_combines_small_neighbors(self) -> None:
        text = "  aa\n\nbbb  "

        merged = merge_under_minimum_spans(
            text,
            [ChunkSpan(0, 4), ChunkSpan(4, len(text))],
            max_chars=20,
            min_chunk_chars=5,
        )

        self.assertEqual(merged, [ChunkSpan(2, 9)])

    def test_structure_sections_preserve_legacy_heading_offsets(self) -> None:
        markdown = "\n".join(
            [
                "---",
                "title: Test",
                "---",
                "# Title",
                "Body one.",
                "",
                "```",
                "# not a heading",
                "```",
                "",
                "Setext Title",
                "------------",
                "Body two.",
                "",
            ]
        )

        sections = parse_markdown_structure(markdown).sections

        self.assertEqual(
            [(section.heading, section.level) for section in sections],
            [("", 1), ("Title", 1), ("Setext Title", 2)],
        )
        self.assertTrue(sections[0].source_text.startswith("---\ntitle: Test\n---"))
        self.assertIn("# not a heading", sections[1].text)
        for section in sections:
            self.assertEqual(
                markdown[section.source_start : section.source_end],
                section.source_text,
            )

    def test_logical_block_spans_group_theorem_proof_units_in_planning(self) -> None:
        markdown = "\n\n".join(
            [
                "Theorem 1. Statement.",
                "Proof. Work.\nMore work. \u220e",
                "Unrelated paragraph.",
            ]
        )

        blocks = build_logical_block_spans(markdown, limit=1000)

        self.assertEqual(len(blocks), 2)
        self.assertTrue(blocks[0].is_protected)
        self.assertIn("Theorem 1. Statement.", blocks[0].text)
        self.assertIn("Proof. Work.", blocks[0].text)
        self.assertEqual(
            (blocks[1].text, blocks[1].is_protected), ("Unrelated paragraph.", False)
        )
        self.assertTrue(
            all(markdown[block.start : block.end] == block.text for block in blocks)
        )

    def test_logical_block_spans_use_scan_derived_block_kinds(self) -> None:
        markdown = "\n".join(
            [
                "---",
                "title: Theorem 1. Not a theorem",
                'fake: "# Not a heading"',
                "---",
                "",
                "# Real Heading",
                "",
                "```python",
                "# Not a heading",
                "---",
                "Theorem 2. Not a theorem.",
                "Proof. Not a proof.",
                "```",
                "",
                "Theorem 3. Real statement.",
                "",
                "Proof. Real proof. \u220e",
                "",
            ]
        )

        structure = parse_markdown_structure(markdown)
        logical_blocks = build_logical_block_spans(
            markdown,
            structure=structure,
            limit=1000,
        )

        self.assertEqual(
            [block.kind for block in structure.blocks],
            ["front_matter", "heading", "fence", "paragraph", "paragraph"],
        )
        self.assertEqual(
            [section.heading for section in structure.sections], ["", "Real Heading"]
        )
        self.assertEqual(
            [(block.kind, block.is_protected) for block in logical_blocks],
            [
                ("front_matter", False),
                ("heading", False),
                ("fence", True),
                ("paragraph", True),
            ],
        )
        self.assertEqual(
            sum(
                block.is_protected
                and "Theorem 3. Real statement." in block.text
                and "Proof. Real proof." in block.text
                for block in logical_blocks
            ),
            1,
        )
        self.assertFalse(
            any(
                block.kind == "paragraph" and "Theorem 2. Not a theorem." in block.text
                for block in logical_blocks
            )
        )
        self.assertTrue(
            all(
                markdown[block.start : block.end] == block.text
                for block in logical_blocks
            )
        )

    def test_structure_module_does_not_export_section_context_registry(self) -> None:
        section = parse_markdown_text("# H\nBody\n")[0]

        self.assertFalse(hasattr(markdown_structure, "get_section_structure_context"))
        self.assertFalse(
            hasattr(markdown_structure, "register_section_structure_context")
        )
        self.assertNotIn("_structure", asdict(section))


if __name__ == "__main__":
    unittest.main()
