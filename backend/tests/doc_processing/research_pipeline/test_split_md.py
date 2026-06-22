import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import doc_processing.markdown.parsing as markdown_parsing
import doc_processing.markdown.splitting as split_md


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class SplitMarkdownTests(unittest.TestCase):
    def test_parse_markdown_text_matches_file_parser(self) -> None:
        content = "\n".join(["Intro", "# One", "Body1", "## Two", "Body2", ""])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "doc.md"
            path.write_text(content, encoding="utf-8")
            from_file = split_md.parse_markdown(path)
        from_text = split_md.parse_markdown_text(content)
        self.assertEqual(from_text, from_file)

    def test_parse_atx_headings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "doc.md"
            path.write_text("Intro\n# One\nBody1\n## Two\nBody2\n", encoding="utf-8")
            sections = split_md.parse_markdown(path)

        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[1].heading, "One")
        self.assertEqual(sections[1].level, 1)
        self.assertEqual(sections[1].text, "Body1")
        self.assertEqual(sections[2].heading, "Two")
        self.assertEqual(sections[2].level, 2)
        self.assertEqual(sections[2].text, "Body2")

    def test_parse_atx_heading_with_leading_spaces(self) -> None:
        sections = split_md.parse_markdown_text("   # Heading\nBody\n")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading, "Heading")
        self.assertEqual(sections[0].level, 1)
        self.assertEqual(sections[0].text, "Body")

    def test_parse_atx_heading_trims_optional_closing_hashes(self) -> None:
        sections = split_md.parse_markdown_text("### Title ###\nBody\n")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading, "Title")
        self.assertEqual(sections[0].level, 3)
        self.assertEqual(sections[0].text, "Body")

    def test_parse_setext_headings(self) -> None:
        content = "\n".join(
            [
                "Preface",
                "",
                "Main Title",
                "==========",
                "Body1",
                "",
                "Sub Title",
                "----------",
                "Body2",
                "",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "doc.md"
            path.write_text(content, encoding="utf-8")
            sections = split_md.parse_markdown(path)

        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[1].heading, "Main Title")
        self.assertEqual(sections[1].level, 1)
        self.assertEqual(sections[2].heading, "Sub Title")
        self.assertEqual(sections[2].level, 2)

    def test_parse_keeps_yaml_front_matter(self) -> None:
        content = "\n".join(["---", "title: Test", "---", "# Heading", "Body", ""])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "doc.md"
            path.write_text(content, encoding="utf-8")
            sections = split_md.parse_markdown(path)

        self.assertEqual(sections[0].heading, "")
        self.assertTrue(sections[0].text.startswith("---\ntitle: Test\n---"))
        self.assertEqual(sections[1].heading, "Heading")

    def test_parse_ignores_setext_inside_fence(self) -> None:
        content = "\n".join(["```", "Not a heading", "=============", "```", ""])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "doc.md"
            path.write_text(content, encoding="utf-8")
            sections = split_md.parse_markdown(path)

        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading, "")
        self.assertIn("Not a heading", sections[0].text)
        self.assertIn("=============", sections[0].text)

    def test_parse_ignores_atx_inside_fence(self) -> None:
        content = "\n".join(
            ["```", "# not heading", "```", "# real heading", "body", ""]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "doc.md"
            path.write_text(content, encoding="utf-8")
            sections = split_md.parse_markdown(path)

        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0].heading, "")
        self.assertIn("# not heading", sections[0].text)
        self.assertEqual(sections[1].heading, "real heading")

    def test_parse_ignores_atx_inside_lazy_blockquote_fence(self) -> None:
        content = "\n".join(
            [" > ```", "# fake heading", "> ```", "# real heading", "body", ""]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "doc.md"
            path.write_text(content, encoding="utf-8")
            sections = split_md.parse_markdown(path)

        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0].heading, "")
        self.assertIn("# fake heading", sections[0].text)
        self.assertEqual(sections[1].heading, "real heading")
        self.assertEqual(sections[1].text, "body")

    def test_opening_fence_accepts_up_to_three_leading_spaces_only(self) -> None:
        self.assertEqual(markdown_parsing.opening_fence("   ```python"), ("`", 3))
        self.assertIsNone(markdown_parsing.opening_fence("\t~~~"))
        self.assertIsNone(markdown_parsing.opening_fence("   \t~~~"))
        self.assertIsNone(markdown_parsing.opening_fence("    ```python"))

    def test_opening_backtick_fence_rejects_backtick_in_info_string(self) -> None:
        self.assertIsNone(markdown_parsing.opening_fence("```lang`oops"))
        self.assertEqual(markdown_parsing.opening_fence("```python"), ("`", 3))

    def test_closing_fence_rejects_more_than_three_leading_spaces(self) -> None:
        self.assertTrue(markdown_parsing.is_closing_fence("   ```", "`", 3))
        self.assertFalse(markdown_parsing.is_closing_fence("    ```", "`", 3))

    def test_split_sections_split_body_uses_metadata_without_repeated_heading(
        self,
    ) -> None:
        markdown = "## REFERENCES\n\n" + "\n\n".join(
            f"[{idx}] reference text number {idx} with enough words to force section splitting."
            for idx in range(1, 5)
        )
        structure = split_md.parse_markdown_structure(markdown)
        chunks = split_md.split_markdown_structure_to_chunks(
            structure,
            limit=95,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                markdown[chunk.source_start : chunk.source_end] == chunk.source_text
                for chunk in chunks
            )
        )
        self.assertEqual(chunks[1].metadata["section_heading"], "REFERENCES")
        self.assertEqual(chunks[1].metadata["section_level"], 2)
        self.assertTrue(chunks[1].source_text.startswith("["))
        self.assertNotIn("## REFERENCES", chunks[1].source_text)

    def test_split_sections_preserves_source_offsets_for_mixed_markdown(self) -> None:
        markdown = "\n\n".join(
            [
                "# Section",
                "Theorem 1. Statement with enough detail to keep it meaningful.",
                "Proof. The proof carries several words and then closes. \u220e",
                "```python\nprint('kept together')\n```",
                "$$\nx^2 + y^2 = z^2\n$$",
                "A normal paragraph follows with enough text to participate in chunking.",
            ]
        )

        structure = split_md.parse_markdown_structure(markdown)
        chunks = split_md.split_markdown_structure_to_chunks(
            structure,
            limit=95,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                markdown[chunk.source_start : chunk.source_end] == chunk.source_text
                for chunk in chunks
            )
        )
        self.assertTrue(any("Theorem 1." in chunk.source_text for chunk in chunks))
        self.assertTrue(
            any("print('kept together')" in chunk.source_text for chunk in chunks)
        )

    def test_split_sections_use_resolved_source_text(self) -> None:
        cases = [
            {
                "name": "empty",
                "heading": "",
                "level": 1,
                "body": "",
                "expected": "",
            },
            {
                "name": "heading_only",
                "heading": "Title",
                "level": 2,
                "body": "",
                "expected": "## Title",
            },
            {
                "name": "body_only",
                "heading": "",
                "level": 1,
                "body": "Body",
                "expected": "Body",
            },
            {
                "name": "heading_and_body",
                "heading": "Title",
                "level": 3,
                "body": "Body",
                "expected": "### Title\n\nBody",
            },
            {
                "name": "clamps_high_heading_level",
                "heading": "Deep",
                "level": 9,
                "body": "Body",
                "expected": "###### Deep\n\nBody",
            },
            {
                "name": "clamps_low_heading_level",
                "heading": "Low",
                "level": 0,
                "body": "Body",
                "expected": "# Low\n\nBody",
            },
        ]

        for case in cases:
            with self.subTest(case["name"]):
                expected = case["expected"]
                structure = split_md.MarkdownStructure(
                    text=expected,
                    lines=[],
                    blocks=[],
                    sections=[
                        split_md.Section(
                            heading=case["heading"],
                            level=case["level"],
                            text=case["body"],
                            source_start=0,
                            source_end=len(expected),
                            body_start=len(expected),
                            body_end=len(expected),
                            source_text=None,
                        )
                    ],
                    boundary_positions={},
                    protected_spans=[],
                )

                chunks = split_md.split_markdown_structure_to_chunks(
                    structure,
                    limit=100,
                )

                self.assertEqual(
                    [chunk.source_text for chunk in chunks],
                    [expected] if expected else [],
                )
                for chunk in chunks:
                    self.assertEqual(chunk.source_start, 0)
                    self.assertEqual(chunk.source_end, len(expected))

    def test_section_renders_and_resolves_source_text(self) -> None:
        section = split_md.Section(
            heading="  Title  ",
            level=8,
            text="Body",
            source_text=None,
        )

        self.assertEqual(section.heading_prefix, "###### Title")
        self.assertEqual(section.render(), "###### Title\n\nBody")
        self.assertEqual(section.render(body_override="Other"), "###### Title\n\nOther")
        self.assertEqual(section.resolved_source_text, "###### Title\n\nBody")

        source_section = split_md.Section(
            heading="Title",
            level=2,
            text="Body",
            source_text="source wins",
        )

        self.assertEqual(source_section.resolved_source_text, "source wins")

    def test_split_markdown_structure_to_chunks_uses_canonical_context(self) -> None:
        fenced_body = "\n".join(
            [
                "```python",
                "# Fake Heading",
                "Fake Setext",
                "===========",
                "---",
                "Theorem 1. Not a theorem.",
                "Proof. Not a proof.",
                "```",
            ]
        )
        markdown = "\n".join(
            [
                "---",
                "title: Fake Front Matter Heading",
                "---",
                "# Real Heading",
                "Intro paragraph with enough words to participate in splitting.",
                "",
                fenced_body,
                "",
                "Theorem 2. Real statement.",
                "",
                "Proof. Real proof. \u220e",
                "",
                "Tail paragraph with enough words to require another chunk.",
                "",
            ]
        )
        structure = split_md.parse_markdown_structure(markdown)

        chunks = split_md.split_markdown_structure_to_chunks(
            structure,
            limit=85,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                markdown[chunk.source_start : chunk.source_end] == chunk.source_text
                for chunk in chunks
            )
        )
        self.assertFalse(
            any(chunk.source_text.startswith("# Fake Heading") for chunk in chunks)
        )
        self.assertEqual(
            sum("Theorem 2. Real statement." in chunk.source_text for chunk in chunks),
            1,
        )
        theorem_chunk = next(
            chunk
            for chunk in chunks
            if "Theorem 2. Real statement." in chunk.source_text
        )
        self.assertIn("Proof. Real proof.", theorem_chunk.source_text)
        fenced_chunks = [
            chunk
            for chunk in chunks
            if "Theorem 1. Not a theorem." in chunk.source_text
        ]
        self.assertEqual(len(fenced_chunks), 1)
        self.assertIn("```python", fenced_chunks[0].source_text)
        self.assertIn("```", fenced_chunks[0].source_text.splitlines()[-1])

    def test_parse_setext_heading_offsets_match_source(self) -> None:
        markdown = "Preface\n\nMain Title\n==========\nBody\n"
        sections = split_md.parse_markdown_text(markdown)

        self.assertEqual(sections[1].heading, "Main Title")
        self.assertEqual(
            markdown[sections[1].source_start : sections[1].source_end],
            sections[1].source_text,
        )
        self.assertEqual(
            markdown[sections[1].body_start : sections[1].body_end].strip("\n"), "Body"
        )

    def test_parse_yaml_front_matter_offsets_match_source(self) -> None:
        markdown = "---\ntitle: Test\n---\n# Heading\nBody\n"
        sections = split_md.parse_markdown_text(markdown)

        self.assertEqual(sections[0].heading, "")
        self.assertEqual(
            markdown[sections[0].source_start : sections[0].source_end],
            sections[0].source_text,
        )
        self.assertTrue(sections[0].source_text.startswith("---\ntitle: Test\n---"))

    def test_split_rejects_non_empty_section_with_invalid_source_offsets(
        self,
    ) -> None:
        markdown = "# Bad\n\nBody\n"
        structure = split_md.MarkdownStructure(
            text=markdown,
            lines=[],
            blocks=[],
            sections=[
                split_md.Section(
                    heading="Bad",
                    level=1,
                    text="Body",
                    source_start=2,
                    source_end=2,
                    body_start=2,
                    body_end=2,
                    source_text="Body",
                )
            ],
            boundary_positions={},
            protected_spans=[],
        )

        with self.assertRaisesRegex(
            ValueError,
            r"Bad.*source_start=2.*source_end=2.*source_text_len=4",
        ):
            split_md.split_markdown_structure_to_chunks(structure, limit=100)

    def test_split_rejects_non_empty_section_with_mismatched_source_slice(
        self,
    ) -> None:
        markdown = "# Mismatch\n\nActual body\n"
        structure = split_md.MarkdownStructure(
            text=markdown,
            lines=[],
            blocks=[],
            sections=[
                split_md.Section(
                    heading="Mismatch",
                    level=1,
                    text="Actual body",
                    source_start=0,
                    source_end=len("Actual body"),
                    body_start=0,
                    body_end=len("Actual body"),
                    source_text="Actual body",
                )
            ],
            boundary_positions={},
            protected_spans=[],
        )

        with self.assertRaisesRegex(
            ValueError,
            r"Mismatch.*source_start=0.*source_end=11.*source_text_len=11",
        ):
            split_md.split_markdown_structure_to_chunks(structure, limit=100)

    def test_write_markdown_chunks_preserves_final_line_trailing_spaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "out"
            chunk = split_md.SplitChunk(
                source_text="line with hard break  ",
                source_start=0,
                source_end=len("line with hard break  "),
                metadata={},
            )
            paths = split_md.write_markdown_chunks([chunk], output_dir, "doc")
            self.assertEqual(len(paths), 1)
            contents = paths[0].read_text(encoding="utf-8")
        self.assertEqual(contents, "line with hard break  \n")

    def test_cli_dry_run_does_not_write_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            input_path = tmp_path / "input.md"
            output_dir = tmp_path / "out"
            input_path.write_text("# H\n\ntext\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "doc_processing.markdown.splitting",
                    str(input_path),
                    "--limit",
                    "10",
                    "--output-dir",
                    str(output_dir),
                    "--dry-run",
                ],
                cwd=PROJECT_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(proc.returncode, 0)
        self.assertIn("Dry run:", proc.stdout)
        self.assertIn("chars raw", proc.stdout)
        self.assertIn("chars written", proc.stdout)
        self.assertFalse(output_dir.exists())

    def test_cli_missing_file_exits_nonzero(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "doc_processing.markdown.splitting",
                "does_not_exist.md",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        combined_output = proc.stdout + proc.stderr
        self.assertIn("Path does not exist", combined_output)

    def test_cli_missing_file_uses_formatted_error_logging(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "doc_processing.markdown.splitting",
                "does_not_exist.md",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ERROR: Path does not exist:", proc.stderr)

    def test_cli_missing_file_with_verbose_uses_formatted_error_logging(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "doc_processing.markdown.splitting",
                "--verbose",
                "does_not_exist.md",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ERROR: Path does not exist:", proc.stderr)

    def test_output_dir_default_and_explicit(self) -> None:
        """Test that output directory defaults to split/ and respects explicit override."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "paper.md"
            input_path.write_text("# Title\n\nContent\n", encoding="utf-8")

            # Test default output dir
            written = split_md.split_markdown_file_to_files(input_path)
            self.assertEqual(written[0].parent, input_path.parent / "split")

            # Test explicit output dir
            explicit_dir = Path(tmpdir) / "custom_out"
            written = split_md.split_markdown_file_to_files(
                input_path, output_dir=explicit_dir
            )
            self.assertEqual(written[0].parent, explicit_dir)

    def test_fence_with_4_spaces_is_not_recognized(self) -> None:
        """Test that 4+ space indentation doesn't create a fence (CommonMark compliance)."""
        # 4 spaces before ``` should be an indented code block, not a fence
        self.assertIsNone(markdown_parsing.opening_fence("    ```python"))
        self.assertIsNone(markdown_parsing.opening_fence("     ```python"))
        self.assertIsNone(markdown_parsing.opening_fence("      ```python"))
        # 3 spaces is fine
        self.assertIsNotNone(markdown_parsing.opening_fence("   ```python"))


if __name__ == "__main__":
    unittest.main()
