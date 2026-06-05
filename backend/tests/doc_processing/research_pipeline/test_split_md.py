import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_split_paragraph_spans_fence_markers_must_match(self) -> None:
        text = "\n".join(
            [
                "```python",
                "x = 1",
                "",
                "~~~",
                "inside",
                "~~~",
                "```",
                "",
                "outside",
            ]
        )
        paragraphs = split_md._split_paragraph_spans(text)
        self.assertEqual(len(paragraphs), 2)
        self.assertIn("inside", paragraphs[0].text)
        self.assertEqual(paragraphs[1].text, "outside")
        self.assertTrue(
            all(text[span.start : span.end] == span.text for span in paragraphs)
        )

    def test_split_paragraph_spans_does_not_close_with_info_string(self) -> None:
        text = "\n".join(["```", "line1", "```python", "line2", "```", "", "outside"])
        paragraphs = split_md._split_paragraph_spans(text)
        self.assertEqual(len(paragraphs), 2)
        self.assertIn("```python", paragraphs[0].text)
        self.assertEqual(paragraphs[1].text, "outside")
        self.assertTrue(
            all(text[span.start : span.end] == span.text for span in paragraphs)
        )

    def test_split_paragraph_spans_preserves_trailing_spaces(self) -> None:
        text = "line with hard break  \nnext line"
        paragraphs = split_md._split_paragraph_spans(text)
        self.assertEqual(
            [span.text for span in paragraphs], ["line with hard break  \nnext line"]
        )
        self.assertTrue(
            all(text[span.start : span.end] == span.text for span in paragraphs)
        )

    def test_split_paragraph_spans_splits_at_fence_without_blank_line(self) -> None:
        text = "\n".join(
            [
                "This is a paragraph.",
                "```python",
                "print('x')",
                "```",
                "Next paragraph.",
            ]
        )
        paragraphs = split_md._split_paragraph_spans(text)
        self.assertEqual(len(paragraphs), 3)
        self.assertEqual(paragraphs[0].text, "This is a paragraph.\n")
        self.assertEqual(paragraphs[1].text, "```python\nprint('x')\n```\n")
        self.assertEqual(paragraphs[2].text, "Next paragraph.")
        self.assertTrue(
            all(text[span.start : span.end] == span.text for span in paragraphs)
        )

    def test_build_logical_block_spans_keeps_theorem_and_proof_together(self) -> None:
        text = "\n\n".join(
            [
                "Theorem 1. Statement.",
                "Proof. Work.\nMore work. \u220e",
                "Unrelated paragraph.",
            ]
        )
        blocks = split_md._build_logical_block_spans(text, limit=1000)
        self.assertEqual(len(blocks), 2)
        self.assertTrue(blocks[0].is_protected)
        self.assertIn("Theorem 1. Statement.", blocks[0].text)
        self.assertIn("Proof. Work.", blocks[0].text)
        self.assertFalse(blocks[1].is_protected)
        self.assertEqual(blocks[1].text, "Unrelated paragraph.")
        self.assertTrue(
            all(text[span.start : span.end] == span.text for span in blocks)
        )

    def test_build_logical_block_spans_flushes_before_thematic_break(self) -> None:
        text = "\n\n".join(
            [
                "Lemma 1. Something.",
                "Support paragraph.",
                "---",
                "Next paragraph.",
            ]
        )
        blocks = split_md._build_logical_block_spans(text, limit=1000)
        self.assertEqual(len(blocks), 3)
        self.assertTrue(blocks[0].is_protected)
        self.assertEqual(
            (blocks[1].text.strip("\n"), blocks[1].is_protected), ("---", False)
        )
        self.assertEqual(
            (blocks[2].text, blocks[2].is_protected), ("Next paragraph.", False)
        )
        self.assertTrue(
            all(text[span.start : span.end] == span.text for span in blocks)
        )

    def test_build_logical_block_spans_flushes_stuck_protected_buffer_by_char_size(
        self,
    ) -> None:
        text = "\n\n".join(
            [
                "Theorem 1. Something.",
                "x" * 90,
                "Tail paragraph.",
            ]
        )
        with self.assertLogs(split_md.logger, level="WARNING") as cm:
            blocks = split_md._build_logical_block_spans(text, limit=20)
        self.assertIn("flushing", "\n".join(cm.output))
        self.assertTrue(blocks[0].is_protected)
        self.assertNotIn("Tail paragraph.", blocks[0].text)
        self.assertEqual(
            (blocks[-1].text, blocks[-1].is_protected), ("Tail paragraph.", False)
        )

    def test_build_logical_block_spans_flushes_stuck_protected_buffer_by_count(
        self,
    ) -> None:
        supports = [
            f"support {i}" for i in range(split_md.PROTECTED_BLOCK_MAX_PARAGRAPHS + 1)
        ]
        text = "\n\n".join(["Lemma 1. Something.", *supports, "Tail paragraph."])
        with self.assertLogs(split_md.logger, level="WARNING") as cm:
            blocks = split_md._build_logical_block_spans(text, limit=500)
        self.assertIn("flushing", "\n".join(cm.output))
        self.assertTrue(blocks[0].is_protected)
        self.assertNotIn("Tail paragraph.", blocks[0].text)
        self.assertIn(
            ("Tail paragraph.", False),
            [(block.text, block.is_protected) for block in blocks],
        )

    def test_build_logical_block_spans_keeps_standalone_proof_and_case_together(
        self,
    ) -> None:
        text = "\n\n".join(
            [
                "Proof. First part.",
                "Case 1: branch.",
                "Case 2: branch.",
                "Done. \u220e",
                "Outside paragraph.",
            ]
        )
        blocks = split_md._build_logical_block_spans(text, limit=1000)
        self.assertTrue(blocks[0].is_protected)
        self.assertIn("Case 1: branch.", blocks[0].text)
        self.assertIn("Case 2: branch.", blocks[0].text)
        self.assertEqual(
            (blocks[1].text, blocks[1].is_protected), ("Outside paragraph.", False)
        )

    def test_build_logical_block_spans_proof_without_qed_can_continue_until_boundary(
        self,
    ) -> None:
        text = "\n\n".join(
            [
                "Proof. First paragraph.",
                "Continuation detail.",
                "This should be outside proof.",
            ]
        )
        blocks = split_md._build_logical_block_spans(text, limit=1000)
        self.assertEqual(len(blocks), 1)
        self.assertTrue(blocks[0].is_protected)
        self.assertIn("Continuation detail.", blocks[0].text)
        self.assertIn("This should be outside proof.", blocks[0].text)

    def test_oversized_protected_block_logs_warning(self) -> None:
        text = "Theorem 1. " + ("a" * 60)
        with self.assertLogs(split_md.logger, level="WARNING") as cm:
            chunks = split_md._split_text_with_protected_block_spans(text, limit=20)
        self.assertEqual([chunk.text for chunk in chunks], [text])
        self.assertIn("exceeds limit", "\n".join(cm.output))

    def test_theorem_and_proof_not_split_across_chunks(self) -> None:
        theorem_and_proof = "\n\n".join(
            [
                "Theorem 1. " + ("a" * 30),
                "Proof. " + ("b" * 30) + " \u220e",
            ]
        )
        chunks = split_md._split_text_with_protected_block_spans(
            theorem_and_proof, limit=70
        )
        self.assertEqual([chunk.text for chunk in chunks], [theorem_and_proof])

    def test_oversized_fenced_block_not_split(self) -> None:
        fenced = "```\n" + ("x" * 50) + "\n```"
        with self.assertLogs(split_md.logger, level="WARNING") as cm:
            chunks = split_md._split_text_with_protected_block_spans(fenced, limit=20)
        self.assertEqual([chunk.text for chunk in chunks], [fenced])
        self.assertIn("exceeds limit", "\n".join(cm.output))

    def test_blockquote_fenced_block_not_split(self) -> None:
        fenced = "> ```\n> " + ("x" * 50) + "\n> ```"
        with self.assertLogs(split_md.logger, level="WARNING") as cm:
            chunks = split_md._split_text_with_protected_block_spans(fenced, limit=20)
        self.assertEqual([chunk.text for chunk in chunks], [fenced])
        self.assertIn("exceeds limit", "\n".join(cm.output))

    def test_oversized_non_protected_block_not_split(self) -> None:
        paragraph = "A " + ("longword " * 20)
        paragraph = paragraph.strip()
        with self.assertLogs(split_md.logger, level="WARNING") as cm:
            chunks = split_md._split_text_with_protected_block_spans(
                paragraph, limit=20
            )
        self.assertEqual([chunk.text for chunk in chunks], [paragraph])
        self.assertIn("Non-protected block", "\n".join(cm.output))

    def test_split_sections_legacy_adapter_heading_overhead_matches_rendering(
        self,
    ) -> None:
        section = split_md.Section(
            heading="Heading",
            level=2,
            text="\n\n".join(["aa", "bb", "cc"]),
            body_start=0,
            body_end=len("\n\n".join(["aa", "bb", "cc"])),
            source_text="\n\n".join(["aa", "bb", "cc"]),
        )
        limit = 3
        chunks = split_md.split_sections_to_chunks([section], limit=limit)
        self.assertEqual(
            [chunk.source_text for chunk in chunks],
            ["aa\n", "bb\n", "cc"],
        )
        self.assertTrue(all(len(chunk.source_text) <= limit for chunk in chunks))
        self.assertTrue(
            all(chunk.metadata["section_heading"] == "Heading" for chunk in chunks)
        )

    def test_split_sections_legacy_adapter_uses_slice_rescan_for_manual_section(
        self,
    ) -> None:
        source = "\n\n".join(["aa", "bb", "cc"])
        section = split_md.Section(
            heading="Heading",
            level=2,
            text=source,
            body_start=0,
            body_end=len(source),
            source_text=source,
        )

        with patch.object(
            split_md,
            "_split_legacy_section_body",
            wraps=split_md._split_legacy_section_body,
        ) as legacy_split:
            chunks = split_md.split_sections_to_chunks([section], limit=3)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(legacy_split.called)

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

        with patch.object(
            split_md,
            "_split_legacy_section_body",
            side_effect=AssertionError("legacy fallback must not be used"),
        ):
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

    def test_nested_blockquote_keyword_recognized(self) -> None:
        """Test that >> **Theorem** is recognized as protected."""
        text = ">> **Theorem 1.** Statement."
        info = split_md._classify_protected_paragraph(text)
        self.assertEqual(info.keyword, "theorem")

    def test_proof_end_false_positive_avoided(self) -> None:
        """Test that 'QED' in middle of sentence doesn't end proof."""
        # This SHOULD end a proof (QED at end)
        self.assertTrue(split_md._ends_proof("This completes the proof. QED"))
        self.assertTrue(split_md._ends_proof("Done. Q.E.D."))
        # This should NOT end a proof (QED in middle)
        self.assertFalse(split_md._ends_proof("where QED is defined as..."))
        self.assertFalse(split_md._ends_proof("The QED symbol means done"))

    def test_split_paragraph_spans_empty_returns_empty_list(self) -> None:
        """Test that empty input returns [] not ['']."""
        self.assertEqual(split_md._split_paragraph_spans(""), [])
        self.assertEqual(split_md._split_paragraph_spans("   "), [])

    def test_split_text_protected_block_spans_empty_returns_empty_list(self) -> None:
        """Test that empty input returns [] not ['']."""
        self.assertEqual(split_md._split_text_with_protected_block_spans("", 100), [])


if __name__ == "__main__":
    unittest.main()
