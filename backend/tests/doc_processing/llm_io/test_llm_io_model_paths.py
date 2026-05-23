from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_processing.llm_io.model_paths import (
    default_report_path,
    extract_paper_id_from_part,
    find_llm_model_dir,
    find_llm_output_dir,
    llm_output_path_for_split,
)
from doc_processing.statement_verifier.report import resolve_report_path


class LlmIoModelPathsTests(unittest.TestCase):
    def _setup_tree(self, root: Path) -> tuple[Path, Path, Path]:
        processed_root = root / "processed_data"
        bucket_dir = processed_root / "201-300"
        paper_dir = bucket_dir / "2012.40009"
        split_dir = paper_dir / "split"
        model_dir = paper_dir / "llm_output" / "GLM-5"
        split_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        return processed_root, paper_dir, split_dir

    def test_extract_paper_id_from_part_path(self) -> None:
        part_path = Path("/tmp/2012.40009_part_001.md")
        self.assertEqual(extract_paper_id_from_part(part_path), "2012.40009")
        self.assertEqual(
            extract_paper_id_from_part("2012.40009_part_001"), "2012.40009"
        )

    def test_llm_output_path_for_split_uses_flat_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, paper_dir, split_dir = self._setup_tree(root)
            split_file = split_dir / "2012.40009_part_001.md"
            split_file.write_text("chunk", encoding="utf-8")

            output_path = llm_output_path_for_split(split_file, "GLM-5")

            self.assertEqual(
                output_path,
                paper_dir / "llm_output" / "GLM-5" / "2012.40009_part_001.json",
            )

    def test_llm_output_path_for_split_rejects_non_split_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_dir = Path(tmpdir) / "2012.40009"
            paper_dir.mkdir(parents=True, exist_ok=True)
            split_file = paper_dir / "2012.40009_part_001.md"
            split_file.write_text("chunk", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "split/ directory"):
                llm_output_path_for_split(split_file, "GLM-5")

    def test_find_helpers_support_processed_root_and_bucket_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            processed_root, paper_dir, _ = self._setup_tree(root)
            bucket_dir = paper_dir.parent
            llm_output_dir = paper_dir / "llm_output"
            model_dir = llm_output_dir / "GLM-5"

            self.assertEqual(
                find_llm_output_dir(processed_root, "2012.40009"), llm_output_dir
            )
            self.assertEqual(
                find_llm_output_dir(bucket_dir, "2012.40009"), llm_output_dir
            )
            self.assertEqual(
                find_llm_model_dir(processed_root, "2012.40009", "GLM-5"), model_dir
            )
            self.assertEqual(
                find_llm_model_dir(bucket_dir, "2012.40009", "GLM-5"), model_dir
            )

    def test_find_helpers_support_repeated_paper_id_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_root = Path(tmpdir) / "processed_data"
            paper_id = "2012.40009"
            llm_output_dir = (
                processed_root
                / "201-300"
                / paper_id
                / paper_id
                / paper_id
                / "llm_output"
            )
            model_dir = llm_output_dir / "GLM-5"
            model_dir.mkdir(parents=True, exist_ok=True)

            self.assertEqual(
                find_llm_output_dir(processed_root, paper_id), llm_output_dir
            )
            self.assertEqual(
                find_llm_model_dir(processed_root, paper_id, "GLM-5"), model_dir
            )

    def test_build_report_paths_support_processed_root_and_bucket_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            processed_root, paper_dir, _ = self._setup_tree(root)
            bucket_dir = paper_dir.parent
            statements_path = (
                root / "data" / "201-300" / "2012.40009" / "statements.json"
            )
            statements_path.parent.mkdir(parents=True, exist_ok=True)
            statements_path.write_text('{"statements": []}', encoding="utf-8")

            expected = paper_dir / "llm_output" / "verification_report.json"
            self.assertEqual(
                default_report_path(
                    processed_root,
                    "2012.40009",
                    "verification_report.json",
                    bucket="201-300",
                ),
                expected,
            )
            self.assertEqual(
                default_report_path(
                    bucket_dir,
                    "2012.40009",
                    "verification_report.json",
                    bucket="201-300",
                ),
                expected,
            )
            self.assertEqual(
                resolve_report_path(
                    "2012.40009",
                    statements_path,
                    processed_root,
                    [],
                    "verification_report.json",
                ),
                expected,
            )
            self.assertEqual(
                resolve_report_path(
                    "2012.40009",
                    statements_path,
                    bucket_dir,
                    [],
                    "verification_report.json",
                ),
                expected,
            )

    def test_default_report_path_uses_bucket_hint_for_missing_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_root = Path(tmpdir) / "processed_data"
            processed_root.mkdir(parents=True, exist_ok=True)

            self.assertEqual(
                default_report_path(
                    processed_root,
                    "2012.40009",
                    "verification_report.json",
                    bucket="201-300",
                ),
                processed_root
                / "201-300"
                / "2012.40009"
                / "llm_output"
                / "verification_report.json",
            )


if __name__ == "__main__":
    unittest.main()
