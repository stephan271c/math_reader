from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_processing.llm_io.discovery import (
    discover_paper_ids_from_llm_parts,
    iter_llm_part_json_files,
)


class DiscoveryTests(unittest.TestCase):
    def _setup_tree(self, root: Path) -> tuple[Path, Path, Path, Path]:
        model_a = (
            root / "processed_output" / "1-100" / "1234.56789" / "llm_output" / "A"
        )
        model_b = (
            root / "processed_output" / "1-100" / "9999.00001" / "llm_output" / "B"
        )
        llm_output = model_a.parent

        model_a.mkdir(parents=True, exist_ok=True)
        model_b.mkdir(parents=True, exist_ok=True)

        part_a1 = model_a / "1234.56789_part_001.json"
        part_a2 = model_a / "1234.56789_part_002.json"
        part_b1 = model_b / "9999.00001_part_001.json"
        part_a1.write_text("{}", encoding="utf-8")
        part_a2.write_text("{}", encoding="utf-8")
        part_b1.write_text("{}", encoding="utf-8")

        (llm_output / "verification_report.json").write_text("{}", encoding="utf-8")
        (model_a / "verification_report.json").write_text("{}", encoding="utf-8")
        (model_a / "resolved_statements.json").write_text("{}", encoding="utf-8")
        return model_a, model_b, llm_output, part_a1

    def test_iter_llm_part_json_files_from_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_a, _, _, _ = self._setup_tree(root)
            files = list(iter_llm_part_json_files(root))
            self.assertTrue(any(path.parent == model_a for path in files))
            self.assertTrue(all(path.name.endswith(".json") for path in files))
            self.assertTrue(all("_part_" in path.name for path in files))
            self.assertFalse(
                any(path.name == "verification_report.json" for path in files)
            )
            self.assertFalse(
                any(path.name == "resolved_statements.json" for path in files)
            )

    def test_iter_llm_part_json_files_from_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_a, _, _, _ = self._setup_tree(root)
            files = list(iter_llm_part_json_files(model_a))
            self.assertEqual(
                [path.name for path in files],
                ["1234.56789_part_001.json", "1234.56789_part_002.json"],
            )

    def test_iter_llm_part_json_files_from_llm_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, _, llm_output, _ = self._setup_tree(root)
            files = list(iter_llm_part_json_files(llm_output))
            self.assertEqual(len(files), 2)
            self.assertTrue(all("_part_" in path.name for path in files))

    def test_iter_llm_part_json_files_from_explicit_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, _, _, part_a1 = self._setup_tree(root)
            files = list(iter_llm_part_json_files(part_a1))
            self.assertEqual(files, [part_a1])

    def test_iter_llm_part_json_files_include_reports_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, _, llm_output, _ = self._setup_tree(root)
            files = list(iter_llm_part_json_files(llm_output, include_reports=True))
            report_names = [
                path.name for path in files if path.name == "verification_report.json"
            ]
            self.assertGreaterEqual(len(report_names), 1)

    def test_discover_paper_ids_from_parts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._setup_tree(root)
            paper_ids = discover_paper_ids_from_llm_parts(root / "processed_output")
            self.assertEqual(paper_ids, ["1234.56789", "9999.00001"])


if __name__ == "__main__":
    unittest.main()
