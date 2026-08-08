from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.llm_artifacts.discovery import (
    discover_paper_ids_from_llm_parts,
    iter_llm_part_json_files,
)


class LlmArtifactDiscoveryTests(unittest.TestCase):
    def _setup_tree(self, root: Path) -> tuple[Path, Path, Path, Path]:
        model_a = (
            root / "processed_output" / "1-100" / "2012.34567" / "llm_output" / "A"
        )
        model_b = (
            root / "processed_output" / "1-100" / "9999.00001" / "llm_output" / "B"
        )
        llm_output = model_a.parent

        model_a.mkdir(parents=True, exist_ok=True)
        model_b.mkdir(parents=True, exist_ok=True)

        part_a1 = model_a / "2012.34567_part_001.json"
        part_a2 = model_a / "2012.34567_part_002.json"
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
            self._setup_tree(root)
            files = list(iter_llm_part_json_files(root))
            self.assertEqual(
                {path.relative_to(root).as_posix() for path in files},
                {
                    "processed_output/1-100/2012.34567/llm_output/A/2012.34567_part_001.json",
                    "processed_output/1-100/2012.34567/llm_output/A/2012.34567_part_002.json",
                    "processed_output/1-100/9999.00001/llm_output/B/9999.00001_part_001.json",
                },
            )

    def test_iter_llm_part_json_files_from_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_a, _, _, _ = self._setup_tree(root)
            files = list(iter_llm_part_json_files(model_a))
            self.assertEqual(
                [path.name for path in files],
                ["2012.34567_part_001.json", "2012.34567_part_002.json"],
            )

    def test_iter_llm_part_json_files_from_llm_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, _, llm_output, _ = self._setup_tree(root)
            files = list(iter_llm_part_json_files(llm_output))
            self.assertEqual(
                [path.relative_to(llm_output).as_posix() for path in files],
                ["A/2012.34567_part_001.json", "A/2012.34567_part_002.json"],
            )

    def test_iter_llm_part_json_files_from_explicit_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, _, _, part_a1 = self._setup_tree(root)
            files = list(iter_llm_part_json_files(part_a1))
            self.assertEqual(files, [part_a1])

    def test_iter_llm_part_json_files_from_explicit_non_part_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report_file = Path(tmpdir) / "verification_report.json"
            report_file.write_text("{}", encoding="utf-8")

            files = list(iter_llm_part_json_files(report_file))

            self.assertEqual(files, [report_file])

    def test_iter_llm_part_json_files_include_reports_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, _, llm_output, _ = self._setup_tree(root)
            files = list(iter_llm_part_json_files(llm_output, include_reports=True))
            self.assertEqual(
                [path.relative_to(llm_output).as_posix() for path in files],
                [
                    "A/2012.34567_part_001.json",
                    "A/2012.34567_part_002.json",
                    "A/verification_report.json",
                    "verification_report.json",
                ],
            )

    def test_discover_paper_ids_from_parts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._setup_tree(root)
            paper_ids = discover_paper_ids_from_llm_parts(root / "processed_output")
            self.assertEqual(paper_ids, ["2012.34567", "9999.00001"])


if __name__ == "__main__":
    unittest.main()
