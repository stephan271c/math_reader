"""Tests for the LLM-vs-LLM comparison utilities."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.llm_artifacts.model_paths import (
    find_llm_model_dir,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.io import (
    candidates_to_gold_statements,
    load_candidates,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    ThresholdConfig,
)

from doc_processing.research_pipeline.s06_analysis.compare_llm_outputs import (
    compare_llms_for_paper,
)


class TestCandidatesToGoldStatements(unittest.TestCase):
    """Test the Candidate → GoldStatement conversion helper."""

    def _write_llm_json(
        self, directory: Path, filename: str, response: list[dict]
    ) -> None:
        payload = {"response": response}
        (directory / filename).write_text(json.dumps(payload), encoding="utf-8")

    def test_basic_conversion(self):
        """Candidates are faithfully converted to GoldStatements."""
        with tempfile.TemporaryDirectory() as tmpdir:
            llm_dir = Path(tmpdir) / "llm_output"
            llm_dir.mkdir()
            self._write_llm_json(
                llm_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "theorem",
                        "statement": "All groups of order p are cyclic.",
                    },
                    {"type": "lemma", "statement": "A subgroup of index 2 is normal."},
                ],
            )

            candidates, errors, _, _ = load_candidates([llm_dir])
            self.assertEqual(len(errors), 0)
            self.assertEqual(len(candidates), 2)

            gold = candidates_to_gold_statements(candidates)
            self.assertEqual(len(gold), 2)
            self.assertEqual(gold[0].index, 1)
            self.assertEqual(gold[0].statement_type, "theorem")
            self.assertIn("cyclic", gold[0].content_raw)
            self.assertEqual(gold[1].index, 2)
            self.assertEqual(gold[1].statement_type, "lemma")

    def test_empty_list(self):
        """Empty candidate list produces empty gold list."""
        gold = candidates_to_gold_statements([])
        self.assertEqual(gold, [])


class TestFindLlmModelDir(unittest.TestCase):
    """Test the LLM model directory locator."""

    def test_finds_existing_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paper_id = "1234.56789"
            llm_dir = Path(tmpdir) / "1-100" / paper_id / "llm_output" / "MyLLM"
            llm_dir.mkdir(parents=True)

            result = find_llm_model_dir(Path(tmpdir), paper_id, "MyLLM")
            self.assertIsNotNone(result)
            self.assertEqual(result, llm_dir)

    def test_returns_none_for_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = find_llm_model_dir(Path(tmpdir), "nonexistent", "NoLLM")
            self.assertIsNone(result)


class TestCompareLlmsForPaper(unittest.TestCase):
    """End-to-end test of the per-paper comparison function."""

    def _setup_paper(
        self, tmpdir: str, paper_id: str, llm_name: str, statements: list[dict]
    ) -> None:
        llm_dir = Path(tmpdir) / "1-100" / paper_id / "llm_output" / llm_name
        llm_dir.mkdir(parents=True, exist_ok=True)
        payload = {"response": statements}
        (llm_dir / f"{paper_id}_part_001.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def test_identical_outputs(self):
        """When both LLMs produce identical statements, all are captured and none are extra."""
        statements = [
            {
                "type": "theorem",
                "statement": "Every finite group has a composition series.",
            },
            {"type": "lemma", "statement": "The center of a p-group is non-trivial."},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_paper(tmpdir, "0001.00001", "LLM_A", statements)
            self._setup_paper(tmpdir, "0001.00001", "LLM_B", statements)

            result = compare_llms_for_paper(
                paper_id="0001.00001",
                processed_dir=Path(tmpdir),
                llm1_name="LLM_A",
                llm2_name="LLM_B",
                cfg=ThresholdConfig.from_preset("balanced"),
            )

            self.assertEqual(result.llm1_total, 2)
            self.assertEqual(result.llm2_total, 2)
            self.assertEqual(result.captured, 2)
            self.assertEqual(result.missed, 0)
            self.assertEqual(result.extra_in_llm2, 0)

    def test_llm2_misses_one(self):
        """LLM 2 is missing one statement that LLM 1 found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_paper(
                tmpdir,
                "0002.00002",
                "LLM_A",
                [
                    {
                        "type": "theorem",
                        "statement": "Every finite group has a composition series.",
                    },
                    {
                        "type": "lemma",
                        "statement": "The center of a p-group is non-trivial.",
                    },
                ],
            )
            self._setup_paper(
                tmpdir,
                "0002.00002",
                "LLM_B",
                [
                    {
                        "type": "theorem",
                        "statement": "Every finite group has a composition series.",
                    },
                ],
            )

            result = compare_llms_for_paper(
                paper_id="0002.00002",
                processed_dir=Path(tmpdir),
                llm1_name="LLM_A",
                llm2_name="LLM_B",
                cfg=ThresholdConfig.from_preset("balanced"),
            )

            self.assertEqual(result.captured, 1)
            self.assertEqual(result.missed, 1)
            self.assertEqual(result.extra_in_llm2, 0)

    def test_llm2_has_extra(self):
        """LLM 2 has an extra statement not in LLM 1."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_paper(
                tmpdir,
                "0003.00003",
                "LLM_A",
                [
                    {
                        "type": "theorem",
                        "statement": "Every finite group has a composition series.",
                    },
                ],
            )
            self._setup_paper(
                tmpdir,
                "0003.00003",
                "LLM_B",
                [
                    {
                        "type": "theorem",
                        "statement": "Every finite group has a composition series.",
                    },
                    {
                        "type": "definition",
                        "statement": "A group is abelian if its operation is commutative.",
                    },
                ],
            )

            result = compare_llms_for_paper(
                paper_id="0003.00003",
                processed_dir=Path(tmpdir),
                llm1_name="LLM_A",
                llm2_name="LLM_B",
                cfg=ThresholdConfig.from_preset("balanced"),
            )

            self.assertEqual(result.captured, 1)
            self.assertEqual(result.missed, 0)
            self.assertEqual(result.extra_in_llm2, 1)

    def test_missing_llm_dir_raises(self):
        """FileNotFoundError is raised when an LLM directory doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self._setup_paper(
                tmpdir,
                "0004.00004",
                "LLM_A",
                [
                    {"type": "theorem", "statement": "Test."},
                ],
            )

            with self.assertRaises(FileNotFoundError):
                compare_llms_for_paper(
                    paper_id="0004.00004",
                    processed_dir=Path(tmpdir),
                    llm1_name="LLM_A",
                    llm2_name="MISSING_LLM",
                    cfg=ThresholdConfig.from_preset("balanced"),
                )

    def test_to_dict_exposes_downstream_report_schema(self):
        """ComparisonResult.to_dict() preserves fields consumed by reports."""
        with tempfile.TemporaryDirectory() as tmpdir:
            llm1_statements = [
                {
                    "type": "theorem",
                    "statement": "Every finite group has a composition series.",
                },
                {
                    "type": "lemma",
                    "statement": "The center of a p-group is non-trivial.",
                },
            ]
            llm2_statements = [
                {
                    "type": "theorem",
                    "statement": "Every finite group has a composition series.",
                },
                {
                    "type": "definition",
                    "statement": "A group is abelian if its operation is commutative.",
                },
            ]
            self._setup_paper(tmpdir, "0005.00005", "LLM_A", llm1_statements)
            self._setup_paper(tmpdir, "0005.00005", "LLM_B", llm2_statements)

            result = compare_llms_for_paper(
                paper_id="0005.00005",
                processed_dir=Path(tmpdir),
                llm1_name="LLM_A",
                llm2_name="LLM_B",
                cfg=ThresholdConfig.from_preset("balanced"),
            )

            d = result.to_dict()
            json.dumps(d)
            self.assertEqual(d["paper_id"], "0005.00005")
            self.assertEqual(d["llm1"], "LLM_A")
            self.assertEqual(d["llm2"], "LLM_B")
            self.assertEqual(d["llm1_total"], 2)
            self.assertEqual(d["llm2_total"], 2)
            self.assertEqual(d["captured"], 1)
            self.assertEqual(d["missed"], 1)
            self.assertEqual(d["extra_in_llm2"], 1)
            self.assertEqual(len(d["match_details"]), 2)
            self.assertEqual(d["match_details"][0]["gold_index"], 1)
            self.assertEqual(d["match_details"][0]["result"], "matched")
            self.assertEqual(
                d["match_details"][0]["best_same_type_candidate"]["type"], "theorem"
            )
            self.assertEqual(d["match_details"][1]["gold_type"], "lemma")
            self.assertEqual(d["match_details"][1]["result"], "missing")


if __name__ == "__main__":
    unittest.main()
