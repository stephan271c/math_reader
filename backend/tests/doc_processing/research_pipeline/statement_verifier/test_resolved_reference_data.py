from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.statement_verifier.io import (
    load_resolved_reference_data,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    CandidatePosition,
)


class ResolvedReferenceDataTests(unittest.TestCase):
    def _candidate(
        self,
        *,
        global_index: int = 0,
        part_file: str = "9999.10014_part_001.json",
        index_in_part: int = 0,
    ) -> Candidate:
        return Candidate(
            global_index=global_index,
            statement_type="theorem",
            statement_raw="Simple theorem.",
            statement_norm="simple theorem",
            tokens=frozenset({"simple", "theorem"}),
            norm_len=len("simple theorem"),
            part_file=part_file,
            part_number=1,
            index_in_part=index_in_part,
        )

    def _write_resolved(self, model_dir: Path, statements: list[dict]) -> Path:
        path = model_dir / "resolved_statements.json"
        payload = {"statements": statements, "summary": {}}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def test_preserves_first_candidate_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            part_file = "9999.10013_part_001.json"
            candidate = self._candidate(global_index=4, part_file=part_file)
            first_statement = {
                "index": 10,
                "part_file": part_file,
                "part_statement_index": 0,
                "references": [{"raw": "Lemma 1", "kind": "absolute"}],
            }
            duplicate_statement = {
                "index": 11,
                "part_file": part_file,
                "part_statement_index": 0,
                "references": [{"raw": "Lemma 2", "kind": "absolute"}],
            }
            self._write_resolved(model_dir, [first_statement, duplicate_statement])

            resolved_data, reason = load_resolved_reference_data(
                llm_output_dirs=[model_dir],
                candidates=[candidate],
                resolved_report_name="resolved_statements.json",
            )

            self.assertIsNone(reason)
            self.assertIsNotNone(resolved_data)
            assert resolved_data is not None
            self.assertEqual(
                resolved_data.candidate_global_to_statement[4],
                first_statement,
            )
            self.assertEqual(resolved_data.resolved_index_to_candidate_global[10], 4)
            self.assertEqual(resolved_data.resolved_index_to_candidate_global[11], 4)
            self.assertEqual(
                resolved_data.part_position_to_statement[
                    CandidatePosition(part_file=part_file, index_in_part=0)
                ],
                duplicate_statement,
            )

    def test_preserves_invalid_report_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            candidate = self._candidate()
            (model_dir / "resolved_statements.json").write_text(
                json.dumps({"statements": {}}),
                encoding="utf-8",
            )

            resolved_data, reason = load_resolved_reference_data(
                llm_output_dirs=[model_dir],
                candidates=[candidate],
                resolved_report_name="resolved_statements.json",
            )

            self.assertIsNone(resolved_data)
            self.assertEqual(
                reason,
                "invalid_resolved_report_schema:statements_not_list",
            )

            (model_dir / "resolved_statements.json").write_text(
                "{",
                encoding="utf-8",
            )
            resolved_data, reason = load_resolved_reference_data(
                llm_output_dirs=[model_dir],
                candidates=[candidate],
                resolved_report_name="resolved_statements.json",
            )

            self.assertIsNone(resolved_data)
            self.assertIsNotNone(reason)
            assert reason is not None
            self.assertTrue(reason.startswith("invalid_resolved_report_json:"))
