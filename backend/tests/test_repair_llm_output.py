import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from backend.research_pipeline.s05_postprocess.repair_llm_outputs import (
    build_repair_slice,
    find_statement_start_offset,
    is_suspicious_statement,
    merge_repaired_response,
    repair_single_file,
    suspicious_indices_from_report,
)


class RepairLlmOutputTests(unittest.TestCase):
    def test_suspicious_statement_detects_continuation_endings(self) -> None:
        self.assertTrue(is_suspicious_statement("If f is smooth, then"))
        self.assertTrue(is_suspicious_statement("Let x be real where"))
        self.assertFalse(is_suspicious_statement("Every compact set is closed."))

    def test_merge_replaces_incomplete_statement_with_fuller_one(self) -> None:
        original = [
            {
                "type": "Lemma",
                "author_label": "3.7",
                "system_number": "3.7",
                "statement": "If f is smooth, then",
                "proof": None,
            }
        ]
        repaired = [
            {
                "type": "Lemma",
                "author_label": "3.7",
                "system_number": "3.7",
                "statement": "If f is smooth, then f admits the required integral estimate and derivative identity.",
                "proof": None,
            }
        ]

        merged, replaced = merge_repaired_response(original, repaired, suspicious_indices={0})
        self.assertEqual(replaced, 1)
        self.assertIn("integral estimate", merged[0]["statement"])

    def test_merge_keeps_non_suspicious_statement_unchanged(self) -> None:
        original = [
            {
                "type": "Theorem",
                "author_label": "2.1",
                "system_number": "2.1",
                "statement": "Every bounded monotone sequence converges.",
                "proof": None,
            }
        ]
        repaired = [
            {
                "type": "Theorem",
                "author_label": "2.1",
                "system_number": "2.1",
                "statement": "Every bounded monotone sequence converges.",
                "proof": None,
            }
        ]

        merged, replaced = merge_repaired_response(original, repaired, suspicious_indices={0})
        self.assertEqual(replaced, 0)
        self.assertEqual(merged[0]["statement"], original[0]["statement"])

    def test_find_statement_start_offset_matches_whitespace_variation(self) -> None:
        markdown = "Header\n\nIf f is smooth,\nthen f vanishes at 0.\n\nFooter"
        statement = "If f is smooth, then"
        start = find_statement_start_offset(markdown, statement)
        self.assertIsNotNone(start)
        self.assertEqual(markdown[start : start + 2], "If")

    def test_build_repair_slice_starts_from_statement_and_limits_length(self) -> None:
        markdown = "Prelude\n" + ("x" * 80) + "If f is smooth, then it extends uniquely." + ("z" * 200)
        statement = "If f is smooth, then"
        slice_text, start = build_repair_slice(markdown, statement, max_chars=30)
        self.assertIsNotNone(start)
        self.assertTrue(slice_text.startswith("If f is smooth, then"))
        self.assertEqual(len(slice_text), 30)

    def test_build_repair_slice_falls_back_when_statement_not_found(self) -> None:
        markdown = "abcdefghijklmnopqrstuvwxyz"
        slice_text, start = build_repair_slice(markdown, "missing statement", max_chars=5)
        self.assertIsNone(start)
        self.assertEqual(slice_text, "abcde")

    def test_suspicious_indices_from_report_respects_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            llm_file = root / "llm_output" / "paper_part_001.json"
            llm_file.parent.mkdir(parents=True, exist_ok=True)
            llm_file.write_text("{}", encoding="utf-8")
            report = {
                "matches": [
                    {
                        "result": "missing",
                        "best_same_type_candidate": {
                            "part_file": llm_file.name,
                            "index_in_part": 2,
                            "metrics": {"len_ratio": 0.72, "partial_ratio": 75.0},
                        },
                    }
                ]
            }
            (llm_file.parent / "verification_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )

            strict_indices = suspicious_indices_from_report(
                llm_file,
                hint_max_len_ratio=0.6,
                hint_min_partial=88.0,
            )
            relaxed_indices = suspicious_indices_from_report(
                llm_file,
                hint_max_len_ratio=0.8,
                hint_min_partial=88.0,
            )

            self.assertEqual(strict_indices, set())
            self.assertEqual(relaxed_indices, {2})

    def test_suspicious_indices_from_report_can_include_covered(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            llm_file = root / "llm_output" / "paper_part_001.json"
            llm_file.parent.mkdir(parents=True, exist_ok=True)
            llm_file.write_text("{}", encoding="utf-8")
            report = {
                "matches": [
                    {
                        "result": "covered",
                        "best_same_type_candidate": {
                            "part_file": llm_file.name,
                            "index_in_part": 5,
                            "metrics": {"len_ratio": 0.7, "partial_ratio": 83.0},
                        },
                    }
                ]
            }
            (llm_file.parent / "verification_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )

            default_indices = suspicious_indices_from_report(
                llm_file,
                hint_max_len_ratio=0.8,
                hint_min_partial=82.0,
                include_covered_hints=False,
            )
            covered_indices = suspicious_indices_from_report(
                llm_file,
                hint_max_len_ratio=0.8,
                hint_min_partial=82.0,
                include_covered_hints=True,
            )

            self.assertEqual(default_indices, set())
            self.assertEqual(covered_indices, {5})

    def test_repair_single_file_accepts_full_completion_dict_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_file = root / "paper_part_001.md"
            split_file.write_text(
                "If f is smooth, then f admits the required estimate and derivative identity.",
                encoding="utf-8",
            )

            llm_file = root / "llm_output" / "model_a" / "paper_part_001.json"
            llm_file.parent.mkdir(parents=True, exist_ok=True)
            llm_payload = {
                "source_file": str(split_file),
                "response": [
                    {
                        "type": "Lemma",
                        "author_label": "3.7",
                        "system_number": "3.7",
                        "statement": "If f is smooth, then",
                        "proof": None,
                    }
                ],
            }
            llm_file.write_text(json.dumps(llm_payload), encoding="utf-8")

            repair_completion = {
                "model": "openrouter/test-model",
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": (
                                '[{"type":"Lemma","author_label":"3.7","system_number":"3.7",'
                                '"statement":"If f is smooth, then f admits the required estimate and derivative '
                                'identity.","proof":null}]'
                            )
                        },
                    }
                ],
            }

            with patch(
                "backend.research_pipeline.s05_postprocess.repair_llm_outputs.query_repair_response",
                new=AsyncMock(return_value=repair_completion),
            ):
                ok, replaced, reason = asyncio.run(
                    repair_single_file(
                        llm_file=llm_file,
                        prompt_text="dummy prompt",
                        model="openrouter/test-model",
                        dry_run=False,
                        use_report_hints=False,
                        short_statement_max_chars=220,
                        repair_slice_max_chars=30_000,
                        hint_max_len_ratio=0.80,
                        hint_min_partial=82.0,
                        include_covered_hints=False,
                    )
                )

            self.assertTrue(ok)
            self.assertEqual(replaced, 1)
            self.assertEqual(reason, "repaired")
            repaired_payload = json.loads(llm_file.read_text(encoding="utf-8"))
            self.assertIn("required estimate", repaired_payload["response"][0]["statement"])
            self.assertEqual(repaired_payload["finish_reason"], "stop")


if __name__ == "__main__":
    unittest.main()
