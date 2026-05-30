import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.audit_numeric_reference_targets import (
    analyze_path,
    audit_response,
    extract_numeric_reference,
    repair_path,
    repair_response,
    render_text,
)


class AuditNumericReferenceTargetsTests(unittest.TestCase):
    def _write_model_part(
        self,
        root: Path,
        model: str,
        part_name: str,
        payload: dict,
    ) -> Path:
        path = root / "1234.56789" / "llm_output" / model / part_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_extract_numeric_reference_matches_simple_case(self) -> None:
        self.assertEqual(extract_numeric_reference("Theorem 4.4"), ("theorem", "4.4"))
        self.assertEqual(extract_numeric_reference("example 3.5;"), ("example", "3.5"))
        self.assertIsNone(extract_numeric_reference("Theorems 4.4 and 4.5"))

    def test_audit_counts_resolvable_and_unresolvable_cases(self) -> None:
        response = [
            {
                "type": "Theorem",
                "author_label": "4.4",
                "system_number": "Theorem.4.4",
                "references": [],
            },
            {
                "type": "Example",
                "author_label": "5",
                "system_number": "5",
                "references": [
                    {"raw": "Theorem 4.4", "kind": "absolute", "target": "Theorem.4.4"},
                    {"raw": "Example 9.1", "kind": "absolute", "target": "9.1"},
                ],
            },
        ]

        report = audit_response(response)
        counts = report["counts"]

        self.assertEqual(counts["candidate_references"], 2)
        self.assertEqual(counts["statement_system_number_mismatch"], 1)
        self.assertEqual(counts["resolvable_references"], 1)
        self.assertEqual(counts["resolvable_target_mismatch"], 1)
        self.assertEqual(counts["unresolvable_references"], 1)
        self.assertEqual(counts["unresolvable_target_nonnull"], 1)

    def test_repair_can_canonicalize_and_rewrite_targets(self) -> None:
        response = [
            {
                "type": "Theorem",
                "author_label": "4.4",
                "system_number": "Theorem.4.4",
                "references": [],
            },
            {
                "type": "Example",
                "author_label": "5",
                "system_number": "5",
                "references": [
                    {"raw": "Theorem 4.4", "kind": "absolute", "target": "Theorem.4.4"},
                    {"raw": "Example 9.1", "kind": "absolute", "target": "9.1"},
                ],
            },
        ]

        repaired, repair_counts = repair_response(
            response,
            canonicalize_labeled_system_numbers=True,
            rewrite_resolvable_targets=True,
            null_unresolvable_targets=True,
        )

        self.assertEqual(repair_counts["system_number_rewrites"], 1)
        self.assertEqual(repair_counts["reference_target_rewrites"], 1)
        self.assertEqual(repair_counts["reference_target_nullings"], 1)
        self.assertEqual(repaired[0]["system_number"], "4.4")
        self.assertEqual(repaired[1]["references"][0]["target"], "4.4")
        self.assertIsNone(repaired[1]["references"][1]["target"])

    def test_repair_prefers_current_system_number_without_canonicalization(
        self,
    ) -> None:
        response = [
            {
                "type": "Example",
                "author_label": "3.5",
                "system_number": "12",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "8",
                "system_number": "8",
                "references": [
                    {"raw": "Example 3.5", "kind": "absolute", "target": None}
                ],
            },
        ]

        repaired, repair_counts = repair_response(
            response,
            canonicalize_labeled_system_numbers=False,
            rewrite_resolvable_targets=True,
            null_unresolvable_targets=False,
        )

        self.assertEqual(repair_counts["reference_target_rewrites"], 1)
        self.assertEqual(repaired[1]["references"][0]["target"], "12")

    def test_analyze_path_accepts_canonical_response_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._write_model_part(
                root,
                "model-a",
                "1234.56789_part_001.json",
                {
                    "response": [
                        {
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "references": [],
                        },
                        {
                            "type": "Example",
                            "author_label": "2",
                            "system_number": "2",
                            "references": [
                                {"raw": "Theorem 1", "kind": "absolute", "target": "1"}
                            ],
                        },
                    ]
                },
            )

            report = analyze_path(
                root,
                model="model-a",
                tracked_types=("theorem", "example"),
                sample_limit=5,
            )

            counts = report["counts"]
            self.assertEqual(counts["files_seen"], 1)
            self.assertEqual(counts.get("invalid_payload_schema", 0), 0)
            self.assertEqual(counts["candidate_references"], 1)
            self.assertEqual(counts["resolvable_target_matches_label"], 1)

    def test_analyze_path_reports_invalid_payload_schema_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_path = self._write_model_part(
                root,
                "model-a",
                "1234.56789_part_001.json",
                {"response": "invalid"},
            )

            report = analyze_path(
                root,
                model="model-a",
                tracked_types=("theorem", "example"),
                sample_limit=1,
            )

            counts = report["counts"]
            self.assertEqual(counts["invalid_payload_schema"], 1)
            self.assertEqual(counts.get("files_seen", 0), 0)
            examples = report["examples"]["invalid_payload_schema"]
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0]["path"], str(bad_path))
            self.assertIn("response", examples[0]["error"])

    def test_render_text_reports_invalid_payload_schema_examples(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_path = self._write_model_part(
                root,
                "model-a",
                "1234.56789_part_001.json",
                {"response": "invalid"},
            )

            report = analyze_path(
                root,
                model="model-a",
                tracked_types=("theorem", "example"),
                sample_limit=1,
            )
            rendered = render_text(report)

            self.assertIn("invalid_payload_schema: 1", rendered)
            self.assertIn("invalid_payload_schema_examples:", rendered)
            self.assertIn(str(bad_path), rendered)
            self.assertIn("response", rendered)

    def test_repair_path_skips_invalid_payload_schema_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_path = self._write_model_part(
                root,
                "model-a",
                "1234.56789_part_001.json",
                {"response": "invalid"},
            )
            output_dir = root / "repaired"

            counts = repair_path(
                root,
                model="model-a",
                tracked_types=("theorem", "example"),
                canonicalize_labeled_system_numbers=True,
                rewrite_resolvable_targets=True,
                null_unresolvable_targets=True,
                in_place=False,
                output_dir=output_dir,
            )

            self.assertEqual(counts["invalid_payload_schema"], 1)
            self.assertEqual(counts.get("files_written", 0), 0)
            self.assertFalse((output_dir / bad_path.relative_to(root)).exists())


if __name__ == "__main__":
    unittest.main()
