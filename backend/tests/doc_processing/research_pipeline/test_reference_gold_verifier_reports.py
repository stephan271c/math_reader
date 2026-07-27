from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.aggregate_reference_verifier_reports import (
    aggregate_reports,
    discover_reports,
    write_outputs,
)


def _write_report(path: Path, reference_analysis: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"paper_id": path.parents[3].name, "reference_analysis": reference_analysis}
        ),
        encoding="utf-8",
    )


class ReferenceGoldVerifierReportTests(unittest.TestCase):
    def test_aggregates_ok_reference_analysis_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            processed = root / "processed_output"
            report_a = (
                processed
                / "1-100"
                / "1111.00001"
                / "llm_output"
                / "GLM-5"
                / "verification_report.json"
            )
            report_b = (
                processed
                / "1-100"
                / "1111.00002"
                / "llm_output"
                / "GLM-5"
                / "verification_report.json"
            )
            _write_report(
                report_a,
                {
                    "status": "ok",
                    "summary": {
                        "statements_total": 2,
                        "statements_with_gold_refs": 1,
                        "gold_total": 4,
                        "found_total": 3,
                        "missing_total": 1,
                        "extra_total": 2,
                        "gold_link_total": 2,
                        "correct_link_total": 1,
                        "missing_link_total": 1,
                        "extra_pred_link_total": 0,
                    },
                    "by_kind": {
                        "absolute": {
                            "gold_total": 4,
                            "found_total": 3,
                            "missing_total": 1,
                            "extra_total": 2,
                            "gold_link_total": 2,
                            "correct_link_total": 1,
                            "missing_link_total": 1,
                        }
                    },
                    "by_result_bucket": {
                        "matched": {
                            "gold_total": 4,
                            "found_total": 3,
                            "missing_total": 1,
                        }
                    },
                },
            )
            _write_report(
                report_b,
                {
                    "status": "ok",
                    "summary": {
                        "statements_total": 3,
                        "statements_with_gold_refs": 2,
                        "gold_total": 6,
                        "found_total": 2,
                        "missing_total": 4,
                        "extra_total": 1,
                        "gold_link_total": 3,
                        "correct_link_total": 2,
                        "missing_link_total": 1,
                        "extra_pred_link_total": 1,
                    },
                    "by_kind": {"semantic": {"gold_total": 6, "found_total": 2}},
                    "by_result_bucket": {
                        "covered": {"gold_total": 6, "found_total": 2}
                    },
                },
            )

            reports = discover_reports(
                processed, model="GLM-5", report_name="verification_report.json"
            )
            summary = aggregate_reports(
                reports,
                processed_root=processed,
                model="GLM-5",
                report_name="verification_report.json",
                run_id="test_run",
            )

            self.assertEqual(summary["reports_discovered"], 2)
            self.assertEqual(summary["reports_included"], 2)
            self.assertEqual(summary["reports_skipped"], 0)
            self.assertEqual(summary["totals"]["gold_total"], 10)
            self.assertEqual(summary["totals"]["found_total"], 5)
            self.assertEqual(summary["totals"]["missing_total"], 5)
            self.assertEqual(summary["mention_gold_coverage"], 0.5)
            self.assertEqual(summary["link_gold_coverage"], 0.6)
            self.assertEqual(summary["by_kind"]["absolute"]["gold_total"], 4)
            self.assertEqual(summary["by_kind"]["semantic"]["gold_total"], 6)
            self.assertEqual(summary["by_result_bucket"]["matched"]["gold_total"], 4)

    def test_skips_non_ok_reports_and_writes_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            processed = root / "processed_output"
            output_dir = root / "reports" / "reference_gold_verifier" / "test_run"
            ok_report = (
                processed
                / "1-100"
                / "1111.00001"
                / "llm_output"
                / "GLM-5"
                / "verification_report.json"
            )
            skipped_report = (
                processed
                / "1-100"
                / "1111.00002"
                / "llm_output"
                / "GLM-5"
                / "verification_report.json"
            )
            _write_report(
                ok_report,
                {
                    "status": "ok",
                    "summary": {
                        "gold_total": 1,
                        "found_total": 1,
                        "gold_link_total": 0,
                        "correct_link_total": 0,
                    },
                },
            )
            _write_report(
                skipped_report,
                {"status": "unavailable", "reason": "missing_resolved_report"},
            )

            reports = discover_reports(
                processed, model="GLM-5", report_name="verification_report.json"
            )
            summary = aggregate_reports(
                reports,
                processed_root=processed,
                model="GLM-5",
                report_name="verification_report.json",
                run_id="test_run",
            )
            write_outputs(summary, output_dir)

            self.assertEqual(summary["reports_included"], 1)
            self.assertEqual(summary["reports_skipped"], 1)
            self.assertEqual(summary["skipped_reasons"], {"missing_resolved_report": 1})
            self.assertIsNone(summary["link_gold_coverage"])

            written_summary = json.loads(
                (output_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(written_summary["totals"]["gold_total"], 1)

            with (output_dir / "summary.csv").open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], "test_run")
            self.assertEqual(rows[0]["gold_total"], "1")


if __name__ == "__main__":
    unittest.main()
