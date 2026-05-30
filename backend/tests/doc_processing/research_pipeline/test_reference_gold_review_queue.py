from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.build_reference_gold_review_queue import (
    QUEUE_FIELDS,
    build_queue_rows,
    select_split_report_paths,
    write_queue_outputs,
)


PAPER_ID = "1234.56789"


def _write_gold(data_root: Path, references: list[dict[str, object]]) -> Path:
    path = data_root / "1-100" / PAPER_ID / "statements.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "paper_id": PAPER_ID,
                "ref_objects": [],
                "statements": [
                    {
                        "type": "theorem",
                        "label": "thm:source",
                        "statement": "Source theorem.",
                        "line_number": 10,
                        "index": 0,
                        "references": references,
                    },
                    {
                        "type": "lemma",
                        "label": "lem:target",
                        "statement": "Target lemma.",
                        "line_number": 20,
                        "index": 1,
                        "references": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _report_path(processed_root: Path) -> Path:
    return (
        processed_root
        / "1-100"
        / PAPER_ID
        / "llm_output"
        / "GLM-5"
        / "verification_report.json"
    )


def _candidate(global_index: int, part_index: int, excerpt: str) -> dict[str, object]:
    return {
        "part_file": f"{PAPER_ID}_part_001.json",
        "part_number": 1,
        "index_in_part": part_index,
        "global_index": global_index,
        "type": "theorem" if part_index == 0 else "lemma",
        "excerpt": excerpt,
        "metrics": {},
    }


def _write_report(
    processed_root: Path,
    *,
    matches: list[dict[str, object]],
) -> Path:
    path = _report_path(processed_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "paper_id": PAPER_ID,
                "reference_analysis": {"status": "ok"},
                "matches": matches,
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_resolved(processed_root: Path, references: list[dict[str, object]]) -> None:
    path = _report_path(processed_root).parent / "resolved_statements.json"
    path.write_text(
        json.dumps(
            {
                "statements": [
                    {
                        "index": 0,
                        "part_file": f"{PAPER_ID}_part_001.json",
                        "part_statement_index": 0,
                        "statement": "Source theorem.",
                        "proof": None,
                        "references": references,
                    },
                    {
                        "index": 1,
                        "part_file": f"{PAPER_ID}_part_001.json",
                        "part_statement_index": 1,
                        "statement": "Target lemma.",
                        "proof": None,
                        "references": [],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )


def _matched_source(reference_comparison: dict[str, object]) -> dict[str, object]:
    return {
        "gold_index": 1,
        "gold_type": "theorem",
        "gold_label": "thm:source",
        "gold_excerpt": "Source theorem.",
        "result": "matched",
        "reason": "accepted",
        "best_same_type_candidate": _candidate(0, 0, "Source theorem."),
        "reference_comparison": reference_comparison,
    }


class ReferenceGoldReviewQueueTests(unittest.TestCase):
    def test_builds_missing_and_extra_mention_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            processed_root = root / "processed_output"
            _write_gold(
                data_root,
                [
                    {
                        "raw": "\\cref{lem:target}",
                        "kind": "absolute",
                        "target": "2.1",
                        "target_collection": "statements",
                        "target_index": 1,
                    }
                ],
            )
            report_path = _write_report(
                processed_root,
                matches=[
                    _matched_source(
                        {
                            "missing_signatures": [
                                {
                                    "signature": {
                                        "category": "target_statement",
                                        "key": "lemma|2.1",
                                        "kind": "absolute",
                                    },
                                    "count": 1,
                                }
                            ],
                            "extra_signatures": [
                                {
                                    "signature": {
                                        "category": "target_statement",
                                        "key": "theorem|3.1",
                                        "kind": "absolute",
                                    },
                                    "count": 1,
                                }
                            ],
                        }
                    )
                ],
            )
            _write_resolved(
                processed_root,
                [{"raw": "Theorem 3.1", "kind": "absolute", "target": "3.1"}],
            )

            rows = build_queue_rows(
                data_root=data_root,
                report_paths=[report_path],
                resolved_report_name="resolved_statements.json",
            )

            self.assertEqual(
                [row["case_kind"] for row in rows],
                ["missing_mention", "extra_mention", "missing_link"],
            )
            missing = rows[0]
            extra = rows[1]
            self.assertEqual(missing["gold_signature"], "target_statement|lemma|2.1")
            self.assertEqual(missing["gold_reference_raw"], "\\cref{lem:target}")
            self.assertEqual(
                extra["predicted_signature"], "target_statement|theorem|3.1"
            )
            self.assertEqual(extra["predicted_reference_raw"], "Theorem 3.1")
            self.assertEqual(missing["label"], "")
            self.assertEqual(extra["updated_at_utc"], "")

    def test_builds_statement_unmatched_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            processed_root = root / "processed_output"
            _write_gold(
                data_root,
                [
                    {
                        "raw": "\\cref{lem:target}",
                        "kind": "absolute",
                        "target": "2.1",
                        "target_collection": "statements",
                        "target_index": 1,
                    }
                ],
            )
            report_path = _write_report(
                processed_root,
                matches=[
                    {
                        "gold_index": 1,
                        "gold_type": "theorem",
                        "gold_label": "thm:source",
                        "gold_excerpt": "Source theorem.",
                        "result": "missing",
                        "reason": "source_statement_unmatched",
                    }
                ],
            )

            rows = build_queue_rows(
                data_root=data_root,
                report_paths=[report_path],
                resolved_report_name="resolved_statements.json",
            )

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["case_kind"], "statement_unmatched")
            self.assertEqual(rows[0]["diagnostic_reason"], "source_statement_unmatched")

    def test_builds_link_rows_and_stable_case_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            processed_root = root / "processed_output"
            _write_gold(
                data_root,
                [
                    {
                        "raw": "\\cref{lem:target}",
                        "kind": "absolute",
                        "target": "2.1",
                        "target_collection": "statements",
                        "target_index": 1,
                    }
                ],
            )
            report_path = _write_report(
                processed_root,
                matches=[
                    _matched_source({"missing_signatures": [], "extra_signatures": []}),
                    {
                        "gold_index": 2,
                        "gold_type": "lemma",
                        "gold_label": "lem:target",
                        "gold_excerpt": "Target lemma.",
                        "result": "matched",
                        "reason": "accepted",
                        "best_same_type_candidate": _candidate(1, 1, "Target lemma."),
                        "reference_comparison": {},
                    },
                ],
            )
            _write_resolved(
                processed_root,
                [
                    {
                        "raw": "Lemma 2.1",
                        "kind": "absolute",
                        "target": "2.1",
                        "resolved_index": 0,
                    }
                ],
            )

            rows = build_queue_rows(
                data_root=data_root,
                report_paths=[report_path],
                resolved_report_name="resolved_statements.json",
            )

            kinds = [row["case_kind"] for row in rows]
            self.assertIn("missing_link", kinds)
            self.assertIn("extra_link", kinds)
            missing_link = next(
                row for row in rows if row["case_kind"] == "missing_link"
            )
            extra_link = next(row for row in rows if row["case_kind"] == "extra_link")
            self.assertEqual(missing_link["gold_link_signature"], "statement|1")
            self.assertEqual(extra_link["predicted_link_signature"], "statement|0")
            self.assertEqual(missing_link["case_id"], "aa4c1f51347736ee")
            self.assertEqual(extra_link["case_id"], "34635d18a9bdec59")

    def test_writes_empty_label_file_with_queue_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "run"
            rows = [{field: "" for field in QUEUE_FIELDS}]
            rows[0]["case_id"] = "abc123"
            rows[0]["paper_id"] = PAPER_ID

            write_queue_outputs(rows, output_dir, split="train")

            with (output_dir / "train_review_queue.csv").open(
                newline="", encoding="utf-8"
            ) as fh:
                queue_rows = list(csv.DictReader(fh))
            with (output_dir / "train_review_labels.csv").open(
                newline="", encoding="utf-8"
            ) as fh:
                label_rows = list(csv.DictReader(fh))
                label_fields = fh.readline()

            self.assertEqual(queue_rows[0]["case_id"], "abc123")
            self.assertEqual(label_rows, [])
            self.assertEqual(label_fields, "")
            self.assertEqual(
                (output_dir / "train_review_labels.csv")
                .read_text(encoding="utf-8")
                .splitlines()[0]
                .split(","),
                list(QUEUE_FIELDS),
            )

    def test_builds_unavailable_gold_signature_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            processed_root = root / "processed_output"
            _write_gold(
                data_root,
                [
                    {
                        "raw": "\\cref{missing}",
                        "kind": "absolute",
                        "target": "",
                        "target_collection": "statements",
                        "target_index": 99,
                    }
                ],
            )
            report_path = _write_report(
                processed_root,
                matches=[
                    _matched_source({"missing_signatures": [], "extra_signatures": []})
                ],
            )
            _write_resolved(processed_root, [])

            rows = build_queue_rows(
                data_root=data_root,
                report_paths=[report_path],
                resolved_report_name="resolved_statements.json",
            )

            self.assertTrue(
                any(row["case_kind"] == "unavailable_gold_signature" for row in rows)
            )

    def test_select_split_report_paths_uses_train_and_eval_scopes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            processed_root = root / "processed_output"

            for bucket, paper_ids in {
                "1-100": ["1000.00001"],
                "101-200": ["1000.00002"],
                "201-300": ["1000.00003"],
                "301-400": ["1000.00004", "1000.00005", "1000.00006"],
            }.items():
                for paper_id in paper_ids:
                    gold_path = data_root / bucket / paper_id / "statements.json"
                    gold_path.parent.mkdir(parents=True, exist_ok=True)
                    gold_path.write_text(
                        json.dumps({"statements": []}), encoding="utf-8"
                    )
                    report_path = (
                        processed_root
                        / bucket
                        / paper_id
                        / "llm_output"
                        / "GLM-5"
                        / "verification_report.json"
                    )
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    report_path.write_text(
                        json.dumps({"paper_id": paper_id}), encoding="utf-8"
                    )

            train_reports, train_papers = select_split_report_paths(
                data_root=data_root,
                processed_root=processed_root,
                model="GLM-5",
                report_name="verification_report.json",
                split="train",
            )
            eval_reports, eval_papers = select_split_report_paths(
                data_root=data_root,
                processed_root=processed_root,
                model="GLM-5",
                report_name="verification_report.json",
                split="eval",
                eval_limit=2,
            )

            self.assertEqual(train_papers, ["1000.00001", "1000.00002", "1000.00003"])
            self.assertEqual(len(train_reports), 3)
            self.assertEqual(eval_papers, ["1000.00004", "1000.00005"])
            self.assertEqual(len(eval_reports), 2)


if __name__ == "__main__":
    unittest.main()
