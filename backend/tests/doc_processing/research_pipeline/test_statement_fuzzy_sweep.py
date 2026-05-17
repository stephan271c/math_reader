from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.sweep_statement_fuzzy_params import (
    LabelRecord,
    SweepProfile,
    build_case_id,
    compute_labeled_metrics,
    evaluate_profile,
    load_label_records,
    sync_review_labels,
)
from doc_processing.statement_verifier.normalize import normalize_statement_text
from doc_processing.statement_verifier.policy_eval import LoadedPaper
from doc_processing.statement_verifier.types import (
    Candidate,
    GoldStatement,
    tokenize_norm,
)


class StatementFuzzySweepTests(unittest.TestCase):
    def _mk_gold(self, idx: int, statement_type: str, text: str) -> GoldStatement:
        norm = normalize_statement_text(text)
        return GoldStatement(
            index=idx,
            statement_type=statement_type,
            content_raw=text,
            content_norm=norm,
            tokens=tokenize_norm(norm),
            norm_len=len(norm),
            label=f"g{idx}",
            line_number=idx * 10,
        )

    def _mk_candidate(self, idx: int, statement_type: str, text: str) -> Candidate:
        norm = normalize_statement_text(text)
        return Candidate(
            global_index=idx,
            statement_type=statement_type,
            statement_raw=text,
            statement_norm=norm,
            tokens=tokenize_norm(norm),
            norm_len=len(norm),
            part_file="paper_part_001.json",
            part_number=1,
            index_in_part=idx,
        )

    def _paper(
        self, gold: list[GoldStatement], candidates: list[Candidate]
    ) -> LoadedPaper:
        return LoadedPaper(
            paper_id="9999.12345",
            gold=gold,
            candidates=candidates,
            output_files=1,
            skipped_candidates=0,
        )

    def test_missing_statement_becomes_matched_as_thresholds_loosen(self) -> None:
        paper = self._paper(
            [
                self._mk_gold(
                    1, "theorem", "alpha beta gamma delta epsilon zeta eta theta"
                )
            ],
            [
                self._mk_candidate(
                    0, "theorem", "alpha beta gamma delta epsilon zeta eta"
                )
            ],
        )
        strict = SweepProfile(
            min_composite=95.0,
            min_token_set=95.0,
            min_partial=95.0,
            min_len_ratio=0.95,
        )
        lenient = SweepProfile(
            min_composite=70.0,
            min_token_set=60.0,
            min_partial=70.0,
            min_len_ratio=0.50,
        )

        strict_row, strict_review_rows, _ = evaluate_profile(
            [paper],
            strict,
            labels={},
            include_diagnostics=True,
        )
        lenient_row, _, _ = evaluate_profile(
            [paper],
            lenient,
            labels={},
            include_diagnostics=True,
        )

        self.assertEqual(strict_row["matched_total"], 0)
        self.assertEqual(strict_row["truncated_like"], 1)
        self.assertEqual(lenient_row["matched_total"], 1)
        self.assertEqual(lenient_row["missing"], 0)
        self.assertEqual(strict_review_rows[0]["case_kind"], "false_negative")

    def test_truncated_candidate_is_controlled_by_min_len_ratio(self) -> None:
        paper = self._paper(
            [
                self._mk_gold(
                    1,
                    "lemma",
                    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron",
                )
            ],
            [
                self._mk_candidate(
                    0, "lemma", "alpha beta gamma delta epsilon zeta eta theta"
                )
            ],
        )
        high_len_ratio = SweepProfile(
            min_composite=70.0,
            min_token_set=60.0,
            min_partial=70.0,
            min_len_ratio=0.90,
        )
        low_len_ratio = SweepProfile(
            min_composite=70.0,
            min_token_set=60.0,
            min_partial=70.0,
            min_len_ratio=0.40,
        )

        high_row, _, _ = evaluate_profile(
            [paper], high_len_ratio, labels={}, include_diagnostics=True
        )
        low_row, _, _ = evaluate_profile(
            [paper], low_len_ratio, labels={}, include_diagnostics=True
        )

        self.assertEqual(high_row["truncated_like"], 1)
        self.assertEqual(high_row["matched_total"], 0)
        self.assertEqual(low_row["matched_total"], 1)
        self.assertEqual(low_row["truncated_like"], 0)

    def test_case_id_is_stable_across_configs(self) -> None:
        first = build_case_id("9999.12345", 7, 22)
        second = build_case_id("9999.12345", 7, 22)
        different_candidate = build_case_id("9999.12345", 7, 23)

        self.assertEqual(first, second)
        self.assertNotEqual(first, different_candidate)

    def test_wrong_candidate_label_counts_as_false_positive_under_lenient_match(
        self,
    ) -> None:
        paper = self._paper(
            [self._mk_gold(1, "definition", "alpha beta gamma delta epsilon zeta")],
            [
                self._mk_candidate(
                    0, "definition", "alpha beta gamma delta epsilon unrelated"
                )
            ],
        )
        profile = SweepProfile(
            min_composite=45.0,
            min_token_set=45.0,
            min_partial=45.0,
            min_len_ratio=0.50,
        )
        case_id = build_case_id(paper.paper_id, 1, 0)
        labels = {
            case_id: LabelRecord(
                case_id=case_id,
                paper_id=paper.paper_id,
                gold_index=1,
                candidate_global_index=0,
                label="should_be_missing",
            )
        }

        row, review_rows, _ = evaluate_profile(
            [paper], profile, labels=labels, include_diagnostics=True
        )

        self.assertEqual(row["matched_total"], 1)
        self.assertEqual(row["labeled_false_positive"], 1)
        self.assertEqual(row["labeled_true_positive"], 0)
        self.assertTrue(
            any(item["case_kind"] == "false_positive" for item in review_rows)
        )

    def test_labeled_metrics_counts_recall_by_gold_statement(self) -> None:
        correct_case = build_case_id("p1", 1, 10)
        wrong_case = build_case_id("p1", 2, 11)
        labels = {
            correct_case: LabelRecord(correct_case, "p1", 1, 10, "correct_match"),
            wrong_case: LabelRecord(
                wrong_case, "p1", 2, 11, "should_match_different_candidate"
            ),
        }

        metrics = compute_labeled_metrics(
            labels, accepted_case_ids={correct_case, wrong_case}
        )

        self.assertEqual(metrics.true_positive, 1)
        self.assertEqual(metrics.false_positive, 1)
        self.assertEqual(metrics.false_negative, 1)
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.recall, 0.5)
        self.assertEqual(metrics.f1, 0.5)

    def test_review_labels_file_appends_missing_case_stubs_and_loads_labels(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path = Path(tmpdir) / "review_labels.csv"
            existing_case = build_case_id("p1", 1, 1)
            new_case = build_case_id("p1", 2, 2)
            with labels_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "case_id",
                        "paper_id",
                        "gold_index",
                        "candidate_global_index",
                        "gold_type",
                        "candidate_type",
                        "label",
                        "reviewer",
                        "notes",
                        "updated_at_utc",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": existing_case,
                        "paper_id": "p1",
                        "gold_index": 1,
                        "candidate_global_index": 1,
                        "gold_type": "theorem",
                        "candidate_type": "theorem",
                        "label": "correct_match",
                        "reviewer": "tester",
                        "notes": "",
                        "updated_at_utc": "2026-05-16T00:00:00Z",
                    }
                )

            sync_review_labels(
                labels_path,
                [
                    {
                        "case_id": existing_case,
                        "paper_id": "p1",
                        "gold_index": 1,
                        "candidate_global_index": 1,
                        "gold_type": "theorem",
                        "candidate_type": "theorem",
                    },
                    {
                        "case_id": new_case,
                        "paper_id": "p1",
                        "gold_index": 2,
                        "candidate_global_index": 2,
                        "gold_type": "lemma",
                        "candidate_type": "lemma",
                    },
                ],
            )

            rows = list(csv.DictReader(labels_path.open(newline="", encoding="utf-8")))
            loaded = load_label_records(labels_path)

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["label"], "correct_match")
            self.assertEqual(rows[1]["case_id"], new_case)
            self.assertEqual(rows[1]["label"], "")
            self.assertIn(existing_case, loaded)
            self.assertNotIn(new_case, loaded)


if __name__ == "__main__":
    unittest.main()
