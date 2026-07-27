from __future__ import annotations

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.sweep_reference_fuzzy_params import (
    LabelRecord,
    ResolvedReport,
    SweepProfile,
    build_case_id,
    build_one_sided_case_id,
    compute_labeled_metrics,
    evaluate_profile,
    load_label_records,
    run_sweep,
    sync_review_labels,
)
from doc_processing.research_pipeline.s06_analysis.sweep_reference_fuzzy_weights import (
    FIXED_RECOMMENDED_THRESHOLDS,
    PRODUCTION_WEIGHTS,
    REFERENCE_REVIEW_LABEL_FIELDS,
    _aggregate_review_queue,
    _read_label_rows,
    _render_report,
    iter_simplex_weights,
    iter_threshold_mode_profiles,
    sync_review_labels_with_provenance,
    validate_profile_count,
)


class ReferenceFuzzySweepTests(unittest.TestCase):
    def _report(self, statements: list[dict]) -> ResolvedReport:
        return ResolvedReport(
            paper_id="9999.12345",
            path="/tmp/9999.12345/resolved_statements.json",
            statements=statements,
        )

    def _statement(self, proof: str, references: list[dict]) -> dict:
        return {
            "index": 0,
            "type": "Remark",
            "author_label": "R1",
            "system_number": "R1",
            "statement": "A remark.",
            "proof": proof,
            "part_file": "9999.12345_part_001.json",
            "part_statement_index": 0,
            "references": references,
        }

    def test_near_locator_becomes_wrong_locator_as_thresholds_loosen(self) -> None:
        report = self._report(
            [
                self._statement(
                    "By Lemma 3.20 we conclude.",
                    [{"raw": "Lemma 3.21", "kind": "absolute", "target": "3.21"}],
                )
            ]
        )
        strict = SweepProfile(98.0, 98.0, 99.0, 99.0, 8.0)
        lenient = SweepProfile(70.0, 70.0, 70.0, 70.0, 6.0)

        strict_row, strict_review_rows, _ = evaluate_profile(
            [report], strict, labels={}
        )
        lenient_row, _, _ = evaluate_profile([report], lenient, labels={})

        self.assertEqual(strict_row["same_type_wrong_locator_total"], 0)
        self.assertEqual(strict_row["structured_only_total"], 1)
        self.assertEqual(strict_row["programmatic_only_total"], 1)
        self.assertEqual(strict_review_rows[0]["case_kind"], "false_negative")
        self.assertEqual(lenient_row["same_type_wrong_locator_total"], 1)

    def test_wrong_pair_label_counts_as_false_positive_under_lenient_match(
        self,
    ) -> None:
        report = self._report(
            [
                self._statement(
                    "By Theorem 2.2 we conclude.",
                    [{"raw": "Theorem 2.1", "kind": "absolute", "target": "2.1"}],
                )
            ]
        )
        profile = SweepProfile(40.0, 40.0, 40.0, 40.0, 0.0)
        case_id = build_case_id(
            "9999.12345", 0, "statement:theorem|2.1", "statement:theorem|2.2"
        )
        labels = {
            case_id: LabelRecord(
                case_id=case_id,
                paper_id="9999.12345",
                statement_index=0,
                structured_identity="statement:theorem|2.1",
                programmatic_identity="statement:theorem|2.2",
                label="should_remain_separate",
            )
        }

        row, review_rows, _ = evaluate_profile([report], profile, labels=labels)

        self.assertEqual(row["same_type_wrong_locator_total"], 1)
        self.assertEqual(row["labeled_false_positive"], 1)
        self.assertTrue(
            any(item["case_kind"] == "false_positive" for item in review_rows)
        )

    def test_case_id_is_stable_across_runs(self) -> None:
        case_id = build_case_id("p1", 7, "statement:lemma|1", "statement:lemma|2")
        different = build_case_id("p1", 7, "statement:lemma|1", "statement:lemma|3")

        self.assertEqual(case_id, "ae849a5e7bcae10a")
        self.assertNotEqual(case_id, different)

    def test_one_sided_structured_only_review_row_has_stable_case_id(self) -> None:
        report = self._report(
            [
                self._statement(
                    "No referenced theorem appears here.",
                    [{"raw": "Lemma 9.1", "kind": "absolute", "target": "9.1"}],
                )
            ]
        )
        profile = SweepProfile(78.0, 72.0, 88.0, 78.0, 8.0)

        _, review_rows, accepted_case_ids = evaluate_profile(
            [report], profile, labels={}
        )
        row = next(
            item
            for item in review_rows
            if item["case_kind"] == "structured_only_unmatched"
        )

        self.assertEqual(row["unmatched_side"], "structured")
        self.assertEqual(row["structured_identity"], "statement:lemma|9.1")
        self.assertEqual(row["programmatic_identity"], "")
        self.assertEqual(row["case_id"], "db7d447384d0b312")
        self.assertNotIn(row["case_id"], accepted_case_ids)

    def test_one_sided_programmatic_only_review_row_has_stable_case_id(self) -> None:
        report = self._report([self._statement("By Proposition 4.2 we conclude.", [])])
        profile = SweepProfile(78.0, 72.0, 88.0, 78.0, 8.0)

        _, review_rows, accepted_case_ids = evaluate_profile(
            [report], profile, labels={}
        )
        row = next(
            item
            for item in review_rows
            if item["case_kind"] == "programmatic_only_unmatched"
        )

        self.assertEqual(row["unmatched_side"], "programmatic")
        self.assertEqual(row["structured_identity"], "")
        self.assertEqual(row["programmatic_identity"], "statement:proposition|4.2")
        self.assertEqual(row["case_id"], "60e4c36db8d10e6a")
        self.assertNotIn(row["case_id"], accepted_case_ids)

    def test_one_sided_review_queue_csv_preserves_unmatched_side(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            report_dir = root / "processed" / "9999.12345" / "llm_output" / "GLM-5"
            report_dir.mkdir(parents=True)
            (report_dir / "resolved_statements.json").write_text(
                json.dumps(
                    {
                        "statements": [
                            self._statement(
                                "No referenced theorem appears here.",
                                [
                                    {
                                        "raw": "Lemma 9.1",
                                        "kind": "absolute",
                                        "target": "9.1",
                                    }
                                ],
                            )
                        ]
                    }
                ),
                encoding="utf-8",
            )

            run_sweep(
                argparse.Namespace(
                    run_id="run1",
                    output_root=root / "out",
                    labels_csv=None,
                    model="GLM-5",
                    report_name="resolved_statements.json",
                    processed_dir=root / "processed",
                    limit_reports=None,
                    ambig_min_composite_values="78",
                    ambig_min_edit_values="72",
                    high_min_composite_values="88",
                    high_min_edit_values="82",
                    margin_min_values="8",
                    max_profiles=None,
                    workers=1,
                )
            )

            rows = list(
                csv.DictReader(
                    (root / "out" / "run1" / "review_queue.csv").open(
                        newline="", encoding="utf-8"
                    )
                )
            )

        self.assertEqual(rows[0]["case_kind"], "structured_only_unmatched")
        self.assertEqual(rows[0]["unmatched_side"], "structured")

    def test_one_sided_rows_are_aggregated_and_written_to_label_csv(self) -> None:
        report = self._report(
            [
                self._statement(
                    "By Lemma 9.4 and Proposition 4.2.",
                    [{"raw": "Lemma 9.1", "kind": "absolute", "target": "9.1"}],
                )
            ]
        )
        profile = SweepProfile(98.0, 98.0, 99.0, 99.0, 8.0)
        _, review_rows, _ = evaluate_profile([report], profile, labels={})
        aggregated = _aggregate_review_queue(review_rows)

        with tempfile.TemporaryDirectory() as tmpdir:
            rows = sync_review_labels_with_provenance(
                Path(tmpdir) / "review_labels.csv",
                aggregated,
                {},
                run_id="run1",
                generated_at_utc="2026-05-18T00:00:00Z",
            )

        cases_by_kind = {
            row["source_case_kinds"]: row
            for row in rows
            if "unmatched" in row["source_case_kinds"]
        }
        self.assertIn("structured_only_unmatched", cases_by_kind)
        self.assertIn("programmatic_only_unmatched", cases_by_kind)
        self.assertEqual(
            cases_by_kind["structured_only_unmatched"]["case_origin"],
            "generated_weight_sweep",
        )
        self.assertEqual(
            cases_by_kind["programmatic_only_unmatched"]["generated_by_run_id"],
            "run1",
        )
        self.assertEqual(
            cases_by_kind["structured_only_unmatched"]["source_config_id"],
            "ac98_ae98_hc99_he99_m8",
        )

    def test_labeled_metrics_counts_recall_by_structured_reference(self) -> None:
        correct_case = build_case_id("p1", 1, "statement:lemma|1", "statement:lemma|2")
        wrong_case = build_case_id(
            "p1", 2, "statement:theorem|3", "statement:theorem|4"
        )
        labels = {
            correct_case: LabelRecord(
                correct_case,
                "p1",
                1,
                "statement:lemma|1",
                "statement:lemma|2",
                "correct_pair",
            ),
            wrong_case: LabelRecord(
                wrong_case,
                "p1",
                2,
                "statement:theorem|3",
                "statement:theorem|4",
                "should_pair_different_reference",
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

    def test_labeled_metrics_reports_zero_f1_when_precision_and_recall_are_zero(
        self,
    ) -> None:
        correct_case = build_case_id("p1", 1, "statement:lemma|1", "statement:lemma|2")
        wrong_case = build_case_id(
            "p1", 2, "statement:theorem|3", "statement:theorem|4"
        )
        labels = {
            correct_case: LabelRecord(
                correct_case,
                "p1",
                1,
                "statement:lemma|1",
                "statement:lemma|2",
                "correct_pair",
            ),
            wrong_case: LabelRecord(
                wrong_case,
                "p1",
                2,
                "statement:theorem|3",
                "statement:theorem|4",
                "should_remain_separate",
            ),
        }

        metrics = compute_labeled_metrics(labels, accepted_case_ids={wrong_case})

        self.assertEqual(metrics.true_positive, 0)
        self.assertEqual(metrics.false_positive, 1)
        self.assertEqual(metrics.false_negative, 1)
        self.assertEqual(metrics.precision, 0.0)
        self.assertEqual(metrics.recall, 0.0)
        self.assertEqual(metrics.f1, 0.0)

    def test_labeled_metrics_ignore_one_sided_labels_for_pair_f1(self) -> None:
        one_sided_case = build_one_sided_case_id(
            "programmatic_only", "p1", 1, "statement:lemma|2"
        )
        labels = {
            one_sided_case: LabelRecord(
                one_sided_case,
                "p1",
                1,
                "",
                "statement:lemma|2",
                "bad_programmatic_reference",
            )
        }

        metrics = compute_labeled_metrics(labels, accepted_case_ids={one_sided_case})

        self.assertEqual(metrics.true_positive, 0)
        self.assertEqual(metrics.false_positive, 0)
        self.assertEqual(metrics.false_negative, 0)
        self.assertIsNone(metrics.precision)
        self.assertIsNone(metrics.recall)
        self.assertIsNone(metrics.f1)

    def test_review_labels_file_appends_missing_case_stubs_and_loads_labels(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path = Path(tmpdir) / "review_labels.csv"
            existing_case = build_case_id(
                "p1", 1, "statement:lemma|1", "statement:lemma|2"
            )
            new_case = build_case_id(
                "p1", 2, "statement:theorem|3", "statement:theorem|4"
            )
            with labels_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "case_id",
                        "paper_id",
                        "statement_index",
                        "structured_identity",
                        "programmatic_identity",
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
                        "statement_index": 1,
                        "structured_identity": "statement:lemma|1",
                        "programmatic_identity": "statement:lemma|2",
                        "label": "correct_pair",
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
                        "statement_index": 1,
                        "structured_identity": "statement:lemma|1",
                        "programmatic_identity": "statement:lemma|2",
                    },
                    {
                        "case_id": new_case,
                        "paper_id": "p1",
                        "statement_index": 2,
                        "structured_identity": "statement:theorem|3",
                        "programmatic_identity": "statement:theorem|4",
                    },
                ],
            )

            rows = list(csv.DictReader(labels_path.open(newline="", encoding="utf-8")))
            loaded = load_label_records(labels_path)

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["label"], "correct_pair")
            self.assertEqual(rows[1]["case_id"], new_case)
            self.assertEqual(rows[1]["label"], "")
            self.assertIn(existing_case, loaded)
            self.assertNotIn(new_case, loaded)

    def test_reference_weight_simplex_contains_current_formula(self) -> None:
        weights = iter_simplex_weights(step=0.05, min_weight=0.05)

        self.assertEqual(len(weights), 171)
        self.assertEqual(weights[0].edit, 0.05)
        self.assertEqual(weights[0].partial, 0.05)
        self.assertEqual(weights[0].prefix, 0.90)
        self.assertEqual(weights[85].edit, 0.30)
        self.assertEqual(weights[85].partial, 0.30)
        self.assertEqual(weights[85].prefix, 0.40)
        self.assertEqual(weights[-1].edit, 0.90)
        self.assertEqual(weights[-1].partial, 0.05)
        self.assertEqual(weights[-1].prefix, 0.05)
        self.assertIn(PRODUCTION_WEIGHTS, weights)
        self.assertEqual(weights.index(PRODUCTION_WEIGHTS), 119)
        self.assertTrue(
            all(
                abs(weight.edit + weight.partial + weight.prefix - 1.0) < 1e-9
                for weight in weights
            )
        )
        self.assertTrue(
            all(
                min(weight.edit, weight.partial, weight.prefix) >= 0.05
                for weight in weights
            )
        )

    def test_reference_fuzzy_tie_breaking_is_deterministic(self) -> None:
        report = self._report(
            [
                self._statement(
                    "By Lemma 2.0 and Lemma 2.2.",
                    [{"raw": "Lemma 2.1", "kind": "absolute", "target": "2.1"}],
                )
            ]
        )
        profile = SweepProfile(40.0, 40.0, 40.0, 40.0, 0.0)

        row, review_rows, accepted_case_ids = evaluate_profile(
            [report], profile, labels={}
        )

        selected_case_id = build_case_id(
            "9999.12345",
            0,
            "statement:lemma|2.1",
            "statement:lemma|2.2",
        )
        tied_unselected_case_id = build_case_id(
            "9999.12345",
            0,
            "statement:lemma|2.1",
            "statement:lemma|2.0",
        )
        rows_by_case = {review_row["case_id"]: review_row for review_row in review_rows}

        self.assertEqual(row["same_type_wrong_locator_total"], 1)
        self.assertEqual(row["programmatic_only_total"], 1)
        self.assertIn(selected_case_id, accepted_case_ids)
        self.assertNotIn(tied_unselected_case_id, accepted_case_ids)
        self.assertEqual(
            rows_by_case[selected_case_id]["current_result"], "same_type_wrong_locator"
        )
        self.assertEqual(
            rows_by_case[tied_unselected_case_id]["case_kind"], "false_negative"
        )
        self.assertEqual(
            rows_by_case[selected_case_id]["composite"],
            rows_by_case[tied_unselected_case_id]["composite"],
        )

    def test_reference_fixed_threshold_mode_only_varies_weights(self) -> None:
        profiles = iter_threshold_mode_profiles(
            threshold_mode="fixed-recommended",
            weights=iter_simplex_weights(step=0.05, min_weight=0.05),
            ambig_min_composite_values=[72.0, 78.0, 82.0],
            ambig_min_edit_values=[68.0, 72.0, 76.0],
            high_min_composite_values=[84.0, 88.0, 92.0],
            high_min_edit_values=[78.0, 82.0, 86.0],
            margin_min_values=[6.0, 8.0, 10.0],
        )

        self.assertEqual(len(profiles), 171)
        self.assertTrue(
            all(
                profile.ambig_min_composite
                == FIXED_RECOMMENDED_THRESHOLDS["ambig_min_composite"]
                for profile in profiles
            )
        )
        self.assertTrue(
            all(
                profile.high_min_edit == FIXED_RECOMMENDED_THRESHOLDS["high_min_edit"]
                for profile in profiles
            )
        )
        self.assertEqual({profile.margin_min for profile in profiles}, {8.0})

    def test_reference_large_grid_requires_allow_flag(self) -> None:
        with self.assertRaises(ValueError):
            validate_profile_count(5001, allow_large_grid=False)

        validate_profile_count(5001, allow_large_grid=True)

    def test_reference_weight_config_id_includes_weights_and_fixed_config(self) -> None:
        [profile] = iter_threshold_mode_profiles(
            threshold_mode="fixed-recommended",
            weights=[PRODUCTION_WEIGHTS],
            ambig_min_composite_values=[1.0],
            ambig_min_edit_values=[2.0],
            high_min_composite_values=[3.0],
            high_min_edit_values=[4.0],
            margin_min_values=[5.0],
            weight_names={PRODUCTION_WEIGHTS: "production"},
        )

        self.assertEqual(
            profile.config_id,
            "we0p45_wp0p2_wx0p35_ac78_ae72_hc88_he78_m8",
        )

    def test_reference_weight_label_provenance_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path = Path(tmpdir) / "review_labels.csv"
            seed_path = Path(tmpdir) / "seed.csv"
            seed_case = "seeded"
            generated_case = "generated"
            with seed_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=REFERENCE_REVIEW_LABEL_FIELDS
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": seed_case,
                        "paper_id": "p1",
                        "statement_index": 1,
                        "structured_identity": "statement:lemma|1",
                        "programmatic_identity": "statement:lemma|2",
                        "label": "correct_pair",
                    }
                )

            seed_rows = _read_label_rows([seed_path], seed_origin=True)
            rows = sync_review_labels_with_provenance(
                labels_path,
                [
                    {
                        "case_id": generated_case,
                        "paper_id": "p1",
                        "statement_index": 2,
                        "structured_identity": "statement:theorem|3",
                        "programmatic_identity": "statement:theorem|4",
                        "config_id": "we0p45_wp0p2_wx0p35_ac78_ae72_hc88_he78_m8",
                        "weight_profile": "production",
                        "composite_edit_weight": 0.45,
                        "composite_partial_weight": 0.20,
                        "composite_prefix_weight": 0.35,
                        "ambig_min_composite": 78.0,
                        "ambig_min_edit": 72.0,
                        "high_min_composite": 88.0,
                        "high_min_edit": 78.0,
                        "margin_min": 8.0,
                        "case_kind": "false_positive",
                        "risk_reasons": "accepted_case_missing_label",
                    }
                ],
                seed_rows,
                run_id="run1",
                generated_at_utc="2026-05-18T00:00:00Z",
            )

            rows_by_case = {row["case_id"]: row for row in rows}
            self.assertEqual(
                rows_by_case[seed_case]["case_origin"], "seeded_fuzzy_label"
            )
            self.assertEqual(
                rows_by_case[seed_case]["seed_label_source_path"], str(seed_path)
            )
            self.assertEqual(
                rows_by_case[generated_case]["case_origin"],
                "generated_weight_sweep",
            )
            self.assertEqual(
                rows_by_case[generated_case]["generated_by_run_id"], "run1"
            )
            self.assertEqual(rows_by_case[generated_case]["source_edit_weight"], 0.45)
            self.assertEqual(
                rows_by_case[generated_case]["source_high_min_edit"],
                78.0,
            )

    def test_reference_weight_report_identifies_fixed_thresholds_and_grid_size(
        self,
    ) -> None:
        row = {
            "split": "train",
            "weight_profile": "production",
            "config_id": "we0p45_wp0p2_wx0p35_ac78_ae72_hc88_he78_m8",
            "composite_edit_weight": 0.45,
            "composite_partial_weight": 0.20,
            "composite_prefix_weight": 0.35,
            "ambig_min_composite": 78.0,
            "ambig_min_edit": 72.0,
            "high_min_composite": 88.0,
            "high_min_edit": 78.0,
            "margin_min": 8.0,
            "labeled_precision": 0.0,
            "labeled_recall": 0.0,
            "labeled_f1": 0.0,
            "labeled_true_positive": 0,
            "labeled_false_positive": 0,
            "labeled_false_negative": 1,
            "new_unlabeled_accepted_vs_baseline": 0,
            "ambiguous_total": 0,
            "same_type_wrong_locator_total": 0,
            "structured_only_total": 0,
            "programmatic_only_total": 0,
        }
        text = _render_report(
            {
                "run_id": "run1",
                "train_rows": [row],
                "eval_rows": [],
                "selected_train": row,
                "selected_eval": None,
                "eval_oracle": None,
                "baseline_train": row,
                "baseline_eval": None,
                "label_counts": {},
                "fixed_thresholds": FIXED_RECOMMENDED_THRESHOLDS,
                "diagnostic_selection": True,
                "train_buckets": ("1-100", "101-200", "201-300"),
                "eval_bucket": "301-400",
                "model": "GLM-5",
                "threshold_mode": "fixed-recommended",
                "min_weight": 0.05,
                "weight_step": 0.05,
                "weight_profile_count": 171,
                "output_dir": "/tmp/out",
                "train_review_rows": [],
                "eval_review_rows": [],
                "train_review_scope_counts": {
                    "fuzzy_pair_review_cases": 2,
                    "structured_only_review_cases": 3,
                    "programmatic_only_review_cases": 4,
                },
                "eval_review_scope_counts": {
                    "fuzzy_pair_review_cases": 0,
                    "structured_only_review_cases": 0,
                    "programmatic_only_review_cases": 0,
                },
                "train_unlabeled_count": 0,
                "eval_unlabeled_count": 0,
            }
        )

        self.assertIn("Threshold mode: `fixed-recommended`", text)
        self.assertIn("high_min_edit=78.0", text)
        self.assertIn("Weight profile count: `171`", text)
        self.assertIn("Train structured-only review cases: `3`", text)
        self.assertIn("Total eval review cases: `0`", text)


if __name__ == "__main__":
    unittest.main()
