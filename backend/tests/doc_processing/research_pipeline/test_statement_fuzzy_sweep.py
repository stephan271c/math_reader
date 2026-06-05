from __future__ import annotations

import csv
import json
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
from doc_processing.research_pipeline.s06_analysis.sweep_statement_full_grid import (
    CURRENT_BASELINE_WEIGHTS,
    FULL_REVIEW_LABEL_FIELDS,
    _aggregate_review_queue,
    _load_profile_rows,
    _read_label_rows,
    _select_train_config,
    _sync_labels,
    iter_threshold_mode_profiles,
    iter_simplex_weights,
    validate_profile_count,
)
from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_eval import (
    LoadedPaper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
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
        case_id = build_case_id("9999.12345", 7, 22)
        different_candidate = build_case_id("9999.12345", 7, 23)

        self.assertEqual(case_id, "c3fe56aa34f821f5")
        self.assertNotEqual(case_id, different_candidate)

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

    def test_cached_profile_rows_refresh_label_dependent_metrics(self) -> None:
        correct_case = build_case_id("p1", 1, 10)
        wrong_case = build_case_id("p1", 2, 11)
        with tempfile.TemporaryDirectory() as tmpdir:
            results_path = Path(tmpdir) / "profile_results.jsonl"
            record = {
                "index": 0,
                "config_id": "candidate_config",
                "accepted_case_ids": [correct_case, wrong_case],
                "row": {
                    "config_id": "candidate_config",
                    "labeled_true_positive": 0,
                    "labeled_false_positive": 0,
                    "labeled_false_negative": 0,
                    "labeled_precision": None,
                    "labeled_recall": None,
                    "labeled_f1": None,
                    "accepted_case_count": 0,
                    "unlabeled_accepted": 2,
                },
            }
            results_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            labels = {
                correct_case: LabelRecord(correct_case, "p1", 1, 10, "correct_match"),
                wrong_case: LabelRecord(wrong_case, "p1", 2, 11, "should_be_missing"),
            }

            [row] = _load_profile_rows(results_path, labels)

        self.assertEqual(row["accepted_case_count"], 2)
        self.assertEqual(row["unlabeled_accepted"], 0)
        self.assertEqual(row["labeled_true_positive"], 1)
        self.assertEqual(row["labeled_false_positive"], 1)
        self.assertEqual(row["labeled_precision"], 0.5)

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

    def test_full_grid_label_sync_writes_provenance_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            seed_path = tmp_path / "seed_labels.csv"
            output_path = tmp_path / "train_review_labels.csv"
            seeded_case = build_case_id("p1", 1, 4)
            generated_case = build_case_id("p2", 3, 9)
            with seed_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FULL_REVIEW_LABEL_FIELDS)
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": seeded_case,
                        "paper_id": "p1",
                        "gold_index": 1,
                        "candidate_global_index": 4,
                        "gold_type": "lemma",
                        "candidate_type": "lemma",
                        "label": "correct_match",
                        "reviewer": "tester",
                        "notes": "seeded note",
                        "updated_at_utc": "2026-05-16T00:00:00Z",
                    }
                )

            seed_rows = _read_label_rows([seed_path], seed_origin=True)
            review_rows = [
                {
                    "case_id": generated_case,
                    "paper_id": "p2",
                    "gold_index": 3,
                    "candidate_global_index": 9,
                    "gold_type": "theorem",
                    "candidate_type": "theorem",
                    "example_config_id": "wts0p45_wtr0p2_wp0p35_mc84_ts72_mp75_lr0p5",
                    "example_weight_profile": "wts0p45_wtr0p2_wp0p35",
                    "example_token_set_weight": 0.45,
                    "example_token_ratio_weight": 0.20,
                    "example_partial_weight": 0.35,
                    "example_min_composite": 84.0,
                    "example_min_token_set": 72.0,
                    "example_min_partial": 75.0,
                    "example_min_len_ratio_threshold": 0.50,
                    "surfaced_by_case_kinds": "accepted;accepted_unlabeled",
                    "risk_reasons": "accepted_case_missing_label",
                }
            ]

            label_rows, unlabeled_rows = _sync_labels(
                output_path,
                review_rows,
                seed_rows,
                run_id="run123",
                generated_at_utc="2026-05-18T00:00:00+00:00",
            )
            rows_by_case = {row["case_id"]: row for row in label_rows}

            self.assertEqual(len(unlabeled_rows), 1)
            self.assertEqual(
                rows_by_case[seeded_case]["case_origin"], "seeded_fuzzy_label"
            )
            self.assertEqual(
                rows_by_case[seeded_case]["seed_label_source_path"], str(seed_path)
            )
            self.assertEqual(rows_by_case[seeded_case]["label"], "correct_match")
            self.assertEqual(
                rows_by_case[generated_case]["case_origin"],
                "generated_weight_sweep",
            )
            self.assertEqual(
                rows_by_case[generated_case]["source_config_id"],
                "wts0p45_wtr0p2_wp0p35_mc84_ts72_mp75_lr0p5",
            )
            self.assertEqual(
                rows_by_case[generated_case]["source_token_set_weight"], 0.45
            )
            self.assertEqual(
                rows_by_case[generated_case]["source_case_kinds"],
                "accepted;accepted_unlabeled",
            )

    def test_full_grid_weight_simplex_contains_current_formula(self) -> None:
        weights = iter_simplex_weights(step=0.05, min_weight=0.05)

        self.assertEqual(len(weights), 171)
        self.assertEqual(weights[0].token_set, 0.05)
        self.assertEqual(weights[0].token_ratio, 0.05)
        self.assertEqual(weights[0].partial, 0.90)
        self.assertEqual(weights[85].token_set, 0.30)
        self.assertEqual(weights[85].token_ratio, 0.30)
        self.assertEqual(weights[85].partial, 0.40)
        self.assertEqual(weights[-1].token_set, 0.90)
        self.assertEqual(weights[-1].token_ratio, 0.05)
        self.assertEqual(weights[-1].partial, 0.05)
        self.assertIn(CURRENT_BASELINE_WEIGHTS, weights)
        self.assertEqual(weights.index(CURRENT_BASELINE_WEIGHTS), 130)
        self.assertTrue(
            all(
                abs(weight.token_set + weight.token_ratio + weight.partial - 1.0) < 1e-9
                for weight in weights
            )
        )
        self.assertTrue(
            all(
                min(weight.token_set, weight.token_ratio, weight.partial) >= 0.05
                for weight in weights
            )
        )

    def test_fixed_threshold_mode_generates_weight_only_profiles(self) -> None:
        weights = iter_simplex_weights(step=0.05, min_weight=0.05)

        profiles = iter_threshold_mode_profiles(
            threshold_mode="fixed-recommended",
            min_composite_values=[72.0, 75.0, 78.0, 81.0, 84.0],
            min_token_set_values=[64.0, 68.0, 72.0, 76.0, 80.0],
            min_partial_values=[75.0, 80.0, 86.0, 90.0],
            min_len_ratio_values=[0.50, 0.55, 0.60, 0.65, 0.70],
            weights=weights,
            lookahead=120,
            selection="earliest_acceptable",
        )

        self.assertEqual(len(profiles), 171)
        self.assertTrue(all(profile.min_composite == 84.0 for profile in profiles))
        self.assertTrue(all(profile.min_token_set == 72.0 for profile in profiles))
        self.assertTrue(all(profile.min_partial == 75.0 for profile in profiles))
        self.assertTrue(all(profile.min_len_ratio == 0.50 for profile in profiles))
        self.assertIn(CURRENT_BASELINE_WEIGHTS, [p.composite_weights for p in profiles])

    def test_full_grid_mode_keeps_legacy_profile_count(self) -> None:
        profiles = iter_threshold_mode_profiles(
            threshold_mode="full-grid",
            min_composite_values=[72.0, 75.0, 78.0, 81.0, 84.0],
            min_token_set_values=[64.0, 68.0, 72.0, 76.0, 80.0],
            min_partial_values=[75.0, 80.0, 86.0, 90.0],
            min_len_ratio_values=[0.50, 0.55, 0.60, 0.65, 0.70],
            weights=iter_simplex_weights(step=0.05, min_weight=0.05),
            lookahead=120,
            selection="earliest_acceptable",
        )

        self.assertEqual(len(profiles), 85500)
        first = profiles[0]
        middle = profiles[len(profiles) // 2]
        last = profiles[-1]

        self.assertEqual(first.config_id, "wts0p05_wtr0p05_wp0p9_mc72_ts64_mp75_lr0p5")
        self.assertEqual(first.min_composite, 72.0)
        self.assertEqual(first.min_token_set, 64.0)
        self.assertEqual(first.min_partial, 75.0)
        self.assertEqual(first.min_len_ratio, 0.50)

        self.assertEqual(middle.config_id, "wts0p3_wtr0p3_wp0p4_mc78_ts72_mp86_lr0p5")
        self.assertEqual(middle.min_composite, 78.0)
        self.assertEqual(middle.min_token_set, 72.0)
        self.assertEqual(middle.min_partial, 86.0)
        self.assertEqual(middle.min_len_ratio, 0.50)

        self.assertEqual(last.config_id, "wts0p9_wtr0p05_wp0p05_mc84_ts80_mp90_lr0p7")
        self.assertEqual(last.min_composite, 84.0)
        self.assertEqual(last.min_token_set, 80.0)
        self.assertEqual(last.min_partial, 90.0)
        self.assertEqual(last.min_len_ratio, 0.70)
        self.assertTrue(all(profile.lookahead == 120 for profile in profiles))
        self.assertTrue(
            all(profile.selection == "earliest_acceptable" for profile in profiles)
        )

    def test_large_grid_requires_explicit_allow_flag(self) -> None:
        with self.assertRaises(ValueError):
            validate_profile_count(5001, allow_large_grid=False)

        validate_profile_count(5001, allow_large_grid=True)

    def test_full_grid_review_queue_dedupes_cases_with_provenance(self) -> None:
        case_id = build_case_id("p1", 2, 5)
        rows = [
            {
                "case_id": case_id,
                "paper_id": "p1",
                "gold_index": 2,
                "candidate_global_index": 5,
                "gold_type": "lemma",
                "candidate_type": "lemma",
                "candidate_part_file": "p1_part_001.json",
                "candidate_part_number": 1,
                "candidate_index_in_part": 5,
                "gold_excerpt": "gold",
                "candidate_excerpt": "candidate",
                "case_kind": "accepted;accepted_unlabeled",
                "risk_reasons": "accepted_case_missing_label",
                "config_id": "wts0p5_wtr0p25_wp0p25_mc84_ts72_mp75_lr0p5",
                "weight_profile": "wts0p5_wtr0p25_wp0p25",
                "composite_token_set_weight": 0.50,
                "composite_token_ratio_weight": 0.25,
                "composite_partial_weight": 0.25,
                "current_result": "matched",
                "min_composite": 84.0,
                "min_token_set": 72.0,
                "min_partial": 75.0,
                "min_len_ratio": 0.50,
                "composite": 88.0,
                "token_set_ratio": 91.0,
                "partial_ratio": 86.0,
                "token_ratio": 87.0,
                "token_recall": 0.75,
                "token_precision": 0.80,
                "len_ratio": 0.92,
            },
            {
                "case_id": case_id,
                "paper_id": "p1",
                "gold_index": 2,
                "candidate_global_index": 5,
                "gold_type": "lemma",
                "candidate_type": "lemma",
                "case_kind": "candidate_choice_conflict",
                "risk_reasons": "different_configs_choose_different_candidate",
                "config_id": "wts0p6_wtr0p2_wp0p2_mc84_ts72_mp75_lr0p5",
                "weight_profile": "wts0p6_wtr0p2_wp0p2",
                "composite_token_set_weight": 0.60,
                "composite_token_ratio_weight": 0.20,
                "composite_partial_weight": 0.20,
                "current_result": "covered",
                "min_composite": 84.0,
                "min_token_set": 72.0,
                "min_partial": 75.0,
                "min_len_ratio": 0.50,
                "composite": 90.0,
                "token_set_ratio": 92.0,
                "partial_ratio": 85.0,
                "token_ratio": 88.0,
                "token_recall": 0.78,
                "token_precision": 0.79,
                "len_ratio": 0.88,
            },
        ]

        [review_row] = _aggregate_review_queue(rows)

        self.assertEqual(review_row["surfaced_by_config_count"], 2)
        self.assertEqual(review_row["max_composite"], 90.0)
        self.assertEqual(review_row["min_len_ratio"], 0.88)
        self.assertEqual(review_row["example_token_set_weight"], 0.5)
        self.assertIn("accepted_unlabeled", review_row["surfaced_by_case_kinds"])
        self.assertIn("candidate_choice_conflict", review_row["surfaced_by_case_kinds"])
        self.assertIn("wts0p6_wtr0p2_wp0p2", review_row["surfaced_by_weight_profiles"])

    def test_full_grid_selection_requires_precision_floor_and_no_unlabeled(
        self,
    ) -> None:
        baseline_id = "wts0p5_wtr0p25_wp0p25_mc84_ts72_mp75_lr0p5"
        rows = [
            {
                "config_id": baseline_id,
                "composite_token_set_weight": 0.50,
                "composite_token_ratio_weight": 0.25,
                "composite_partial_weight": 0.25,
                "min_composite": 84.0,
                "min_token_set": 72.0,
                "min_partial": 75.0,
                "min_len_ratio": 0.50,
                "labeled_precision": 0.990,
                "labeled_recall": 0.80,
                "labeled_f1": 0.884,
                "labeled_false_positive": 1,
                "truncated_like": 3,
                "unlabeled_accepted": 0,
            },
            {
                "config_id": "too_many_unlabeled",
                "composite_token_set_weight": 0.55,
                "composite_token_ratio_weight": 0.20,
                "composite_partial_weight": 0.25,
                "min_composite": 81.0,
                "min_token_set": 72.0,
                "min_partial": 75.0,
                "min_len_ratio": 0.55,
                "labeled_precision": 0.990,
                "labeled_recall": 0.90,
                "labeled_f1": 0.943,
                "labeled_false_positive": 0,
                "truncated_like": 1,
                "unlabeled_accepted": 4,
            },
            {
                "config_id": "eligible",
                "composite_token_set_weight": 0.50,
                "composite_token_ratio_weight": 0.30,
                "composite_partial_weight": 0.20,
                "min_composite": 81.0,
                "min_token_set": 72.0,
                "min_partial": 75.0,
                "min_len_ratio": 0.55,
                "labeled_precision": 0.989,
                "labeled_recall": 0.88,
                "labeled_f1": 0.931,
                "labeled_false_positive": 0,
                "truncated_like": 1,
                "unlabeled_accepted": 0,
            },
            {
                "config_id": "below_precision_floor",
                "composite_token_set_weight": 0.45,
                "composite_token_ratio_weight": 0.30,
                "composite_partial_weight": 0.25,
                "min_composite": 78.0,
                "min_token_set": 72.0,
                "min_partial": 75.0,
                "min_len_ratio": 0.50,
                "labeled_precision": 0.980,
                "labeled_recall": 0.95,
                "labeled_f1": 0.965,
                "labeled_false_positive": 0,
                "truncated_like": 0,
                "unlabeled_accepted": 0,
            },
        ]

        selected = _select_train_config(rows)

        self.assertIsNotNone(selected)
        self.assertEqual(selected["config_id"], "eligible")


if __name__ == "__main__":
    unittest.main()
