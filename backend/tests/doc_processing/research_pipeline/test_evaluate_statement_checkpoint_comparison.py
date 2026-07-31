from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from doc_processing.research_pipeline.s06_analysis.evaluate_statement_checkpoint_comparison import (
    GoldReview,
    LoadedPolicy,
    ReviewRow,
    build_comparison,
    collapse_reviews,
    compare_policies,
    load_current_reports,
    score_policy,
)


def _policy(
    policy_id: str, assignments: dict[tuple[str, int], int | None]
) -> LoadedPolicy:
    return LoadedPolicy(
        policy_id=policy_id,
        kind="legacy",
        processed_root=Path("/unused"),
        report_name="report.json",
        assignments=assignments,
        report_count=1,
        report_paper_ids=("paper",),
        report_manifest_sha256="hash",
        configuration_counts={},
    )


def _gold(index: int, target: int, *strata: str) -> GoldReview:
    return GoldReview(
        paper_id="paper",
        gold_index=index,
        exact_candidate_global_index=target,
        labels=("correct_match",),
        reviewed_candidate_global_indices=(target,),
        strata=tuple(strata),
        review_row_count=1,
    )


def test_collapse_reviews_deduplicates_cross_stratum_pairs_by_gold() -> None:
    rows = [
        ReviewRow("a", "paper", 1, 10, "correct_match", "random_gold"),
        ReviewRow("b", "paper", 1, 10, "correct_match", "accepted_high_confidence"),
        ReviewRow(
            "c", "paper", 2, 20, "should_match_different_candidate", "random_gold"
        ),
    ]

    reviews, coverage = collapse_reviews(rows)

    assert coverage == {
        "reviewed_row_count": 3,
        "unique_reviewed_pair_count": 2,
        "duplicate_pair_row_excess": 1,
        "unique_reviewed_gold_count": 2,
        "exact_target_gold_count": 1,
        "unresolved_gold_count": 1,
        "multiple_exact_target_gold_count": 0,
        "gold_label_set_counts": {
            "correct_match": 1,
            "should_match_different_candidate": 1,
        },
    }
    assert reviews[("paper", 1)].exact_candidate_global_index == 10
    assert reviews[("paper", 1)].strata == (
        "accepted_high_confidence",
        "random_gold",
    )


def test_wrong_assignment_counts_as_false_positive_and_false_negative() -> None:
    reviews = [_gold(1, 10), _gold(2, 20), _gold(3, 30)]
    policy = _policy(
        "policy",
        {
            ("paper", 1): 10,
            ("paper", 2): 99,
            ("paper", 3): None,
        },
    )

    metrics = score_policy(reviews, policy)

    assert metrics["true_positive"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 2
    assert metrics["wrong_assignment_count"] == 1
    assert metrics["no_assignment_count"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.333333
    assert metrics["f1"] == 0.4


def test_missing_report_record_remains_in_recall_denominator() -> None:
    reviews = [_gold(1, 10), _gold(2, 20)]
    policy = _policy("policy", {("paper", 1): 10})

    metrics = score_policy(reviews, policy)

    assert metrics["assignment_record_count"] == 1
    assert metrics["missing_assignment_record_count"] == 1
    assert metrics["true_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["recall"] == 0.5
    assert metrics["missing_paper_ids"] == ["paper"]


def test_paired_comparison_counts_gold_level_wins_once() -> None:
    reviews = [_gold(1, 10), _gold(2, 20), _gold(3, 30), _gold(4, 40)]
    baseline = _policy(
        "baseline",
        {
            ("paper", 1): 10,
            ("paper", 2): 20,
            ("paper", 3): None,
            ("paper", 4): None,
        },
    )
    challenger = _policy(
        "challenger",
        {
            ("paper", 1): 10,
            ("paper", 2): None,
            ("paper", 3): 30,
            ("paper", 4): None,
        },
    )

    comparison = compare_policies(reviews, baseline=baseline, challenger=challenger)

    assert comparison["both_correct"] == 1
    assert comparison["baseline_only_correct"] == 1
    assert comparison["challenger_only_correct"] == 1
    assert comparison["neither_correct"] == 1
    assert comparison["challenger_net_correct"] == 0


def _write_labels(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "paper_id",
                "gold_index",
                "candidate_global_index",
                "label",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "case_id": "a",
                    "paper_id": "paper",
                    "gold_index": 1,
                    "candidate_global_index": 10,
                    "label": "correct_match",
                },
                {
                    "case_id": "b",
                    "paper_id": "paper",
                    "gold_index": 2,
                    "candidate_global_index": 20,
                    "label": "correct_match",
                },
            ]
        )


def _write_queue(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "stratum"])
        writer.writeheader()
        writer.writerows(
            [
                {"sample_id": "a", "stratum": "random_gold"},
                {"sample_id": "b", "stratum": "near_boundary"},
            ]
        )


def _write_legacy_report(
    root: Path,
    name: str,
    *,
    accept_covered: bool,
    reorder_recovery: bool,
    first_result: str,
) -> None:
    report_dir = root / "paper" / "llm_output" / "GLM-5"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / name).write_text(
        json.dumps(
            {
                "paper_id": "paper",
                "config": {
                    "accept_covered": accept_covered,
                    "reorder_recovery": reorder_recovery,
                    "strictness": "balanced",
                    "strictness_thresholds": {
                        "min_composite": 84.0,
                        "min_token_set": 72.0,
                        "min_partial": 75.0,
                        "min_len_ratio": 0.5,
                    },
                },
                "matches": [
                    {
                        "gold_index": 1,
                        "result": first_result,
                        "best_same_type_candidate": {"global_index": 10},
                    },
                    {
                        "gold_index": 2,
                        "result": "matched",
                        "best_same_type_candidate": {"global_index": 99},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def _write_current_report(root: Path, name: str) -> None:
    report_dir = root / "paper" / "llm_output" / "GLM-5"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / name).write_text(
        json.dumps(
            {
                "paper_id": "paper",
                "policy_id": "evidence-v2-recall-first-2026",
                "config": {
                    "profile_id": "evidence-v2-recall-first-2026",
                    "semantic_sha256": "hash",
                },
                "matches": [
                    {
                        "gold_index": 1,
                        "identity_selected": True,
                        "identity_confirmed": False,
                        "best_candidate": {"global_index": 10},
                    },
                    {
                        "gold_index": 2,
                        "identity_selected": True,
                        "identity_confirmed": True,
                        "best_candidate": {"global_index": 20},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def test_build_comparison_respects_legacy_policy_and_current_boundaries(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "labels.csv"
    queue = tmp_path / "queue.csv"
    default_root = tmp_path / "default"
    historical_root = tmp_path / "historical"
    current_root = tmp_path / "current"
    _write_labels(labels)
    _write_queue(queue)
    _write_legacy_report(
        default_root,
        "default.json",
        accept_covered=False,
        reorder_recovery=False,
        first_result="covered",
    )
    _write_legacy_report(
        historical_root,
        "historical.json",
        accept_covered=True,
        reorder_recovery=True,
        first_result="covered",
    )
    _write_current_report(current_root, "current.json")

    payload = build_comparison(
        labels_csv=labels,
        review_queue_csv=queue,
        legacy_default_root=default_root,
        legacy_historical_root=historical_root,
        current_root=current_root,
        legacy_default_report_name="default.json",
        legacy_historical_report_name="historical.json",
        current_report_name="current.json",
    )

    metrics = payload["overall"]["policy_metrics"]
    assert metrics["legacy_checkpoint_default"]["correct_assignment_count"] == 0
    assert metrics["legacy_checkpoint_default"]["wrong_assignment_count"] == 1
    assert metrics["legacy_checkpoint_default"]["no_assignment_count"] == 1
    assert metrics["legacy_historical_tuned"]["correct_assignment_count"] == 1
    assert metrics["current_v2_selected"]["correct_assignment_count"] == 2
    assert metrics["current_v2_confirmed"]["correct_assignment_count"] == 1
    assert set(payload["strata"]) == {"near_boundary", "random_gold"}


def test_current_reports_are_read_once_for_both_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_current_report(tmp_path, "current.json")
    original_read_bytes = Path.read_bytes
    reads = 0

    def counted_read_bytes(path: Path) -> bytes:
        nonlocal reads
        reads += 1
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read_bytes)

    current = load_current_reports(
        processed_root=tmp_path,
        report_name="current.json",
    )

    assert reads == 1
    assert current.selected.report_manifest_sha256 == (
        current.confirmed.report_manifest_sha256
    )
    assert current.selected.assignments[("paper", 1)] == 10
    assert current.confirmed.assignments[("paper", 1)] is None


def test_build_comparison_rejects_historical_reports_with_default_flags(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "labels.csv"
    default_root = tmp_path / "default"
    historical_root = tmp_path / "historical"
    current_root = tmp_path / "current"
    _write_labels(labels)
    _write_legacy_report(
        default_root,
        "default.json",
        accept_covered=False,
        reorder_recovery=False,
        first_result="matched",
    )
    _write_legacy_report(
        historical_root,
        "historical.json",
        accept_covered=False,
        reorder_recovery=False,
        first_result="matched",
    )
    _write_current_report(current_root, "current.json")

    with pytest.raises(ValueError, match="expected \\(True, True\\)"):
        build_comparison(
            labels_csv=labels,
            legacy_default_root=default_root,
            legacy_historical_root=historical_root,
            current_root=current_root,
            legacy_default_report_name="default.json",
            legacy_historical_report_name="historical.json",
            current_report_name="current.json",
        )
