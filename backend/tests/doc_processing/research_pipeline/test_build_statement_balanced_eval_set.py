from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from doc_processing.research_pipeline.s06_analysis import (
    build_statement_balanced_eval_set as balanced_eval,
)


def _review_row(
    *,
    sample_id: str,
    paper_id: str,
    bucket: str,
    gold_index: int,
    candidate_global_index: int,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "stratum": "accepted_high_confidence",
        "paper_id": paper_id,
        "bucket": bucket,
        "gold_index": gold_index,
        "gold_type": "theorem",
        "gold_label": f"g{gold_index}",
        "gold_line_number": gold_index * 10,
        "candidate_global_index": candidate_global_index,
        "candidate_type": "theorem",
        "candidate_part_file": "paper_part_001.json",
        "candidate_part_number": 1,
        "candidate_index_in_part": candidate_global_index,
        "selected_result": "matched",
        "selected_reason": "accepted",
        "selected_candidate_global_index": candidate_global_index,
        "baseline_result": "matched",
        "baseline_candidate_global_index": candidate_global_index,
        "token_set_ratio": 99.0,
        "token_ratio": 98.0,
        "partial_ratio": 97.0,
        "composite": 98.0,
        "len_ratio": 1.0,
        "token_recall": 1.0,
        "token_precision": 1.0,
        "gold_excerpt": f"gold {gold_index}",
        "candidate_excerpt": f"candidate {candidate_global_index}",
    }


def test_run_accumulates_primary_and_fallback_rows_for_same_stratum(
    monkeypatch, tmp_path: Path
) -> None:
    primary_bucket = "primary-1"
    fallback_bucket = "fallback-1"
    primary_row = _review_row(
        sample_id="primary-case",
        paper_id="paper-primary",
        bucket=primary_bucket,
        gold_index=1,
        candidate_global_index=101,
    )
    fallback_row = _review_row(
        sample_id="fallback-case",
        paper_id="paper-fallback",
        bucket=fallback_bucket,
        gold_index=2,
        candidate_global_index=202,
    )
    collected_buckets: list[str] = []

    def fake_collect_bucket_rows(
        *,
        bucket: str,
        data_root: Path,
        processed_root: Path,
        model: str,
        selected_profile: balanced_eval.Profile,
        baseline_profile: balanced_eval.Profile,
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        del data_root, processed_root, model, selected_profile, baseline_profile
        collected_buckets.append(bucket)
        if bucket == primary_bucket:
            rows = [primary_row]
        elif bucket == fallback_bucket:
            rows = [fallback_row]
        else:
            raise AssertionError(f"unexpected bucket: {bucket}")

        available_by_stratum = {stratum: 0 for stratum in balanced_eval.STRATA}
        available_by_stratum["accepted_high_confidence"] = len(rows)
        return (
            {"accepted_high_confidence": rows},
            {
                "bucket": bucket,
                "paper_count": 1,
                "gold_total": len(rows),
                "candidate_total": len(rows),
                "available_by_stratum": available_by_stratum,
            },
        )

    monkeypatch.setattr(balanced_eval, "_collect_bucket_rows", fake_collect_bucket_rows)

    payload = balanced_eval.run(
        argparse.Namespace(
            data_root=tmp_path / "data",
            processed_root=tmp_path / "processed",
            output_root=tmp_path / "out",
            run_id="run",
            model="GLM-5",
            target_per_stratum=3,
            random_seed=123,
            primary_bucket=[primary_bucket],
            fallback_bucket=[fallback_bucket],
        )
    )

    assert collected_buckets == [primary_bucket, fallback_bucket]
    assert payload["used_fallback_buckets"] == [fallback_bucket]
    assert payload["sample_details"]["accepted_high_confidence"] == {
        "available": 2,
        "sampled": 2,
        "shortfall": 1,
    }
    assert payload["sampled_counts"] == {"accepted_high_confidence": 2}
    assert [summary["source_group"] for summary in payload["bucket_summaries"]] == [
        "primary",
        "fallback",
    ]

    review_queue_path = Path(payload["outputs"]["review_queue_csv"])
    review_labels_path = Path(payload["outputs"]["review_labels_csv"])
    summary_path = Path(payload["outputs"]["summary_json"])
    expected_output_dir = tmp_path / "out" / "run"
    assert review_queue_path == expected_output_dir / "review_queue.csv"
    assert review_labels_path == expected_output_dir / "review_labels.csv"
    assert summary_path == expected_output_dir / "summary.json"
    assert review_queue_path.is_file()
    assert review_labels_path.is_file()
    assert summary_path.is_file()

    with review_queue_path.open(newline="", encoding="utf-8") as handle:
        review_rows = list(csv.DictReader(handle))

    assert {row["sample_id"] for row in review_rows} == {
        "primary-case",
        "fallback-case",
    }
    assert {row["bucket"] for row in review_rows} == {primary_bucket, fallback_bucket}


def test_six_strata_are_seeded_deduplicated_and_schema_complete() -> None:
    rows_by_stratum: dict[str, list[dict[str, Any]]] = {}
    for stratum_index, stratum in enumerate(balanced_eval.STRATA):
        rows = []
        for row_index in range(4):
            row = _review_row(
                sample_id=f"{stratum}-{row_index}",
                paper_id=f"paper-{stratum_index}-{row_index}",
                bucket="401-500",
                gold_index=row_index + 1,
                candidate_global_index=100 + row_index,
            )
            row["stratum"] = stratum
            rows.append(row)
        rows.append(dict(rows[0]))
        rows_by_stratum[stratum] = rows

    first, details = balanced_eval._sample_rows(
        rows_by_stratum,
        target_per_stratum=2,
        rng=random.Random(20260523),
    )
    repeated, _ = balanced_eval._sample_rows(
        rows_by_stratum,
        target_per_stratum=2,
        rng=random.Random(20260523),
    )
    different_seed, _ = balanced_eval._sample_rows(
        rows_by_stratum,
        target_per_stratum=2,
        rng=random.Random(20260524),
    )

    assert first == repeated
    assert first != different_seed
    assert {row["stratum"] for row in first} == set(balanced_eval.STRATA)
    assert all(
        detail == {"available": 4, "sampled": 2, "shortfall": 0}
        for detail in details.values()
    )
    assert len({balanced_eval._case_key(row) for row in first}) == 12
    assert all(set(row) == set(balanced_eval.QUEUE_FIELDS) for row in first)


def test_run_stops_after_first_fallback_and_repeats_identical_artifacts(
    monkeypatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def rows_for_bucket(bucket: str) -> dict[str, list[dict[str, Any]]]:
        if bucket == "primary":
            return {}
        return {
            stratum: [
                {
                    **_review_row(
                        sample_id=f"{stratum}-case",
                        paper_id=f"paper-{stratum}",
                        bucket=bucket,
                        gold_index=index + 1,
                        candidate_global_index=index + 10,
                    ),
                    "stratum": stratum,
                }
            ]
            for index, stratum in enumerate(balanced_eval.STRATA)
        }

    def fake_collect_bucket_rows(**kwargs):
        bucket = kwargs["bucket"]
        calls.append(bucket)
        rows = rows_for_bucket(bucket)
        available = {
            stratum: len(rows.get(stratum, [])) for stratum in balanced_eval.STRATA
        }
        return rows, {
            "bucket": bucket,
            "paper_count": 1,
            "gold_total": sum(available.values()),
            "candidate_total": sum(available.values()),
            "available_by_stratum": available,
        }

    monkeypatch.setattr(balanced_eval, "_collect_bucket_rows", fake_collect_bucket_rows)
    args = argparse.Namespace(
        data_root=tmp_path / "data",
        processed_root=tmp_path / "processed",
        output_root=tmp_path / "out",
        run_id="fixed-run",
        model="GLM-5",
        target_per_stratum=1,
        random_seed=123,
        primary_bucket=["primary"],
        fallback_bucket=["fallback-one", "fallback-two"],
    )

    first = balanced_eval.run(args, generated_at_utc="2026-07-26T12:00:00Z")
    output_dir = tmp_path / "out" / "fixed-run"
    first_bytes = {
        path.name: path.read_bytes() for path in sorted(output_dir.iterdir())
    }
    second = balanced_eval.run(args, generated_at_utc="2026-07-26T12:00:00Z")
    second_bytes = {
        path.name: path.read_bytes() for path in sorted(output_dir.iterdir())
    }

    assert calls == ["primary", "fallback-one", "primary", "fallback-one"]
    assert first == second
    assert first_bytes == second_bytes
    assert first["used_fallback_buckets"] == ["fallback-one"]
    assert first["sampled_counts"] == {stratum: 1 for stratum in balanced_eval.STRATA}
    with (output_dir / "review_queue.csv").open(newline="", encoding="utf-8") as handle:
        queue_rows = list(csv.DictReader(handle))
        assert tuple(handle) == ()
    with (output_dir / "review_labels.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        label_rows = list(csv.DictReader(handle))
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(queue_rows) == len(label_rows) == 6
    assert tuple(queue_rows[0]) == tuple(balanced_eval.QUEUE_FIELDS)
    assert tuple(label_rows[0]) == tuple(balanced_eval.REVIEW_LABEL_FIELDS)
    assert summary["generated_at_utc"] == "2026-07-26T12:00:00Z"
