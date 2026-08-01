from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..workspace import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PROCESSED_OUTPUT_ROOT,
    DEFAULT_REPORTS_ROOT,
)

from .sweep_statement_fuzzy_params import (
    ACCEPTED_RESULTS,
    REVIEW_LABEL_FIELDS,
    load_sweep_papers,
)
from .sweep_statement_full_grid import (
    CURRENT_BASELINE_THRESHOLDS,
    CURRENT_BASELINE_WEIGHTS,
)
from .statement_verifier.match import compare_paper
from .statement_verifier.policy_eval import LoadedPaper
from doc_processing.matching.scoring import CompositeWeights
from .statement_verifier.types import (
    CandidateReport,
    MatchResult,
    ThresholdConfig,
)
from .review_sweep_contracts import append_missing_review_labels

PRIMARY_BUCKETS = ("401-500", "501-600")
FALLBACK_BUCKETS = ("601-700",)
DEFAULT_MODEL = "GLM-5"
DEFAULT_TARGET_PER_STRATUM = 200
DEFAULT_RANDOM_SEED = 20260523
DEFAULT_RUN_ID = "statement_balanced_eval_401_600"
SELECTED_WEIGHTS = CompositeWeights(0.40, 0.25, 0.35)
NEAR_SCORE_BAND = 2.0
NEAR_LEN_BAND = 0.05
MEANINGFUL_COMPOSITE_MIN = 60.0
MEANINGFUL_TOKEN_RECALL_MIN = 0.45

STRATA = (
    "accepted_high_confidence",
    "accepted_near_boundary",
    "changed_candidate",
    "missing_with_plausible_candidate",
    "truncated_or_type_mismatch",
    "random_gold",
)

QUEUE_FIELDS = [
    "sample_id",
    "stratum",
    "paper_id",
    "bucket",
    "gold_index",
    "gold_type",
    "gold_label",
    "gold_line_number",
    "candidate_global_index",
    "candidate_type",
    "candidate_part_file",
    "candidate_part_number",
    "candidate_index_in_part",
    "selected_result",
    "selected_reason",
    "selected_candidate_global_index",
    "baseline_result",
    "baseline_candidate_global_index",
    "token_set_ratio",
    "token_ratio",
    "partial_ratio",
    "composite",
    "len_ratio",
    "token_recall",
    "token_precision",
    "gold_excerpt",
    "candidate_excerpt",
]


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    weights: CompositeWeights

    @property
    def thresholds(self) -> ThresholdConfig:
        return ThresholdConfig.from_preset(
            "balanced",
            min_composite=CURRENT_BASELINE_THRESHOLDS["min_composite"],
            min_token_set=CURRENT_BASELINE_THRESHOLDS["min_token_set"],
            min_partial=CURRENT_BASELINE_THRESHOLDS["min_partial"],
            min_len_ratio=CURRENT_BASELINE_THRESHOLDS["min_len_ratio"],
        )


def _sample_id(
    paper_id: str, gold_index: int, candidate_index: int, stratum: str
) -> str:
    raw = f"statement_balanced_eval|{stratum}|{paper_id}|{gold_index}|{candidate_index}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _case_key(row: dict[str, Any]) -> tuple[str, int, int, str]:
    return (
        str(row["paper_id"]),
        int(row["gold_index"]),
        int(row["candidate_global_index"]),
        str(row["stratum"]),
    )


def _candidate_key(match: MatchResult) -> int | None:
    candidate = match.best_same_type_candidate
    if match.result in ACCEPTED_RESULTS and candidate is not None:
        return candidate.global_index
    return None


def _is_meaningful(candidate: CandidateReport | None) -> bool:
    if candidate is None:
        return False
    metrics = candidate.metrics
    return (
        float(metrics.get("composite") or 0.0) >= MEANINGFUL_COMPOSITE_MIN
        or float(metrics.get("token_recall") or 0.0) >= MEANINGFUL_TOKEN_RECALL_MIN
    )


def _near_boundary(metrics: dict[str, float], thresholds: ThresholdConfig) -> bool:
    composite = float(metrics.get("composite") or 0.0)
    token_set = float(metrics.get("token_set_ratio") or 0.0)
    partial = float(metrics.get("partial_ratio") or 0.0)
    len_ratio = float(metrics.get("len_ratio") or 0.0)
    return (
        0.0 <= composite - thresholds.min_composite <= NEAR_SCORE_BAND
        or 0.0 <= token_set - thresholds.min_token_set <= NEAR_SCORE_BAND
        or 0.0 <= partial - thresholds.min_partial <= NEAR_SCORE_BAND
        or 0.0 <= len_ratio - thresholds.min_len_ratio <= NEAR_LEN_BAND
    )


def _base_row(
    *,
    stratum: str,
    paper: LoadedPaper,
    bucket: str,
    selected_match: MatchResult,
    baseline_match: MatchResult,
    candidate: CandidateReport | None,
) -> dict[str, Any]:
    candidate_index = candidate.global_index if candidate else -1
    metrics = candidate.metrics if candidate else {}
    return {
        "sample_id": _sample_id(
            paper.paper_id, selected_match.gold_index, candidate_index, stratum
        ),
        "stratum": stratum,
        "paper_id": paper.paper_id,
        "bucket": bucket,
        "gold_index": selected_match.gold_index,
        "gold_type": selected_match.gold_type,
        "gold_label": selected_match.gold_label,
        "gold_line_number": selected_match.gold_line_number,
        "candidate_global_index": candidate_index,
        "candidate_type": candidate.type if candidate else "",
        "candidate_part_file": candidate.part_file if candidate else "",
        "candidate_part_number": candidate.part_number if candidate else "",
        "candidate_index_in_part": candidate.index_in_part if candidate else "",
        "selected_result": selected_match.result,
        "selected_reason": selected_match.reason,
        "selected_candidate_global_index": _candidate_key(selected_match),
        "baseline_result": baseline_match.result,
        "baseline_candidate_global_index": _candidate_key(baseline_match),
        "token_set_ratio": metrics.get("token_set_ratio", ""),
        "token_ratio": metrics.get("token_ratio", ""),
        "partial_ratio": metrics.get("partial_ratio", ""),
        "composite": metrics.get("composite", ""),
        "len_ratio": metrics.get("len_ratio", ""),
        "token_recall": metrics.get("token_recall", ""),
        "token_precision": metrics.get("token_precision", ""),
        "gold_excerpt": selected_match.gold_excerpt,
        "candidate_excerpt": candidate.excerpt if candidate else "",
    }


def _collect_bucket_rows(
    *,
    bucket: str,
    data_root: Path,
    processed_root: Path,
    model: str,
    selected_profile: Profile,
    baseline_profile: Profile,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    papers = load_sweep_papers(
        data_root / bucket,
        processed_root / bucket,
        model,
    )
    rows_by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    selected_thresholds = selected_profile.thresholds
    baseline_thresholds = baseline_profile.thresholds
    gold_total = 0
    candidate_total = 0

    for paper in papers:
        selected_matches = compare_paper(
            paper.gold,
            paper.candidates,
            selected_thresholds,
            120,
            selection="earliest_acceptable",
            reorder_recovery=True,
            accept_covered=True,
            include_diagnostics=True,
            composite_weights=selected_profile.weights,
        )
        baseline_matches = compare_paper(
            paper.gold,
            paper.candidates,
            baseline_thresholds,
            120,
            selection="earliest_acceptable",
            reorder_recovery=True,
            accept_covered=True,
            include_diagnostics=True,
            composite_weights=baseline_profile.weights,
        )
        baseline_by_gold = {match.gold_index: match for match in baseline_matches}
        gold_total += len(paper.gold)
        candidate_total += len(paper.candidates)

        for selected_match in selected_matches:
            baseline_match = baseline_by_gold[selected_match.gold_index]
            selected_candidate = selected_match.best_same_type_candidate
            baseline_candidate_index = _candidate_key(baseline_match)
            selected_candidate_index = _candidate_key(selected_match)

            if (
                selected_match.result in ACCEPTED_RESULTS
                and selected_candidate is not None
            ):
                if _near_boundary(selected_candidate.metrics, selected_thresholds):
                    rows_by_stratum["accepted_near_boundary"].append(
                        _base_row(
                            stratum="accepted_near_boundary",
                            paper=paper,
                            bucket=bucket,
                            selected_match=selected_match,
                            baseline_match=baseline_match,
                            candidate=selected_candidate,
                        )
                    )
                else:
                    rows_by_stratum["accepted_high_confidence"].append(
                        _base_row(
                            stratum="accepted_high_confidence",
                            paper=paper,
                            bucket=bucket,
                            selected_match=selected_match,
                            baseline_match=baseline_match,
                            candidate=selected_candidate,
                        )
                    )

            if selected_candidate_index != baseline_candidate_index:
                candidate = (
                    selected_candidate or baseline_match.best_same_type_candidate
                )
                rows_by_stratum["changed_candidate"].append(
                    _base_row(
                        stratum="changed_candidate",
                        paper=paper,
                        bucket=bucket,
                        selected_match=selected_match,
                        baseline_match=baseline_match,
                        candidate=candidate,
                    )
                )

            if selected_match.result in ("missing", "truncated_like", "type_mismatch"):
                same_candidate = selected_match.best_same_type_candidate
                cross_candidate = selected_match.best_cross_type_candidate
                if _is_meaningful(same_candidate):
                    rows_by_stratum["missing_with_plausible_candidate"].append(
                        _base_row(
                            stratum="missing_with_plausible_candidate",
                            paper=paper,
                            bucket=bucket,
                            selected_match=selected_match,
                            baseline_match=baseline_match,
                            candidate=same_candidate,
                        )
                    )
                elif _is_meaningful(cross_candidate):
                    rows_by_stratum["missing_with_plausible_candidate"].append(
                        _base_row(
                            stratum="missing_with_plausible_candidate",
                            paper=paper,
                            bucket=bucket,
                            selected_match=selected_match,
                            baseline_match=baseline_match,
                            candidate=cross_candidate,
                        )
                    )

            if selected_match.result in ("truncated_like", "type_mismatch"):
                candidate = (
                    selected_match.best_same_type_candidate
                    or selected_match.best_cross_type_candidate
                )
                rows_by_stratum["truncated_or_type_mismatch"].append(
                    _base_row(
                        stratum="truncated_or_type_mismatch",
                        paper=paper,
                        bucket=bucket,
                        selected_match=selected_match,
                        baseline_match=baseline_match,
                        candidate=candidate,
                    )
                )

            rows_by_stratum["random_gold"].append(
                _base_row(
                    stratum="random_gold",
                    paper=paper,
                    bucket=bucket,
                    selected_match=selected_match,
                    baseline_match=baseline_match,
                    candidate=selected_candidate,
                )
            )

    summary = {
        "bucket": bucket,
        "paper_count": len(papers),
        "gold_total": gold_total,
        "candidate_total": candidate_total,
        "available_by_stratum": {
            stratum: len(rows_by_stratum.get(stratum, [])) for stratum in STRATA
        },
    }
    return rows_by_stratum, summary


def _dedupe_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for row in rows:
        by_key.setdefault(_case_key(row), row)
    return list(by_key.values())


def _sample_rows(
    rows_by_stratum: dict[str, list[dict[str, Any]]],
    *,
    target_per_stratum: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for stratum in STRATA:
        available = _dedupe_rows(rows_by_stratum.get(stratum, []))
        available = sorted(
            available,
            key=lambda row: (
                str(row["paper_id"]),
                int(row["gold_index"]),
                int(row["candidate_global_index"]),
            ),
        )
        if len(available) > target_per_stratum:
            sample = rng.sample(available, target_per_stratum)
            sample = sorted(
                sample,
                key=lambda row: (
                    str(row["paper_id"]),
                    int(row["gold_index"]),
                    int(row["candidate_global_index"]),
                ),
            )
        else:
            sample = available
        selected.extend(sample)
        details[stratum] = {
            "available": len(available),
            "sampled": len(sample),
            "shortfall": max(0, target_per_stratum - len(sample)),
        }
    return selected, details


def _label_stub(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": row["sample_id"],
        "paper_id": row["paper_id"],
        "gold_index": row["gold_index"],
        "candidate_global_index": row["candidate_global_index"],
        "gold_type": row["gold_type"],
        "candidate_type": row["candidate_type"],
        "label": "",
        "reviewer": "",
        "notes": "",
        "updated_at_utc": "",
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: "" if row.get(key) is None else row.get(key)
                    for key in fieldnames
                }
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a balanced held-out statement fuzzy-match eval set."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_OUTPUT_ROOT
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "statement_verifier" / "balanced_eval_sets",
    )
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--target-per-stratum", type=int, default=DEFAULT_TARGET_PER_STRATUM
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--primary-bucket", action="append", default=None)
    parser.add_argument("--fallback-bucket", action="append", default=None)
    return parser


def run(
    args: argparse.Namespace, *, generated_at_utc: str | None = None
) -> dict[str, Any]:
    primary_buckets = tuple(args.primary_bucket or PRIMARY_BUCKETS)
    fallback_buckets = tuple(args.fallback_bucket or FALLBACK_BUCKETS)
    output_dir = args.output_root / args.run_id
    rng = random.Random(args.random_seed)
    selected_profile = Profile("selected", SELECTED_WEIGHTS)
    baseline_profile = Profile("baseline", CURRENT_BASELINE_WEIGHTS)
    rows_by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bucket_summaries: list[dict[str, Any]] = []

    for bucket in primary_buckets:
        bucket_rows, bucket_summary = _collect_bucket_rows(
            bucket=bucket,
            data_root=args.data_root,
            processed_root=args.processed_root,
            model=args.model,
            selected_profile=selected_profile,
            baseline_profile=baseline_profile,
        )
        for stratum, rows in bucket_rows.items():
            rows_by_stratum[stratum].extend(rows)
        bucket_summary["source_group"] = "primary"
        bucket_summaries.append(bucket_summary)

    _, primary_sample_details = _sample_rows(
        rows_by_stratum,
        target_per_stratum=args.target_per_stratum,
        rng=rng,
    )
    used_fallback_buckets: list[str] = []
    if any(detail["shortfall"] for detail in primary_sample_details.values()):
        for bucket in fallback_buckets:
            bucket_rows, bucket_summary = _collect_bucket_rows(
                bucket=bucket,
                data_root=args.data_root,
                processed_root=args.processed_root,
                model=args.model,
                selected_profile=selected_profile,
                baseline_profile=baseline_profile,
            )
            for stratum, rows in bucket_rows.items():
                rows_by_stratum[stratum].extend(rows)
            bucket_summary["source_group"] = "fallback"
            bucket_summaries.append(bucket_summary)
            used_fallback_buckets.append(bucket)
            _, details = _sample_rows(
                rows_by_stratum,
                target_per_stratum=args.target_per_stratum,
                rng=rng,
            )
            if not any(detail["shortfall"] for detail in details.values()):
                break

    sampled_rows, sample_details = _sample_rows(
        rows_by_stratum,
        target_per_stratum=args.target_per_stratum,
        rng=rng,
    )
    sampled_rows = sorted(
        sampled_rows,
        key=lambda row: (
            str(row["stratum"]),
            str(row["paper_id"]),
            int(row["gold_index"]),
            int(row["candidate_global_index"]),
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = output_dir / "review_queue.csv"
    labels_path = output_dir / "review_labels.csv"
    summary_path = output_dir / "summary.json"
    _write_csv(queue_path, QUEUE_FIELDS, sampled_rows)
    append_missing_review_labels(
        labels_path,
        fieldnames=REVIEW_LABEL_FIELDS,
        review_rows=sampled_rows,
        make_stub=_label_stub,
        case_id_for_row=lambda row: row.get("sample_id"),
    )

    sampled_counts = Counter(row["stratum"] for row in sampled_rows)
    payload = {
        "generated_at_utc": generated_at_utc or datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "model": args.model,
        "primary_buckets": list(primary_buckets),
        "fallback_buckets": list(fallback_buckets),
        "used_fallback_buckets": used_fallback_buckets,
        "target_per_stratum": args.target_per_stratum,
        "random_seed": args.random_seed,
        "selected_profile": {
            "weights": {
                "token_set": selected_profile.weights.token_set,
                "token_ratio": selected_profile.weights.token_ratio,
                "partial": selected_profile.weights.partial,
            },
            "thresholds": CURRENT_BASELINE_THRESHOLDS,
        },
        "baseline_profile": {
            "weights": {
                "token_set": baseline_profile.weights.token_set,
                "token_ratio": baseline_profile.weights.token_ratio,
                "partial": baseline_profile.weights.partial,
            },
            "thresholds": CURRENT_BASELINE_THRESHOLDS,
        },
        "strata": list(STRATA),
        "bucket_summaries": bucket_summaries,
        "sample_details": sample_details,
        "sampled_counts": dict(sorted(sampled_counts.items())),
        "total_sampled": len(sampled_rows),
        "outputs": {
            "review_queue_csv": str(queue_path),
            "review_labels_csv": str(labels_path),
            "summary_json": str(summary_path),
        },
    }
    _write_json(summary_path, payload)
    return payload


def main() -> int:
    args = build_parser().parse_args()
    payload = run(args)
    print(f"Wrote {payload['total_sampled']} sampled review rows.")
    print(f"Used fallback buckets: {payload['used_fallback_buckets']}")
    print(f"Wrote review queue: {payload['outputs']['review_queue_csv']}")
    print(f"Wrote review labels: {payload['outputs']['review_labels_csv']}")
    print(f"Wrote summary: {payload['outputs']['summary_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
