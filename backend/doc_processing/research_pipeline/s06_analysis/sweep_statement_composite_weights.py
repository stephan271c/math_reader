"""Train/validate statement verifier composite score weights.

This report-only script uses existing human labels to compare alternate
composite weight profiles against the current fixed formula. It writes summary
CSV/JSON outputs and a Markdown report, but it does not change production
thresholds or scoring code.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    DEFAULT_MIN_COMPOSITE_VALUES,
    DEFAULT_MIN_LEN_RATIO_VALUES,
    DEFAULT_MIN_PARTIAL_VALUES,
    DEFAULT_MIN_TOKEN_SET_VALUES,
    LabelRecord,
    SweepProfile,
    _config_distance_from_baseline,
    _parse_float_values,
    evaluate_profile,
    load_label_records,
    load_sweep_papers,
)
from .statement_verifier.policy_eval import LoadedPaper
from doc_processing.matching.scoring import CompositeWeights

TRAIN_BUCKETS = ("1-100", "101-200")
VALIDATION_BUCKET = "201-300"
DEFAULT_MODEL = "GLM-5"
DEFAULT_LOOKAHEAD = 120
DEFAULT_SELECTION = "earliest_acceptable"
CURRENT_FIXED_CONFIG = {
    "min_composite": 84.0,
    "min_token_set": 72.0,
    "min_partial": 75.0,
    "min_len_ratio": 0.50,
}

DEFAULT_LABEL_PATHS = {
    "1-100": DEFAULT_REPORTS_ROOT
    / "statement_verifier"
    / "fuzzy_sweep"
    / "20260516T162909Z"
    / "review_labels.csv",
    "101-200": DEFAULT_REPORTS_ROOT
    / "statement_verifier"
    / "fuzzy_sweep"
    / "101-200_20260517T035921Z"
    / "review_labels.csv",
    "201-300": DEFAULT_REPORTS_ROOT
    / "statement_verifier"
    / "fuzzy_sweep"
    / "201-300_20260517T041904Z"
    / "review_labels.csv",
}

WEIGHT_PROFILES = (
    ("baseline", CompositeWeights(0.50, 0.25, 0.25)),
    ("token_set_heavy", CompositeWeights(0.60, 0.20, 0.20)),
    ("less_token_set", CompositeWeights(0.40, 0.30, 0.30)),
    ("partial_heavy", CompositeWeights(0.45, 0.20, 0.35)),
    ("token_ratio_heavy", CompositeWeights(0.45, 0.35, 0.20)),
)

OUTPUT_FIELDS = [
    "split",
    "weight_profile",
    "config_id",
    "composite_token_set_weight",
    "composite_token_ratio_weight",
    "composite_partial_weight",
    "min_composite",
    "min_token_set",
    "min_partial",
    "min_len_ratio",
    "papers_total",
    "pass",
    "fail",
    "gold_total",
    "matched_total",
    "matched_full",
    "matched_exact",
    "matched_covered",
    "missing",
    "truncated_like",
    "type_mismatch_only",
    "unmatched_total",
    "labeled_true_positive",
    "labeled_false_positive",
    "labeled_false_negative",
    "labeled_precision",
    "labeled_recall",
    "labeled_f1",
]

_WORKER_PAPERS: list[LoadedPaper] = []
_WORKER_LABELS: dict[str, LabelRecord] = {}


@dataclass(frozen=True, slots=True)
class CompositeProfile:
    """Named composite weight profile attached to a statement threshold config."""

    weight_name: str
    sweep_profile: SweepProfile

    @property
    def weights(self) -> CompositeWeights:
        assert self.sweep_profile.composite_weights is not None
        return self.sweep_profile.composite_weights


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _format_metric(value: Any, digits: int = 6) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _load_bucket_labels(bucket: str, path: Path) -> dict[str, LabelRecord]:
    if not path.exists():
        raise FileNotFoundError(f"Review labels not found for {bucket}: {path}")
    return load_label_records(path)


def _merge_labels(
    label_sets: Iterable[dict[str, LabelRecord]],
) -> dict[str, LabelRecord]:
    merged: dict[str, LabelRecord] = {}
    for labels in label_sets:
        overlap = set(merged) & set(labels)
        if overlap:
            examples = ", ".join(sorted(overlap)[:5])
            raise ValueError(
                f"Duplicate review case ids across label files: {examples}"
            )
        merged.update(labels)
    return merged


def _label_counts(labels: dict[str, LabelRecord]) -> Counter[str]:
    return Counter(record.label for record in labels.values())


def _load_paper_split(
    buckets: Iterable[str],
    *,
    data_root: Path,
    processed_root: Path,
    model: str,
) -> list[LoadedPaper]:
    papers: list[LoadedPaper] = []
    for bucket in buckets:
        papers.extend(
            load_sweep_papers(
                data_root / bucket,
                processed_root / bucket,
                model,
            )
        )
    return papers


def _iter_composite_profiles(
    *,
    min_composite_values: Iterable[float],
    min_token_set_values: Iterable[float],
    min_partial_values: Iterable[float],
    min_len_ratio_values: Iterable[float],
    lookahead: int,
    selection: str,
) -> list[CompositeProfile]:
    profiles: list[CompositeProfile] = []
    for weight_name, weights in WEIGHT_PROFILES:
        for min_composite in min_composite_values:
            for min_token_set in min_token_set_values:
                for min_partial in min_partial_values:
                    for min_len_ratio in min_len_ratio_values:
                        profiles.append(
                            CompositeProfile(
                                weight_name=weight_name,
                                sweep_profile=SweepProfile(
                                    min_composite=min_composite,
                                    min_token_set=min_token_set,
                                    min_partial=min_partial,
                                    min_len_ratio=min_len_ratio,
                                    lookahead=lookahead,
                                    selection=selection,
                                    composite_weights=weights,
                                ),
                            )
                        )
    return profiles


def _init_worker(papers: list[LoadedPaper], labels: dict[str, LabelRecord]) -> None:
    global _WORKER_PAPERS, _WORKER_LABELS
    _WORKER_PAPERS = papers
    _WORKER_LABELS = labels


def _evaluate_worker(
    index_and_profile: tuple[int, CompositeProfile],
) -> tuple[int, dict[str, Any]]:
    index, profile = index_and_profile
    row, _, _ = evaluate_profile(
        _WORKER_PAPERS,
        profile.sweep_profile,
        _WORKER_LABELS,
        include_diagnostics=False,
    )
    return index, _annotate_row(row, profile)


def _annotate_row(row: dict[str, Any], profile: CompositeProfile) -> dict[str, Any]:
    weights = profile.weights
    row = dict(row)
    row.update(
        {
            "weight_profile": profile.weight_name,
            "composite_token_set_weight": weights.token_set,
            "composite_token_ratio_weight": weights.token_ratio,
            "composite_partial_weight": weights.partial,
        }
    )
    return row


def _evaluate_profiles(
    *,
    split_name: str,
    papers: list[LoadedPaper],
    labels: dict[str, LabelRecord],
    profiles: list[CompositeProfile],
    workers: int,
) -> list[dict[str, Any]]:
    rows_by_index: dict[int, dict[str, Any]] = {}
    workers = max(1, workers)
    if workers == 1 or len(profiles) <= 1:
        for index, profile in enumerate(profiles):
            row, _, _ = evaluate_profile(
                papers,
                profile.sweep_profile,
                labels,
                include_diagnostics=False,
            )
            rows_by_index[index] = _annotate_row(row, profile)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(papers, labels),
        ) as executor:
            futures = [
                executor.submit(_evaluate_worker, (index, profile))
                for index, profile in enumerate(profiles)
            ]
            for future in as_completed(futures):
                index, row = future.result()
                rows_by_index[index] = row

    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    for row in rows:
        row["split"] = split_name
    return rows


def _selection_distance(row: dict[str, Any]) -> float:
    weight_distance = (
        abs(float(row["composite_token_set_weight"]) - 0.50)
        + abs(float(row["composite_token_ratio_weight"]) - 0.25)
        + abs(float(row["composite_partial_weight"]) - 0.25)
    ) * 100.0
    return weight_distance + _config_distance_from_baseline(row)


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Select a labeled winner with conservative tie-breaks for production review."""

    labeled_rows = [row for row in rows if row.get("labeled_f1") is not None]
    if not labeled_rows:
        raise ValueError("No labeled metrics were available for selection.")
    return max(
        labeled_rows,
        key=lambda row: (
            float(row["labeled_f1"]),
            -int(row["labeled_false_positive"]),
            -int(row["truncated_like"]),
            float(row["min_len_ratio"]),
            -_selection_distance(row),
        ),
    )


def _matching_row(
    rows: list[dict[str, Any]],
    selected: dict[str, Any],
) -> dict[str, Any]:
    for row in rows:
        if (
            row["weight_profile"] == selected["weight_profile"]
            and float(row["min_composite"]) == float(selected["min_composite"])
            and float(row["min_token_set"]) == float(selected["min_token_set"])
            and float(row["min_partial"]) == float(selected["min_partial"])
            and float(row["min_len_ratio"]) == float(selected["min_len_ratio"])
        ):
            return row
    raise ValueError("Selected profile was not found in target rows.")


def _current_fixed_profile(*, lookahead: int, selection: str) -> CompositeProfile:
    return CompositeProfile(
        weight_name="baseline",
        sweep_profile=SweepProfile(
            min_composite=CURRENT_FIXED_CONFIG["min_composite"],
            min_token_set=CURRENT_FIXED_CONFIG["min_token_set"],
            min_partial=CURRENT_FIXED_CONFIG["min_partial"],
            min_len_ratio=CURRENT_FIXED_CONFIG["min_len_ratio"],
            lookahead=lookahead,
            selection=selection,
            composite_weights=CompositeWeights(0.50, 0.25, 0.25),
        ),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in OUTPUT_FIELDS})


def _metric_cells(row: dict[str, Any]) -> list[str]:
    return [
        str(row["weight_profile"]),
        str(row["config_id"]),
        _format_metric(row["labeled_precision"]),
        _format_metric(row["labeled_recall"]),
        _format_metric(row["labeled_f1"]),
        str(row["labeled_true_positive"]),
        str(row["labeled_false_positive"]),
        str(row["labeled_false_negative"]),
        str(row["truncated_like"]),
    ]


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _top_rows(rows: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            float(row["labeled_f1"] or 0.0),
            -int(row["labeled_false_positive"]),
            -int(row["truncated_like"]),
            float(row["min_len_ratio"]),
            -_selection_distance(row),
        ),
        reverse=True,
    )[:limit]


def _recommendation(
    *,
    current_validation: dict[str, Any],
    selected_validation: dict[str, Any],
) -> str:
    current_f1 = float(current_validation["labeled_f1"])
    selected_f1 = float(selected_validation["labeled_f1"])
    current_precision = float(current_validation["labeled_precision"])
    selected_precision = float(selected_validation["labeled_precision"])
    preserves_precision = selected_precision >= current_precision - 0.001
    improves_f1 = selected_f1 > current_f1
    if (
        selected_validation["weight_profile"] != "baseline"
        and improves_f1
        and preserves_precision
    ):
        return (
            "The train-selected alternate weighting improved validation F1 while "
            "preserving roughly current precision, so it is a candidate for a "
            "separate production change review. This report did not change the "
            "production formula."
        )
    return (
        "Keep the current production composite formula. The train-selected result "
        "does not justify changing production weights under the validation rule, "
        "and this report did not change the production formula."
    )


def _write_report(
    *,
    path: Path,
    run_id: str,
    train_buckets: tuple[str, ...],
    validation_bucket: str,
    train_papers: list[LoadedPaper],
    validation_papers: list[LoadedPaper],
    train_labels: dict[str, LabelRecord],
    validation_labels: dict[str, LabelRecord],
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    current_train: dict[str, Any],
    current_validation: dict[str, Any],
    selected_train: dict[str, Any],
    selected_validation: dict[str, Any],
    validation_oracle: dict[str, Any],
    output_dir: Path,
) -> None:
    label_headers = [
        "Split",
        "Papers",
        "Correct",
        "Different",
        "Missing",
        "Bad Gold",
        "Uncertain",
        "Total",
    ]
    train_counts = _label_counts(train_labels)
    validation_counts = _label_counts(validation_labels)
    label_rows = [
        [
            "train 1-200",
            str(len(train_papers)),
            str(train_counts["correct_match"]),
            str(train_counts["should_match_different_candidate"]),
            str(train_counts["should_be_missing"]),
            str(train_counts["bad_gold"]),
            str(train_counts["uncertain"]),
            str(sum(train_counts.values())),
        ],
        [
            "validation 201-300",
            str(len(validation_papers)),
            str(validation_counts["correct_match"]),
            str(validation_counts["should_match_different_candidate"]),
            str(validation_counts["should_be_missing"]),
            str(validation_counts["bad_gold"]),
            str(validation_counts["uncertain"]),
            str(sum(validation_counts.values())),
        ],
    ]

    metrics_headers = [
        "Weights",
        "Config",
        "Precision",
        "Recall",
        "F1",
        "TP",
        "FP",
        "FN",
        "Truncated",
    ]
    summary_rows = [
        ["Current fixed config, train", *_metric_cells(current_train)],
        ["Current fixed config, validation", *_metric_cells(current_validation)],
        ["Train-selected, train", *_metric_cells(selected_train)],
        ["Train-selected, validation", *_metric_cells(selected_validation)],
        ["Validation oracle diagnostic", *_metric_cells(validation_oracle)],
    ]
    summary_headers = ["Scenario", *metrics_headers]

    weight_rows = [
        [
            name,
            _format_metric(weights.token_set, 2),
            _format_metric(weights.token_ratio, 2),
            _format_metric(weights.partial, 2),
        ]
        for name, weights in WEIGHT_PROFILES
    ]

    text = f"""# Statement Composite Weight Sweep

## Purpose

This report checks whether the statement verifier's fixed composite score weights should be optimized. It is report-only: the production formula remains:

```text
composite = 0.50 * token_set_ratio
          + 0.25 * token_ratio
          + 0.25 * partial_ratio
```

## Methodology

- Run id: `{run_id}`
- Training split: `{", ".join(train_buckets)}`.
- Validation split: `{validation_bucket}`.
- Model: `{DEFAULT_MODEL}`.
- Matcher policy: `lookahead=120`, `selection=earliest_acceptable`, `accept_covered=true`, `reorder_recovery=true`, `include_diagnostics=false`.
- Threshold grid: `min_composite={list(DEFAULT_MIN_COMPOSITE_VALUES)}`, `min_token_set={list(DEFAULT_MIN_TOKEN_SET_VALUES)}`, `min_partial={list(DEFAULT_MIN_PARTIAL_VALUES)}`, `min_len_ratio={list(DEFAULT_MIN_LEN_RATIO_VALUES)}`.
- Selection rule: maximize training labeled F1, then prefer fewer false positives, fewer `truncated_like` cases, higher `min_len_ratio`, and finally the profile closest to the current formula/config.
- Validation oracle is diagnostic only and is not used to choose the recommendation.

## Label Coverage

{_markdown_table(label_headers, label_rows)}

## Weight Profiles

{_markdown_table(["Name", "token_set", "token_ratio", "partial"], weight_rows)}

## Main Results

{_markdown_table(summary_headers, summary_rows)}

## Top Training Profiles

{_markdown_table(metrics_headers, [_metric_cells(row) for row in _top_rows(train_rows)])}

## Top Validation Profiles

{_markdown_table(metrics_headers, [_metric_cells(row) for row in _top_rows(validation_rows)])}

## Recommendation

{_recommendation(current_validation=current_validation, selected_validation=selected_validation)}

Machine-readable outputs were written to `{output_dir}`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/validate statement composite score weight profiles."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_OUTPUT_ROOT
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "statement_verifier" / "composite_sweep",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "statement_composite_sweep.md",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--lookahead", type=int, default=DEFAULT_LOOKAHEAD)
    parser.add_argument("--selection", default=DEFAULT_SELECTION)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--min-composite-values",
        default=",".join(str(v) for v in DEFAULT_MIN_COMPOSITE_VALUES),
    )
    parser.add_argument(
        "--min-token-set-values",
        default=",".join(str(v) for v in DEFAULT_MIN_TOKEN_SET_VALUES),
    )
    parser.add_argument(
        "--min-partial-values",
        default=",".join(str(v) for v in DEFAULT_MIN_PARTIAL_VALUES),
    )
    parser.add_argument(
        "--min-len-ratio-values",
        default=",".join(str(v) for v in DEFAULT_MIN_LEN_RATIO_VALUES),
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    run_id = args.run_id or _utc_run_id()
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    train_label_sets = [
        _load_bucket_labels(bucket, DEFAULT_LABEL_PATHS[bucket])
        for bucket in TRAIN_BUCKETS
    ]
    validation_labels = _load_bucket_labels(
        VALIDATION_BUCKET, DEFAULT_LABEL_PATHS[VALIDATION_BUCKET]
    )
    train_labels = _merge_labels(train_label_sets)

    model = args.model.strip() or None
    train_papers = _load_paper_split(
        TRAIN_BUCKETS,
        data_root=args.data_root,
        processed_root=args.processed_root,
        model=model,
    )
    validation_papers = _load_paper_split(
        (VALIDATION_BUCKET,),
        data_root=args.data_root,
        processed_root=args.processed_root,
        model=model,
    )

    profiles = _iter_composite_profiles(
        min_composite_values=_parse_float_values(args.min_composite_values),
        min_token_set_values=_parse_float_values(args.min_token_set_values),
        min_partial_values=_parse_float_values(args.min_partial_values),
        min_len_ratio_values=_parse_float_values(args.min_len_ratio_values),
        lookahead=args.lookahead,
        selection=args.selection,
    )
    current_profile = _current_fixed_profile(
        lookahead=args.lookahead, selection=args.selection
    )

    train_rows = _evaluate_profiles(
        split_name="train",
        papers=train_papers,
        labels=train_labels,
        profiles=profiles,
        workers=args.workers,
    )
    validation_rows = _evaluate_profiles(
        split_name="validation",
        papers=validation_papers,
        labels=validation_labels,
        profiles=profiles,
        workers=args.workers,
    )

    current_selector = _annotate_row(
        current_profile.sweep_profile.to_config_dict(),
        current_profile,
    )
    current_train = _matching_row(train_rows, current_selector)
    current_validation = _matching_row(validation_rows, current_selector)
    selected_train = _best_row(train_rows)
    selected_validation = _matching_row(validation_rows, selected_train)
    validation_oracle = _best_row(validation_rows)

    _write_csv(output_dir / "train_summary.csv", train_rows)
    _write_csv(output_dir / "validation_summary.csv", validation_rows)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "dataset": {
            "train_buckets": TRAIN_BUCKETS,
            "validation_bucket": VALIDATION_BUCKET,
            "train_papers": len(train_papers),
            "validation_papers": len(validation_papers),
            "model": model,
        },
        "selected_train": selected_train,
        "selected_validation": selected_validation,
        "validation_oracle": validation_oracle,
        "current_train": current_train,
        "current_validation": current_validation,
        "outputs": {
            "train_summary_csv": str(output_dir / "train_summary.csv"),
            "validation_summary_csv": str(output_dir / "validation_summary.csv"),
            "report": str(args.report_path),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    _write_report(
        path=args.report_path,
        run_id=run_id,
        train_buckets=TRAIN_BUCKETS,
        validation_bucket=VALIDATION_BUCKET,
        train_papers=train_papers,
        validation_papers=validation_papers,
        train_labels=train_labels,
        validation_labels=validation_labels,
        train_rows=train_rows,
        validation_rows=validation_rows,
        current_train=current_train,
        current_validation=current_validation,
        selected_train=selected_train,
        selected_validation=selected_validation,
        validation_oracle=validation_oracle,
        output_dir=output_dir,
    )

    return payload


def main() -> int:
    args = build_parser().parse_args()
    payload = run(args)
    print(
        f"Evaluated composite sweep run {payload['run_id']} over "
        f"{payload['dataset']['train_papers']} train paper(s) and "
        f"{payload['dataset']['validation_papers']} validation paper(s)."
    )
    print(f"Wrote report: {payload['outputs']['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
