"""Train/evaluate reference fuzzy composite weights using labeled review cases.

The default mode keeps recommended thresholds fixed and varies only composite
weights. Large full threshold grids are opt-in because they can be expensive and
make comparisons harder to attribute.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from project_paths import PROCESSED_OUTPUT_ROOT, REPORTS_ROOT

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit_config import (
    ReferenceFuzzyConfig,
    ReferenceFuzzyWeights,
)
from .sweep_reference_fuzzy_params import (
    AcceptedLookup,
    LabelRecord,
    ResolvedReport,
    evaluate_profile,
    evaluate_profile_with_accepted_lookup,
    format_sweep_number,
    load_label_records,
    load_resolved_reports,
    parse_float_values,
)

TRAIN_BUCKETS = ("1-100", "101-200", "201-300")
EVAL_BUCKET = "301-400"
DEFAULT_MODEL = "GLM-5"
DEFAULT_REPORT_NAME = "resolved_statements.json"
DEFAULT_WEIGHT_STEP = 0.05
DEFAULT_MIN_WEIGHT = 0.05
DEFAULT_THRESHOLD_MODE = "fixed-recommended"
MAX_PROFILES_WITHOUT_ALLOW = 5_000

FIXED_RECOMMENDED_THRESHOLDS = {
    "ambig_min_composite": 78.0,
    "ambig_min_edit": 72.0,
    "high_min_composite": 88.0,
    "high_min_edit": 78.0,
    "margin_min": 8.0,
}
PRODUCTION_THRESHOLDS = {
    "ambig_min_composite": 78.0,
    "ambig_min_edit": 72.0,
    "high_min_composite": 88.0,
    "high_min_edit": 82.0,
    "margin_min": 8.0,
}
PRODUCTION_WEIGHTS = ReferenceFuzzyWeights(0.45, 0.20, 0.35)
PREVIOUS_DIAGNOSTIC_WINNER_WEIGHTS = ReferenceFuzzyWeights(0.05, 0.90, 0.05)
PREVIOUS_DIAGNOSTIC_RUNNER_UP_WEIGHTS = ReferenceFuzzyWeights(0.10, 0.85, 0.05)
REQUESTED_REFINED_LOCAL_STEP = 0.025
REQUESTED_REFINED_LOCAL_MAX = 0.20

DEFAULT_LABEL_PATHS = {
    "1-100": REPORTS_ROOT
    / "reference_audit"
    / "fuzzy_sweep"
    / "20260516T212922Z"
    / "review_labels.csv",
    "101-200": REPORTS_ROOT
    / "reference_audit"
    / "fuzzy_sweep"
    / "20260517T005839Z"
    / "review_labels.csv",
    "201-300": REPORTS_ROOT
    / "reference_audit"
    / "fuzzy_sweep"
    / "20260517T013057Z"
    / "review_labels.csv",
}

NAMED_WEIGHT_PROFILES = (
    ("production", PRODUCTION_WEIGHTS),
    ("previous_diagnostic_winner", PREVIOUS_DIAGNOSTIC_WINNER_WEIGHTS),
    ("previous_diagnostic_runner_up", PREVIOUS_DIAGNOSTIC_RUNNER_UP_WEIGHTS),
    ("edit_heavy", ReferenceFuzzyWeights(0.60, 0.15, 0.25)),
    ("prefix_heavy", ReferenceFuzzyWeights(0.35, 0.15, 0.50)),
    ("partial_heavy", ReferenceFuzzyWeights(0.40, 0.35, 0.25)),
    ("less_prefix", ReferenceFuzzyWeights(0.50, 0.30, 0.20)),
    ("balanced", ReferenceFuzzyWeights(0.34, 0.33, 0.33)),
)
SPECIAL_WEIGHT_NAMES = {weights: name for name, weights in NAMED_WEIGHT_PROFILES[:3]}

LABEL_PROVENANCE_FIELDS = [
    "case_origin",
    "generated_by_run_id",
    "generated_at_utc",
    "source_config_id",
    "source_weight_profile",
    "source_edit_weight",
    "source_partial_weight",
    "source_prefix_weight",
    "source_ambig_min_composite",
    "source_ambig_min_edit",
    "source_high_min_composite",
    "source_high_min_edit",
    "source_margin_min",
    "source_case_kinds",
    "source_risk_reasons",
    "seed_label_source_path",
]

REFERENCE_REVIEW_LABEL_FIELDS = [
    "case_id",
    "paper_id",
    "statement_index",
    "structured_identity",
    "programmatic_identity",
    "label",
    "reviewer",
    "notes",
    "updated_at_utc",
    *LABEL_PROVENANCE_FIELDS,
]

WEIGHT_REVIEW_QUEUE_FIELDS = [
    "case_id",
    "case_kind",
    "paper_id",
    "statement_index",
    "part_file",
    "part_statement_index",
    "unmatched_side",
    "structured_identity",
    "structured_category",
    "structured_type",
    "structured_locator",
    "structured_raw",
    "programmatic_identity",
    "programmatic_category",
    "programmatic_type",
    "programmatic_locator",
    "programmatic_raw",
    "programmatic_source_field",
    "surfaced_by_config_count",
    "surfaced_by_weight_profiles",
    "source_case_kinds",
    "source_risk_reasons",
    "nearest_counterpart_identity",
    "nearest_counterpart_category",
    "nearest_counterpart_type",
    "nearest_counterpart_locator",
    "nearest_counterpart_raw",
    "nearest_edit_ratio",
    "nearest_partial_ratio",
    "nearest_effective_edit_ratio",
    "nearest_prefix_segment_ratio",
    "nearest_composite",
    "max_composite",
    "max_edit_ratio",
    "max_partial_ratio",
    "max_prefix_segment_ratio",
    "example_config_id",
    "example_weight_profile",
    "example_edit_weight",
    "example_partial_weight",
    "example_prefix_weight",
    "example_ambig_min_composite",
    "example_ambig_min_edit",
    "example_high_min_composite",
    "example_high_min_edit",
    "example_margin_min",
    "example_current_result",
    "baseline_result",
    "resolved_report_path",
    "statement_excerpt",
    "proof_excerpt",
]

OUTPUT_FIELDS = [
    "split",
    "weight_profile",
    "config_id",
    "composite_edit_weight",
    "composite_partial_weight",
    "composite_prefix_weight",
    "ambig_min_composite",
    "ambig_min_edit",
    "high_min_composite",
    "high_min_edit",
    "margin_min",
    "reports_total",
    "statements_total",
    "comparable_total",
    "programmatic_reference_total",
    "structured_comparable_reference_total",
    "exact_match_total",
    "same_type_wrong_locator_total",
    "same_locator_wrong_type_total",
    "ambiguous_total",
    "structured_only_total",
    "programmatic_only_total",
    "accepted_case_count",
    "unlabeled_accepted",
    "new_unlabeled_accepted_vs_baseline",
    "accepted_bad_programmatic_reference",
    "accepted_bad_structured_reference",
    "accepted_bad_reference_total",
    "labeled_true_positive",
    "labeled_false_positive",
    "labeled_false_negative",
    "labeled_precision",
    "labeled_recall",
    "labeled_f1",
    "is_selected",
]

_WORKER_REPORTS: list[ResolvedReport] = []
_WORKER_LABELS: dict[str, LabelRecord] = {}
_WORKER_BASELINE_LOOKUP: AcceptedLookup = {}


@dataclass(frozen=True, slots=True)
class WeightedReferenceProfile:
    """Reference fuzzy thresholds plus a composite weight vector."""

    weight_name: str
    weights: ReferenceFuzzyWeights
    ambig_min_composite: float
    ambig_min_edit: float
    high_min_composite: float
    high_min_edit: float
    margin_min: float

    @property
    def threshold_id(self) -> str:
        return (
            f"ac{format_sweep_number(self.ambig_min_composite)}"
            f"_ae{format_sweep_number(self.ambig_min_edit)}"
            f"_hc{format_sweep_number(self.high_min_composite)}"
            f"_he{format_sweep_number(self.high_min_edit)}"
            f"_m{format_sweep_number(self.margin_min)}"
        )

    @property
    def config_id(self) -> str:
        return (
            f"we{format_sweep_number(self.weights.edit)}"
            f"_wp{format_sweep_number(self.weights.partial)}"
            f"_wx{format_sweep_number(self.weights.prefix)}"
            f"_{self.threshold_id}"
        )

    def fuzzy_config(self) -> ReferenceFuzzyConfig:
        return ReferenceFuzzyConfig(
            ambig_min_composite=self.ambig_min_composite,
            ambig_min_edit=self.ambig_min_edit,
            high_min_composite=self.high_min_composite,
            high_min_edit=self.high_min_edit,
            margin_min=self.margin_min,
            composite_weights=self.weights,
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "ambig_min_composite": self.ambig_min_composite,
            "ambig_min_edit": self.ambig_min_edit,
            "high_min_composite": self.high_min_composite,
            "high_min_edit": self.high_min_edit,
            "margin_min": self.margin_min,
            "weight_profile": self.weight_name,
            "composite_edit_weight": self.weights.edit,
            "composite_partial_weight": self.weights.partial,
            "composite_prefix_weight": self.weights.prefix,
        }


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _profile_distance_from_current(row: dict[str, Any]) -> float:
    return (
        abs(float(row["composite_edit_weight"]) - 0.45)
        + abs(float(row["composite_partial_weight"]) - 0.20)
        + abs(float(row["composite_prefix_weight"]) - 0.35)
    )


def _metric_value(row: dict[str, Any], key: str, default: float = -1.0) -> float:
    value = row.get(key)
    if value in (None, ""):
        return default
    return float(value)


def _bad_reference_accepted_total(row: dict[str, Any]) -> int:
    return int(row.get("accepted_bad_reference_total") or 0)


def _one_sided_total(row: dict[str, Any]) -> int:
    return int(row["structured_only_total"]) + int(row["programmatic_only_total"])


def _selection_key(
    row: dict[str, Any],
) -> tuple[float, float, float, int, int, int, int, float]:
    return (
        _metric_value(row, "labeled_f1"),
        _metric_value(row, "labeled_precision"),
        _metric_value(row, "labeled_recall"),
        -int(row["labeled_false_positive"]),
        -_bad_reference_accepted_total(row),
        -int(row["ambiguous_total"]),
        -_one_sided_total(row),
        -_profile_distance_from_current(row),
    )


def _select_profile(
    rows: list[dict[str, Any]],
    *,
    production_row: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    labeled = [row for row in rows if row.get("labeled_f1") not in (None, "")]
    if not labeled:
        return None
    if production_row is not None:
        production_fp = int(production_row.get("labeled_false_positive") or 0)
        no_fp_regression = [
            row
            for row in labeled
            if int(row.get("labeled_false_positive") or 0) <= production_fp
        ]
        if no_fp_regression:
            labeled = no_fp_regression
    return max(labeled, key=_selection_key)


def _format_metric(value: Any, digits: int = 6) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _write_csv(
    path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str] | None = None
) -> None:
    fieldnames = fieldnames or OUTPUT_FIELDS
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


def _merge_labels(paths: Iterable[Path]) -> dict[str, LabelRecord]:
    merged: dict[str, LabelRecord] = {}
    for path in paths:
        records = load_label_records(path)
        overlap = set(merged) & set(records)
        if overlap:
            examples = ", ".join(sorted(overlap)[:5])
            raise ValueError(f"Duplicate reference review labels: {examples}")
        merged.update(records)
    return merged


def _label_counts(labels: dict[str, LabelRecord]) -> Counter[str]:
    return Counter(record.label for record in labels.values())


def _load_reports_for_buckets(
    buckets: Iterable[str],
    *,
    processed_root: Path,
    model: str,
    report_name: str,
) -> list[ResolvedReport]:
    reports: list[ResolvedReport] = []
    for bucket in buckets:
        reports.extend(
            load_resolved_reports(
                processed_root / bucket,
                model=model,
                report_name=report_name,
            )
        )
    return reports


def _weight_profile_name(weights: ReferenceFuzzyWeights) -> str:
    return (
        f"we{format_sweep_number(weights.edit)}"
        f"_wp{format_sweep_number(weights.partial)}"
        f"_wx{format_sweep_number(weights.prefix)}"
    )


def iter_simplex_weights(
    *, step: float = DEFAULT_WEIGHT_STEP, min_weight: float = DEFAULT_MIN_WEIGHT
) -> list[ReferenceFuzzyWeights]:
    """Generate normalized reference composite weights on a discrete simplex."""

    units = round(1.0 / step)
    min_units = round(min_weight / step)
    if step <= 0:
        raise ValueError("Weight step must be positive.")
    if min_weight < 0:
        raise ValueError("Minimum weight must be non-negative.")
    if abs(units * step - 1.0) > 1e-9:
        raise ValueError("Weight step must divide 1.0 exactly.")

    weights: list[ReferenceFuzzyWeights] = []
    for edit_units in range(min_units, units + 1):
        for partial_units in range(min_units, units + 1 - edit_units):
            prefix_units = units - edit_units - partial_units
            if prefix_units < min_units:
                continue
            weights.append(
                ReferenceFuzzyWeights(
                    edit=round(edit_units * step, 10),
                    partial=round(partial_units * step, 10),
                    prefix=round(prefix_units * step, 10),
                )
            )
    return weights


def iter_refined_partial_heavy_weights(
    *,
    step: float = REQUESTED_REFINED_LOCAL_STEP,
    max_edit: float = REQUESTED_REFINED_LOCAL_MAX,
    max_prefix: float = REQUESTED_REFINED_LOCAL_MAX,
) -> list[ReferenceFuzzyWeights]:
    if step <= 0:
        raise ValueError("Weight step must be positive.")
    edit_units_max = round(max_edit / step)
    prefix_units_max = round(max_prefix / step)
    weights: list[ReferenceFuzzyWeights] = []
    for edit_units in range(0, edit_units_max + 1):
        for prefix_units in range(0, prefix_units_max + 1):
            edit = round(edit_units * step, 10)
            prefix = round(prefix_units * step, 10)
            partial = round(1.0 - edit - prefix, 10)
            if partial < 0:
                continue
            weights.append(
                ReferenceFuzzyWeights(edit=edit, partial=partial, prefix=prefix)
            )
    return weights


def iter_requested_weight_grid(
    *,
    broad_step: float = DEFAULT_WEIGHT_STEP,
    min_weight: float = 0.0,
    refined_step: float = REQUESTED_REFINED_LOCAL_STEP,
) -> list[ReferenceFuzzyWeights]:
    seen: set[ReferenceFuzzyWeights] = set()
    weights: list[ReferenceFuzzyWeights] = []
    for weight in [
        *iter_simplex_weights(step=broad_step, min_weight=min_weight),
        *iter_refined_partial_heavy_weights(step=refined_step),
        PRODUCTION_WEIGHTS,
        PREVIOUS_DIAGNOSTIC_WINNER_WEIGHTS,
        PREVIOUS_DIAGNOSTIC_RUNNER_UP_WEIGHTS,
    ]:
        if weight in seen:
            continue
        seen.add(weight)
        weights.append(weight)
    return weights


def iter_threshold_mode_profiles(
    *,
    threshold_mode: str,
    weights: Iterable[ReferenceFuzzyWeights],
    ambig_min_composite_values: Iterable[float],
    ambig_min_edit_values: Iterable[float],
    high_min_composite_values: Iterable[float],
    high_min_edit_values: Iterable[float],
    margin_min_values: Iterable[float],
    weight_names: dict[ReferenceFuzzyWeights, str] | None = None,
) -> list[WeightedReferenceProfile]:
    if threshold_mode == "fixed-recommended":
        ambig_min_composite_values = (
            FIXED_RECOMMENDED_THRESHOLDS["ambig_min_composite"],
        )
        ambig_min_edit_values = (FIXED_RECOMMENDED_THRESHOLDS["ambig_min_edit"],)
        high_min_composite_values = (
            FIXED_RECOMMENDED_THRESHOLDS["high_min_composite"],
        )
        high_min_edit_values = (FIXED_RECOMMENDED_THRESHOLDS["high_min_edit"],)
        margin_min_values = (FIXED_RECOMMENDED_THRESHOLDS["margin_min"],)
    elif threshold_mode != "full-grid":
        raise ValueError(f"Unsupported threshold mode: {threshold_mode}")

    weight_names = weight_names or {}
    profiles: list[WeightedReferenceProfile] = []
    for weights in weights:
        weight_name = weight_names.get(weights, _weight_profile_name(weights))
        for ambig_min_composite in ambig_min_composite_values:
            for ambig_min_edit in ambig_min_edit_values:
                for high_min_composite in high_min_composite_values:
                    if high_min_composite < ambig_min_composite:
                        continue
                    for high_min_edit in high_min_edit_values:
                        if high_min_edit < ambig_min_edit:
                            continue
                        for margin_min in margin_min_values:
                            profiles.append(
                                WeightedReferenceProfile(
                                    weight_name=weight_name,
                                    weights=weights,
                                    ambig_min_composite=ambig_min_composite,
                                    ambig_min_edit=ambig_min_edit,
                                    high_min_composite=high_min_composite,
                                    high_min_edit=high_min_edit,
                                    margin_min=margin_min,
                                )
                            )
    return profiles


def validate_profile_count(
    profile_count: int,
    *,
    allow_large_grid: bool,
    max_profiles_without_allow: int = MAX_PROFILES_WITHOUT_ALLOW,
) -> None:
    """Fail fast before accidentally launching an expensive reference grid."""

    if allow_large_grid or profile_count <= max_profiles_without_allow:
        return
    raise ValueError(
        f"Refusing to evaluate {profile_count} profiles without --allow-large-grid. "
        f"Use --threshold-mode {DEFAULT_THRESHOLD_MODE} for the intended "
        "weight-only sweep, or pass --allow-large-grid for a larger grid."
    )


def _annotate_row(
    row: dict[str, Any],
    profile: WeightedReferenceProfile,
    split: str,
    accepted_case_ids: set[str],
    labels: dict[str, LabelRecord],
) -> dict[str, Any]:
    row = dict(row)
    row.update(profile.to_config_dict())
    row["split"] = split
    row["accepted_case_count"] = len(accepted_case_ids)
    row["unlabeled_accepted"] = len(accepted_case_ids - set(labels))
    row["accepted_bad_programmatic_reference"] = sum(
        1
        for case_id in accepted_case_ids
        if labels.get(case_id) is not None
        and labels[case_id].label == "bad_programmatic_reference"
    )
    row["accepted_bad_structured_reference"] = sum(
        1
        for case_id in accepted_case_ids
        if labels.get(case_id) is not None
        and labels[case_id].label == "bad_structured_reference"
    )
    row["accepted_bad_reference_total"] = (
        row["accepted_bad_programmatic_reference"]
        + row["accepted_bad_structured_reference"]
    )
    row["new_unlabeled_accepted_vs_baseline"] = 0
    row["is_selected"] = False
    return row


def _fill_baseline_review_results(
    review_rows: list[dict[str, Any]],
    baseline_lookup: AcceptedLookup,
) -> None:
    for row in review_rows:
        structured_identity = str(row.get("structured_identity") or "")
        programmatic_identity = str(row.get("programmatic_identity") or "")
        if not structured_identity or not programmatic_identity:
            continue
        baseline_entry = baseline_lookup.get(
            (
                str(row.get("paper_id") or ""),
                int(row.get("statement_index") or 0),
                structured_identity,
                programmatic_identity,
            )
        )
        if baseline_entry is not None:
            row["baseline_result"] = baseline_entry.get("result")


def _init_worker(
    reports: list[ResolvedReport],
    labels: dict[str, LabelRecord],
    baseline_lookup: AcceptedLookup,
) -> None:
    global _WORKER_REPORTS, _WORKER_LABELS, _WORKER_BASELINE_LOOKUP
    _WORKER_REPORTS = reports
    _WORKER_LABELS = labels
    _WORKER_BASELINE_LOOKUP = baseline_lookup


def _evaluate_worker(
    index_and_profile: tuple[int, WeightedReferenceProfile],
) -> tuple[int, dict[str, Any], list[str], list[dict[str, Any]]]:
    index, profile = index_and_profile
    row, review_rows, accepted_case_ids = evaluate_profile(
        _WORKER_REPORTS,
        profile,
        _WORKER_LABELS,
        baseline_lookup=_WORKER_BASELINE_LOOKUP,
    )
    return (
        index,
        _annotate_row(row, profile, "", accepted_case_ids, _WORKER_LABELS),
        sorted(accepted_case_ids),
        review_rows,
    )


def _evaluate_profiles(
    *,
    split: str,
    reports: list[ResolvedReport],
    labels: dict[str, LabelRecord],
    profiles: list[WeightedReferenceProfile],
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, set[str]], list[dict[str, Any]]]:
    rows_by_index: dict[int, dict[str, Any]] = {}
    accepted_by_config: dict[str, set[str]] = {}
    review_rows: list[dict[str, Any]] = []
    baseline_profile = _fixed_recommended_baseline_profile()
    (
        baseline_row,
        baseline_review_rows,
        baseline_case_ids,
        baseline_lookup,
    ) = evaluate_profile_with_accepted_lookup(
        reports,
        baseline_profile,
        labels,
    )
    _fill_baseline_review_results(baseline_review_rows, baseline_lookup)
    baseline_index = next(
        (
            index
            for index, profile in enumerate(profiles)
            if profile.config_id == baseline_profile.config_id
        ),
        None,
    )
    profile_jobs = list(enumerate(profiles))
    if baseline_index is not None:
        rows_by_index[baseline_index] = _annotate_row(
            baseline_row,
            profiles[baseline_index],
            split,
            baseline_case_ids,
            labels,
        )
        accepted_by_config[profiles[baseline_index].config_id] = baseline_case_ids
        review_rows.extend(baseline_review_rows)
        profile_jobs = [
            (index, profile)
            for index, profile in profile_jobs
            if index != baseline_index
        ]

    workers = max(1, workers)
    if workers == 1 or len(profile_jobs) <= 1:
        for index, profile in profile_jobs:
            row, profile_review_rows, accepted_case_ids = evaluate_profile(
                reports,
                profile,
                labels,
                baseline_lookup=baseline_lookup,
            )
            rows_by_index[index] = _annotate_row(
                row, profile, split, accepted_case_ids, labels
            )
            accepted_by_config[profile.config_id] = accepted_case_ids
            review_rows.extend(profile_review_rows)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(reports, labels, baseline_lookup),
        ) as executor:
            futures = [
                executor.submit(_evaluate_worker, (index, profile))
                for index, profile in profile_jobs
            ]
            for future in as_completed(futures):
                index, row, accepted_case_ids, profile_review_rows = future.result()
                row["split"] = split
                rows_by_index[index] = row
                accepted_by_config[str(row["config_id"])] = set(accepted_case_ids)
                review_rows.extend(profile_review_rows)

    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    labeled_case_ids = set(labels)
    for row in rows:
        config_cases = accepted_by_config.get(str(row["config_id"]), set())
        row["new_unlabeled_accepted_vs_baseline"] = len(
            (config_cases - baseline_case_ids) - labeled_case_ids
        )
    return rows, accepted_by_config, review_rows


def _fixed_recommended_baseline_profile() -> WeightedReferenceProfile:
    return WeightedReferenceProfile(
        weight_name="production",
        weights=PRODUCTION_WEIGHTS,
        **FIXED_RECOMMENDED_THRESHOLDS,
    )


def _find_row(
    rows: list[dict[str, Any]], profile: WeightedReferenceProfile
) -> dict[str, Any]:
    for row in rows:
        if row["config_id"] == profile.config_id:
            return row
    raise ValueError(f"Missing row for {profile.config_id}")


def _find_weight_row(
    rows: list[dict[str, Any]], weights: ReferenceFuzzyWeights
) -> dict[str, Any] | None:
    for row in rows:
        if (
            float(row["composite_edit_weight"]) == weights.edit
            and float(row["composite_partial_weight"]) == weights.partial
            and float(row["composite_prefix_weight"]) == weights.prefix
        ):
            return row
    return None


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def _result_row(label: str, row: dict[str, Any]) -> list[Any]:
    return [
        label,
        row["weight_profile"],
        row["config_id"],
        _format_metric(row.get("labeled_precision")),
        _format_metric(row.get("labeled_recall")),
        _format_metric(row.get("labeled_f1")),
        row["labeled_true_positive"],
        row["labeled_false_positive"],
        row["labeled_false_negative"],
        row.get("accepted_case_count", 0),
        row.get("unlabeled_accepted", 0),
        _bad_reference_accepted_total(row),
        row["ambiguous_total"],
        row["same_type_wrong_locator_total"],
        row["structured_only_total"],
        row["programmatic_only_total"],
    ]


def _read_label_rows(
    paths: Iterable[Path], *, seed_origin: bool = False
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                case_id = str(row.get("case_id") or "").strip()
                if not case_id or case_id in rows:
                    continue
                label_row = {
                    field: row.get(field, "") for field in REFERENCE_REVIEW_LABEL_FIELDS
                }
                if seed_origin:
                    label_row["case_origin"] = "seeded_fuzzy_label"
                    label_row["seed_label_source_path"] = str(path)
                rows[case_id] = label_row
    return rows


def _first_present(*values: Any) -> Any:
    for value in values:
        if value not in (None, ""):
            return value
    return ""


def _max_into(row: dict[str, Any], key: str, value: Any) -> None:
    if value in (None, ""):
        return
    if row.get(key) in (None, "") or float(value) > float(row[key]):
        row[key] = value


def _aggregate_review_queue(review_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    aggregated: dict[str, dict[str, Any]] = {}
    config_ids: dict[str, set[str]] = {}
    weight_profiles: dict[str, set[str]] = {}
    case_kinds: dict[str, set[str]] = {}
    risk_reasons: dict[str, set[str]] = {}

    for review_row in review_rows:
        case_id = str(review_row.get("case_id") or "")
        if not case_id:
            continue
        if case_id not in aggregated:
            aggregated[case_id] = {
                "case_id": case_id,
                "case_kind": review_row.get("case_kind"),
                "paper_id": review_row.get("paper_id"),
                "statement_index": review_row.get("statement_index"),
                "part_file": review_row.get("part_file"),
                "part_statement_index": review_row.get("part_statement_index"),
                "unmatched_side": review_row.get("unmatched_side"),
                "structured_identity": review_row.get("structured_identity"),
                "structured_category": review_row.get("structured_category"),
                "structured_type": review_row.get("structured_type"),
                "structured_locator": review_row.get("structured_locator"),
                "structured_raw": review_row.get("structured_raw"),
                "programmatic_identity": review_row.get("programmatic_identity"),
                "programmatic_category": review_row.get("programmatic_category"),
                "programmatic_type": review_row.get("programmatic_type"),
                "programmatic_locator": review_row.get("programmatic_locator"),
                "programmatic_raw": review_row.get("programmatic_raw"),
                "programmatic_source_field": review_row.get(
                    "programmatic_source_field"
                ),
                "nearest_counterpart_identity": review_row.get(
                    "nearest_counterpart_identity"
                ),
                "nearest_counterpart_category": review_row.get(
                    "nearest_counterpart_category"
                ),
                "nearest_counterpart_type": review_row.get("nearest_counterpart_type"),
                "nearest_counterpart_locator": review_row.get(
                    "nearest_counterpart_locator"
                ),
                "nearest_counterpart_raw": review_row.get("nearest_counterpart_raw"),
                "nearest_edit_ratio": review_row.get("nearest_edit_ratio"),
                "nearest_partial_ratio": review_row.get("nearest_partial_ratio"),
                "nearest_effective_edit_ratio": review_row.get(
                    "nearest_effective_edit_ratio"
                ),
                "nearest_prefix_segment_ratio": review_row.get(
                    "nearest_prefix_segment_ratio"
                ),
                "nearest_composite": review_row.get("nearest_composite"),
                "max_composite": review_row.get("composite"),
                "max_edit_ratio": review_row.get("edit_ratio"),
                "max_partial_ratio": review_row.get("partial_ratio"),
                "max_prefix_segment_ratio": review_row.get("prefix_segment_ratio"),
                "example_config_id": review_row.get("config_id"),
                "example_weight_profile": review_row.get("weight_profile"),
                "example_edit_weight": review_row.get("composite_edit_weight"),
                "example_partial_weight": review_row.get("composite_partial_weight"),
                "example_prefix_weight": review_row.get("composite_prefix_weight"),
                "example_ambig_min_composite": review_row.get("ambig_min_composite"),
                "example_ambig_min_edit": review_row.get("ambig_min_edit"),
                "example_high_min_composite": review_row.get("high_min_composite"),
                "example_high_min_edit": review_row.get("high_min_edit"),
                "example_margin_min": review_row.get("margin_min"),
                "example_current_result": review_row.get("current_result"),
                "baseline_result": review_row.get("baseline_result"),
                "resolved_report_path": review_row.get("resolved_report_path"),
                "statement_excerpt": review_row.get("statement_excerpt"),
                "proof_excerpt": review_row.get("proof_excerpt"),
            }
            config_ids[case_id] = set()
            weight_profiles[case_id] = set()
            case_kinds[case_id] = set()
            risk_reasons[case_id] = set()

        _max_into(aggregated[case_id], "max_composite", review_row.get("composite"))
        _max_into(aggregated[case_id], "max_edit_ratio", review_row.get("edit_ratio"))
        _max_into(
            aggregated[case_id], "max_partial_ratio", review_row.get("partial_ratio")
        )
        _max_into(
            aggregated[case_id],
            "max_prefix_segment_ratio",
            review_row.get("prefix_segment_ratio"),
        )
        _max_into(
            aggregated[case_id],
            "nearest_composite",
            review_row.get("nearest_composite"),
        )
        _max_into(
            aggregated[case_id],
            "nearest_edit_ratio",
            review_row.get("nearest_edit_ratio"),
        )
        _max_into(
            aggregated[case_id],
            "nearest_partial_ratio",
            review_row.get("nearest_partial_ratio"),
        )
        _max_into(
            aggregated[case_id],
            "nearest_effective_edit_ratio",
            review_row.get("nearest_effective_edit_ratio"),
        )
        _max_into(
            aggregated[case_id],
            "nearest_prefix_segment_ratio",
            review_row.get("nearest_prefix_segment_ratio"),
        )
        config_ids[case_id].add(str(review_row.get("config_id") or ""))
        weight_profiles[case_id].add(str(review_row.get("weight_profile") or ""))
        case_kinds[case_id].add(str(review_row.get("case_kind") or ""))
        risk_reasons[case_id].update(
            item
            for item in str(review_row.get("risk_reasons") or "").split(";")
            if item
        )

    rows = []
    for case_id, row in aggregated.items():
        row["surfaced_by_config_count"] = len(config_ids[case_id])
        row["surfaced_by_weight_profiles"] = ";".join(
            sorted(item for item in weight_profiles[case_id] if item)
        )
        row["source_case_kinds"] = ";".join(
            sorted(item for item in case_kinds[case_id] if item)
        )
        row["case_kind"] = row["source_case_kinds"]
        row["source_risk_reasons"] = ";".join(sorted(risk_reasons[case_id]))
        rows.append(row)
    return sorted(
        rows,
        key=lambda row: (
            str(row.get("paper_id") or ""),
            int(row.get("statement_index") or 0),
            str(row.get("case_id") or ""),
        ),
    )


def _review_scope_counts(review_rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "fuzzy_pair_review_cases": 0,
        "structured_only_review_cases": 0,
        "programmatic_only_review_cases": 0,
    }
    for row in review_rows:
        case_kinds = {
            item
            for item in str(
                row.get("source_case_kinds") or row.get("case_kind") or ""
            ).split(";")
            if item
        }
        if {"false_positive", "false_negative"} & case_kinds:
            counts["fuzzy_pair_review_cases"] += 1
        if "structured_only_unmatched" in case_kinds:
            counts["structured_only_review_cases"] += 1
        if "programmatic_only_unmatched" in case_kinds:
            counts["programmatic_only_review_cases"] += 1
    return counts


def _label_stub_with_provenance(
    review_row: dict[str, Any],
    *,
    run_id: str,
    generated_at_utc: str,
) -> dict[str, Any]:
    row = {field: "" for field in REFERENCE_REVIEW_LABEL_FIELDS}
    row.update(
        {
            "case_id": review_row.get("case_id"),
            "paper_id": review_row.get("paper_id"),
            "statement_index": review_row.get("statement_index"),
            "structured_identity": review_row.get("structured_identity"),
            "programmatic_identity": review_row.get("programmatic_identity"),
            "label": "",
            "reviewer": "",
            "notes": "",
            "updated_at_utc": "",
            "case_origin": "generated_weight_sweep",
            "generated_by_run_id": run_id,
            "generated_at_utc": generated_at_utc,
            "source_config_id": _first_present(
                review_row.get("example_config_id"), review_row.get("config_id")
            ),
            "source_weight_profile": _first_present(
                review_row.get("example_weight_profile"),
                review_row.get("weight_profile"),
            ),
            "source_edit_weight": _first_present(
                review_row.get("example_edit_weight"),
                review_row.get("composite_edit_weight"),
            ),
            "source_partial_weight": _first_present(
                review_row.get("example_partial_weight"),
                review_row.get("composite_partial_weight"),
            ),
            "source_prefix_weight": _first_present(
                review_row.get("example_prefix_weight"),
                review_row.get("composite_prefix_weight"),
            ),
            "source_ambig_min_composite": _first_present(
                review_row.get("example_ambig_min_composite"),
                review_row.get("ambig_min_composite"),
            ),
            "source_ambig_min_edit": _first_present(
                review_row.get("example_ambig_min_edit"),
                review_row.get("ambig_min_edit"),
            ),
            "source_high_min_composite": _first_present(
                review_row.get("example_high_min_composite"),
                review_row.get("high_min_composite"),
            ),
            "source_high_min_edit": _first_present(
                review_row.get("example_high_min_edit"),
                review_row.get("high_min_edit"),
            ),
            "source_margin_min": _first_present(
                review_row.get("example_margin_min"), review_row.get("margin_min")
            ),
            "source_case_kinds": _first_present(
                review_row.get("source_case_kinds"),
                review_row.get("case_kind"),
            ),
            "source_risk_reasons": _first_present(
                review_row.get("source_risk_reasons"),
                review_row.get("risk_reasons"),
            ),
        }
    )
    return row


def sync_review_labels_with_provenance(
    path: Path,
    review_rows: list[dict[str, Any]],
    seed_label_rows: dict[str, dict[str, Any]],
    *,
    run_id: str,
    generated_at_utc: str,
) -> list[dict[str, Any]]:
    existing = _read_label_rows([path]) if path.exists() else {}
    label_rows = dict(seed_label_rows)
    label_rows.update(existing)
    for review_row in review_rows:
        case_id = str(review_row.get("case_id") or "")
        if not case_id or case_id in label_rows:
            continue
        label_rows[case_id] = _label_stub_with_provenance(
            review_row,
            run_id=run_id,
            generated_at_utc=generated_at_utc,
        )
    ordered = sorted(
        label_rows.values(),
        key=lambda row: (
            str(row.get("paper_id") or ""),
            int(row.get("statement_index") or 0),
            str(row.get("case_id") or ""),
        ),
    )
    _write_csv(path, ordered, fieldnames=REFERENCE_REVIEW_LABEL_FIELDS)
    return ordered


def _render_report(payload: dict[str, Any]) -> str:
    train_rows = payload["train_rows"]
    eval_rows = payload["eval_rows"]
    selected_train = payload["selected_train"]
    eval_oracle = payload["eval_oracle"]
    baseline_train = payload["baseline_train"]
    baseline_eval = payload["baseline_eval"]
    previous_diagnostic_train = payload.get("previous_diagnostic_train")
    previous_diagnostic_eval = payload.get("previous_diagnostic_eval")
    previous_diagnostic_runner_up_train = payload.get(
        "previous_diagnostic_runner_up_train"
    )
    previous_diagnostic_runner_up_eval = payload.get(
        "previous_diagnostic_runner_up_eval"
    )
    label_counts = payload["label_counts"]
    run_id = payload["run_id"]
    fixed = payload["fixed_thresholds"]
    diagnostic_selection = payload["diagnostic_selection"]

    top_train = sorted(train_rows, key=_selection_key, reverse=True)[:20]
    top_eval = sorted(eval_rows, key=_selection_key, reverse=True)[:20]

    main_rows = [
        _result_row("Production weights, train", baseline_train),
    ]
    if baseline_eval is not None:
        main_rows.append(_result_row("Production weights, eval", baseline_eval))
    if previous_diagnostic_train is not None:
        main_rows.append(
            _result_row("Previous diagnostic winner, train", previous_diagnostic_train)
        )
        if previous_diagnostic_eval is not None:
            main_rows.append(
                _result_row(
                    "Previous diagnostic winner, eval", previous_diagnostic_eval
                )
            )
    if previous_diagnostic_runner_up_train is not None:
        main_rows.append(
            _result_row(
                "Previous diagnostic runner-up, train",
                previous_diagnostic_runner_up_train,
            )
        )
        if previous_diagnostic_runner_up_eval is not None:
            main_rows.append(
                _result_row(
                    "Previous diagnostic runner-up, eval",
                    previous_diagnostic_runner_up_eval,
                )
            )
    if selected_train is not None:
        main_rows.append(_result_row("Train-selected, train", selected_train))
        if payload["selected_eval"] is not None:
            main_rows.append(
                _result_row("Train-selected, eval", payload["selected_eval"])
            )
    if eval_oracle is not None:
        main_rows.append(_result_row("Eval oracle diagnostic", eval_oracle))

    weight_rows = [
        [
            "simplex",
            payload["weight_step"],
            payload["min_weight"],
            payload["weight_profile_count"],
        ]
    ]

    label_rows = [
        [
            label,
            label_counts.get("train", {}).get(label, 0),
            label_counts.get("eval", {}).get(label, 0),
            label_counts.get("all", {}).get(label, 0),
        ]
        for label in [
            "correct_pair",
            "should_pair_different_reference",
            "should_remain_separate",
            "bad_programmatic_reference",
            "bad_structured_reference",
            "uncertain",
        ]
    ]

    top_headers = [
        "Weights",
        "Config",
        "Precision",
        "Recall",
        "F1",
        "TP",
        "FP",
        "FN",
        "Accepted",
        "Unlabeled Accepted",
        "Bad Accepted",
        "Ambiguous",
        "Wrong Locator",
        "Structured Only",
        "Programmatic Only",
    ]
    top_train_rows = [
        [
            row["weight_profile"],
            row["config_id"],
            _format_metric(row.get("labeled_precision")),
            _format_metric(row.get("labeled_recall")),
            _format_metric(row.get("labeled_f1")),
            row["labeled_true_positive"],
            row["labeled_false_positive"],
            row["labeled_false_negative"],
            row.get("accepted_case_count", 0),
            row.get("unlabeled_accepted", 0),
            _bad_reference_accepted_total(row),
            row["ambiguous_total"],
            row["same_type_wrong_locator_total"],
            row["structured_only_total"],
            row["programmatic_only_total"],
        ]
        for row in top_train
    ]
    top_eval_rows = [
        [
            row["weight_profile"],
            row["config_id"],
            _format_metric(row.get("labeled_precision")),
            _format_metric(row.get("labeled_recall")),
            _format_metric(row.get("labeled_f1")),
            row["labeled_true_positive"],
            row["labeled_false_positive"],
            row["labeled_false_negative"],
            row.get("accepted_case_count", 0),
            row.get("unlabeled_accepted", 0),
            _bad_reference_accepted_total(row),
            row["ambiguous_total"],
            row["same_type_wrong_locator_total"],
            row["structured_only_total"],
            row["programmatic_only_total"],
        ]
        for row in top_eval
    ]

    recommendation = "No train-selected profile was available under the loaded labels."
    if selected_train and selected_train["config_id"] == baseline_train["config_id"]:
        recommendation = (
            "Keep the current production reference fuzzy composite weights for now. "
            "The training selection did not produce a better weight profile under the "
            "fixed recommended thresholds and available labels."
        )
    elif selected_train:
        eval_disagrees = False
        if baseline_eval is not None and payload.get("selected_eval") is not None:
            selected_eval = payload["selected_eval"]
            eval_disagrees = int(
                selected_eval.get("labeled_false_positive") or 0
            ) > int(baseline_eval.get("labeled_false_positive") or 0) or _metric_value(
                selected_eval, "labeled_f1", 0.0
            ) < _metric_value(baseline_eval, "labeled_f1", 0.0)
        if (
            eval_oracle is not None
            and eval_oracle["config_id"] != selected_train["config_id"]
        ):
            eval_disagrees = True

        if eval_disagrees:
            recommendation = (
                f"Require more review before changing production. The train-selected "
                f"profile is `{selected_train['config_id']}`, but eval diagnostics "
                "do not select the same profile and show a potential regression versus "
                "production."
            )
        else:
            recommendation = (
                f"Adopt `{selected_train['config_id']}` as the production candidate if "
                "the remaining engineering review agrees with the train-first selection "
                "rule. Eval remains diagnostic and was not used to choose this profile."
            )
    if diagnostic_selection:
        recommendation += (
            " Labeled true positives were all zero, so the selection is operational "
            "and diagnostic rather than a validated precision-recall optimization."
        )

    partial_heavy_interpretation = (
        "The partial-heavy region remains competitive under the completed labels."
    )
    if selected_train:
        selected_partial = float(selected_train["composite_partial_weight"])
        production_f1 = _metric_value(baseline_train, "labeled_f1", 0.0)
        selected_f1 = _metric_value(selected_train, "labeled_f1", 0.0)
        if selected_partial >= 0.80 and selected_f1 >= production_f1:
            partial_heavy_interpretation = (
                "The partial-heavy formula remains the train-selected direction after "
                "one-sided cases are labeled; it improves labeled pair F1 without a "
                "labeled false-positive regression against production."
            )
        elif selected_partial < 0.80:
            partial_heavy_interpretation = (
                "The completed one-sided labels weaken the case for the extreme "
                "partial-heavy formula; the train-selected candidate is closer to a "
                "mixed-weight locator score."
            )

    eval_section = (
        _markdown_table(top_headers, top_eval_rows)
        if eval_rows
        else "No usable eval reports were found for `301-400`."
    )

    return f"""# Reference Fuzzy Composite Weight Sweep

## Purpose

This report checks whether the reference-audit fuzzy matcher's locator composite weights should be optimized while holding the non-weight fuzzy config fixed at the prior 1-300 recommendation. It is report-only: the production formula remains:

```text
composite = 0.45 * edit_ratio
          + 0.20 * partial_ratio
          + 0.35 * prefix_segment_ratio
```

with the existing segment-count penalty, numeric-tail penalty, and single-segment numeric typo boost.

## Methodology

- Run id: `{run_id}`.
- Training split: `{", ".join(payload["train_buckets"])}`.
- Eval split: `{payload["eval_bucket"]}`{" (not run: no usable reports)" if not eval_rows else ""}.
- Model: `{payload["model"]}`.
- Matcher target: reference-audit fuzzy locator matching, after exact matches and same-locator/wrong-type pairs are consumed.
- Threshold mode: `{payload["threshold_mode"]}`.
- Fixed recommended thresholds: `ambig_min_composite={fixed["ambig_min_composite"]}`, `ambig_min_edit={fixed["ambig_min_edit"]}`, `high_min_composite={fixed["high_min_composite"]}`, `high_min_edit={fixed["high_min_edit"]}`, `margin_min={fixed["margin_min"]}`.
- Weight grid: `{payload.get("weight_mode", "simplex")}`; broad simplex step `{payload["weight_step"]}` with each weight `>= {payload["min_weight"]}`, plus the requested refined partial-heavy grid when enabled.
- Training profile count: `{len(train_rows)}`. Weight profile count: `{payload["weight_profile_count"]}`.
- Selection rule: prefer profiles with no regression against production on labeled false positives; maximize training labeled F1; break ties by higher precision, higher recall, fewer false positives, fewer accepted `bad_programmatic_reference` / `bad_structured_reference` labels, fewer ambiguous components, fewer one-sided unmatched references, and finally the smallest L1 distance from production weights.
- Eval oracle is diagnostic only and is not used to choose the recommendation.

## Circularity Caveat

The review labels used here are the completed train/eval labels from `20260518T205058Z`, including one-sided structured-only and programmatic-only cases. Pair F1 is still calculated on labeled pair outcomes; one-sided labels are reported as operational counts and tie-break inputs where they correspond to accepted fuzzy pairs.

## Label Coverage

{_markdown_table(["Label", "Train", "Eval", "Total"], label_rows)}

## Weight Grid

{_markdown_table(["Mode", "Step", "Min Weight", "Profiles"], weight_rows)}

## Review Queue

The run writes deduplicated review queues and label CSVs with provenance columns under the new output directory. Input train/eval labels are preserved and copied into the new run's label outputs; newly surfaced cases, if any, are added there with blank labels. The queue covers fuzzy pair review cases plus one-sided `structured_only` and `programmatic_only` unmatched references.

- Train fuzzy pair review cases: `{payload["train_review_scope_counts"]["fuzzy_pair_review_cases"]}`.
- Train structured-only review cases: `{payload["train_review_scope_counts"]["structured_only_review_cases"]}`.
- Train programmatic-only review cases: `{payload["train_review_scope_counts"]["programmatic_only_review_cases"]}`.
- Total train review cases: `{len(payload["train_review_rows"])}`.
- Train unlabeled cases needing review: `{payload["train_unlabeled_count"]}`.
- Eval fuzzy pair review cases: `{payload["eval_review_scope_counts"]["fuzzy_pair_review_cases"]}`.
- Eval structured-only review cases: `{payload["eval_review_scope_counts"]["structured_only_review_cases"]}`.
- Eval programmatic-only review cases: `{payload["eval_review_scope_counts"]["programmatic_only_review_cases"]}`.
- Total eval review cases: `{len(payload["eval_review_rows"])}`.
- Eval unlabeled cases needing review: `{payload["eval_unlabeled_count"]}`.

## Interpretation

{partial_heavy_interpretation}

## Main Results

{_markdown_table(["Scenario", "Weights", "Config", "Precision", "Recall", "F1", "TP", "FP", "FN", "Accepted", "Unlabeled Accepted", "Bad Accepted", "Ambiguous", "Wrong Locator", "Structured Only", "Programmatic Only"], main_rows)}

## Top Training Profiles

{_markdown_table(top_headers, top_train_rows)}

## Top Eval Profiles

{eval_section}

## Recommendation

{recommendation}

Machine-readable outputs were written to `{payload["output_dir"]}`.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/validate reference fuzzy composite score weight profiles."
    )
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_OUTPUT_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPORTS_ROOT / "reference_audit" / "fuzzy_weight_sweep",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPORTS_ROOT / "reference_fuzzy_weight_sweep_refined.md",
    )
    parser.add_argument(
        "--train-label-path",
        type=Path,
        action="append",
        default=None,
        help="Review label CSV for the train split. Can be passed multiple times.",
    )
    parser.add_argument(
        "--eval-label-path",
        type=Path,
        action="append",
        default=None,
        help="Review label CSV for the eval split. Can be passed multiple times.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--report-name", default=DEFAULT_REPORT_NAME)
    parser.add_argument(
        "--threshold-mode",
        choices=["fixed-recommended", "full-grid"],
        default=DEFAULT_THRESHOLD_MODE,
        help=(
            "fixed-recommended sweeps weights only at the prior 1-300 reference "
            "recommendation; full-grid crosses the threshold value lists with weights."
        ),
    )
    parser.add_argument(
        "--weight-mode",
        choices=["simplex", "named", "requested"],
        default="simplex",
        help=(
            "simplex evaluates the broad grid; named keeps the legacy profile set; "
            "requested evaluates the broad grid plus the refined partial-heavy grid."
        ),
    )
    parser.add_argument("--weight-step", type=float, default=DEFAULT_WEIGHT_STEP)
    parser.add_argument("--min-weight", type=float, default=DEFAULT_MIN_WEIGHT)
    parser.add_argument(
        "--ambig-min-composite-values",
        default="76,78,82",
    )
    parser.add_argument(
        "--ambig-min-edit-values",
        default="68,72,76",
    )
    parser.add_argument(
        "--high-min-composite-values",
        default="84,88,92",
    )
    parser.add_argument(
        "--high-min-edit-values",
        default="78,82,86",
    )
    parser.add_argument("--margin-min-values", default="8")
    parser.add_argument("--max-profiles", type=int, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--allow-large-grid",
        action="store_true",
        help="Allow profile counts above the safety limit.",
    )
    parser.add_argument("--workers", type=int, default=1)
    return parser


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    run_id = args.run_id or _utc_run_id()
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    train_label_paths = (
        list(args.train_label_path)
        if args.train_label_path
        else [DEFAULT_LABEL_PATHS[bucket] for bucket in TRAIN_BUCKETS]
    )
    eval_label_paths = list(args.eval_label_path) if args.eval_label_path else []
    train_labels = _merge_labels(train_label_paths)
    eval_labels = _merge_labels(eval_label_paths) if eval_label_paths else {}

    train_reports = _load_reports_for_buckets(
        TRAIN_BUCKETS,
        processed_root=args.processed_root,
        model=args.model,
        report_name=args.report_name,
    )
    eval_reports = (
        []
        if args.skip_eval
        else _load_reports_for_buckets(
            (EVAL_BUCKET,),
            processed_root=args.processed_root,
            model=args.model,
            report_name=args.report_name,
        )
    )

    grid = {
        "ambig_min_composite": parse_float_values(args.ambig_min_composite_values),
        "ambig_min_edit": parse_float_values(args.ambig_min_edit_values),
        "high_min_composite": parse_float_values(args.high_min_composite_values),
        "high_min_edit": parse_float_values(args.high_min_edit_values),
        "margin_min": parse_float_values(args.margin_min_values),
    }
    if args.weight_mode == "named":
        weights = [weights for _, weights in NAMED_WEIGHT_PROFILES]
        weight_names = {weights: name for name, weights in NAMED_WEIGHT_PROFILES}
    elif args.weight_mode == "requested":
        weights = iter_requested_weight_grid(
            broad_step=args.weight_step,
            min_weight=args.min_weight,
            refined_step=REQUESTED_REFINED_LOCAL_STEP,
        )
        weight_names = dict(SPECIAL_WEIGHT_NAMES)
    else:
        weights = iter_simplex_weights(
            step=args.weight_step, min_weight=args.min_weight
        )
        weight_names = dict(SPECIAL_WEIGHT_NAMES)

    profiles = iter_threshold_mode_profiles(
        threshold_mode=args.threshold_mode,
        weights=weights,
        ambig_min_composite_values=grid["ambig_min_composite"],
        ambig_min_edit_values=grid["ambig_min_edit"],
        high_min_composite_values=grid["high_min_composite"],
        high_min_edit_values=grid["high_min_edit"],
        margin_min_values=grid["margin_min"],
        weight_names=weight_names,
    )
    if args.max_profiles is not None:
        profiles = profiles[: args.max_profiles]

    validate_profile_count(len(profiles), allow_large_grid=args.allow_large_grid)

    baseline_profile = _fixed_recommended_baseline_profile()
    if baseline_profile.config_id not in {profile.config_id for profile in profiles}:
        profiles.insert(0, baseline_profile)

    generated_at_utc = datetime.now(timezone.utc).isoformat()
    seed_train_label_rows = _read_label_rows(train_label_paths)
    seed_eval_label_rows = _read_label_rows(eval_label_paths)

    train_rows, _, train_raw_review_rows = _evaluate_profiles(
        split="train",
        reports=train_reports,
        labels=train_labels,
        profiles=profiles,
        workers=args.workers,
    )
    baseline_profile = _fixed_recommended_baseline_profile()
    baseline_train = _find_row(train_rows, baseline_profile)
    selected_train = _select_profile(train_rows, production_row=baseline_train)
    selected_config_id = selected_train["config_id"] if selected_train else None
    for row in train_rows:
        row["is_selected"] = row["config_id"] == selected_config_id

    eval_rows: list[dict[str, Any]] = []
    eval_raw_review_rows: list[dict[str, Any]] = []
    if eval_reports:
        eval_rows, _, eval_raw_review_rows = _evaluate_profiles(
            split="eval",
            reports=eval_reports,
            labels=eval_labels,
            profiles=profiles,
            workers=args.workers,
        )
        for row in eval_rows:
            row["is_selected"] = row["config_id"] == selected_config_id

    baseline_eval = _find_row(eval_rows, baseline_profile) if eval_rows else None
    selected_eval = (
        next(row for row in eval_rows if row["config_id"] == selected_config_id)
        if selected_config_id and eval_rows
        else None
    )
    eval_oracle = (
        _select_profile(eval_rows, production_row=baseline_eval)
        if eval_rows and baseline_eval is not None
        else None
    )
    previous_diagnostic_train = _find_weight_row(
        train_rows, PREVIOUS_DIAGNOSTIC_WINNER_WEIGHTS
    )
    previous_diagnostic_eval = (
        _find_weight_row(eval_rows, PREVIOUS_DIAGNOSTIC_WINNER_WEIGHTS)
        if eval_rows
        else None
    )
    previous_diagnostic_runner_up_train = _find_weight_row(
        train_rows, PREVIOUS_DIAGNOSTIC_RUNNER_UP_WEIGHTS
    )
    previous_diagnostic_runner_up_eval = (
        _find_weight_row(eval_rows, PREVIOUS_DIAGNOSTIC_RUNNER_UP_WEIGHTS)
        if eval_rows
        else None
    )

    train_review_rows = _aggregate_review_queue(train_raw_review_rows)
    train_review_scope_counts = _review_scope_counts(train_review_rows)
    train_label_rows = sync_review_labels_with_provenance(
        output_dir / "train_review_labels.csv",
        train_review_rows,
        seed_train_label_rows,
        run_id=run_id,
        generated_at_utc=generated_at_utc,
    )
    train_unlabeled_rows = [
        row for row in train_label_rows if str(row.get("label") or "").strip() == ""
    ]
    _write_csv(output_dir / "train_summary.csv", train_rows)
    _write_csv(
        output_dir / "train_review_queue.csv",
        train_review_rows,
        fieldnames=WEIGHT_REVIEW_QUEUE_FIELDS,
    )
    _write_csv(
        output_dir / "train_unlabeled_cases.csv",
        train_unlabeled_rows,
        fieldnames=REFERENCE_REVIEW_LABEL_FIELDS,
    )
    (output_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "split": "train",
                "rows": train_rows,
                "review_rows": train_review_rows,
                "label_rows": train_label_rows,
                "unlabeled_rows": train_unlabeled_rows,
                "selected_config_id": selected_config_id,
                "dataset": {
                    "buckets": TRAIN_BUCKETS,
                    "reports": len(train_reports),
                    "model": args.model,
                    "threshold_mode": args.threshold_mode,
                    "weight_profile_count": len(weights),
                    "profile_count": len(profiles),
                    "fixed_thresholds": FIXED_RECOMMENDED_THRESHOLDS,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if eval_rows:
        eval_review_rows = _aggregate_review_queue(eval_raw_review_rows)
        eval_review_scope_counts = _review_scope_counts(eval_review_rows)
        eval_label_rows = sync_review_labels_with_provenance(
            output_dir / "eval_review_labels.csv",
            eval_review_rows,
            seed_eval_label_rows,
            run_id=run_id,
            generated_at_utc=generated_at_utc,
        )
        eval_unlabeled_rows = [
            row for row in eval_label_rows if str(row.get("label") or "").strip() == ""
        ]
        _write_csv(output_dir / "eval_summary.csv", eval_rows)
        _write_csv(
            output_dir / "eval_review_queue.csv",
            eval_review_rows,
            fieldnames=WEIGHT_REVIEW_QUEUE_FIELDS,
        )
        _write_csv(
            output_dir / "eval_unlabeled_cases.csv",
            eval_unlabeled_rows,
            fieldnames=REFERENCE_REVIEW_LABEL_FIELDS,
        )
        (output_dir / "eval_summary.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "split": "eval",
                    "rows": eval_rows,
                    "review_rows": eval_review_rows,
                    "label_rows": eval_label_rows,
                    "unlabeled_rows": eval_unlabeled_rows,
                    "selected_config_id": selected_config_id,
                    "dataset": {
                        "bucket": EVAL_BUCKET,
                        "reports": len(eval_reports),
                        "model": args.model,
                        "threshold_mode": args.threshold_mode,
                        "weight_profile_count": len(weights),
                        "profile_count": len(profiles),
                        "fixed_thresholds": FIXED_RECOMMENDED_THRESHOLDS,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        eval_review_rows = []
        eval_review_scope_counts = _review_scope_counts(eval_review_rows)
        eval_label_rows = []
        eval_unlabeled_rows = []

    label_counts = {
        "train": dict(_label_counts(train_labels)),
        "eval": dict(_label_counts(eval_labels)),
        "all": dict(_label_counts({**train_labels, **eval_labels})),
    }
    diagnostic_selection = all(
        int(row.get("labeled_true_positive") or 0) == 0 for row in train_rows
    )
    payload = {
        "run_id": run_id,
        "generated_at_utc": generated_at_utc,
        "model": args.model,
        "report_name": args.report_name,
        "train_buckets": TRAIN_BUCKETS,
        "eval_bucket": EVAL_BUCKET,
        "threshold_mode": args.threshold_mode,
        "fixed_thresholds": FIXED_RECOMMENDED_THRESHOLDS,
        "production_thresholds": PRODUCTION_THRESHOLDS,
        "weight_step": args.weight_step,
        "min_weight": args.min_weight,
        "weight_mode": args.weight_mode,
        "weight_profile_count": len(weights),
        "profile_count": len(profiles),
        "grid": grid,
        "weight_profiles": [
            {
                "name": weight_names.get(weights, _weight_profile_name(weights)),
                "edit": weights.edit,
                "partial": weights.partial,
                "prefix": weights.prefix,
            }
            for weights in weights
        ],
        "train_label_paths": [str(path) for path in train_label_paths],
        "eval_label_paths": [str(path) for path in eval_label_paths],
        "label_counts": label_counts,
        "train_reports": len(train_reports),
        "eval_reports": len(eval_reports),
        "selected_config_id": selected_config_id,
        "eval_oracle_config_id": eval_oracle["config_id"] if eval_oracle else None,
        "diagnostic_selection": diagnostic_selection,
        "output_dir": str(output_dir),
        "baseline_train": baseline_train,
        "baseline_eval": baseline_eval,
        "previous_diagnostic_train": previous_diagnostic_train,
        "previous_diagnostic_eval": previous_diagnostic_eval,
        "previous_diagnostic_runner_up_train": previous_diagnostic_runner_up_train,
        "previous_diagnostic_runner_up_eval": previous_diagnostic_runner_up_eval,
        "selected_train": selected_train,
        "selected_eval": selected_eval,
        "eval_oracle": eval_oracle,
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "train_review_rows": train_review_rows,
        "eval_review_rows": eval_review_rows,
        "train_review_scope_counts": train_review_scope_counts,
        "eval_review_scope_counts": eval_review_scope_counts,
        "train_label_rows": train_label_rows,
        "eval_label_rows": eval_label_rows,
        "train_unlabeled_count": len(train_unlabeled_rows),
        "eval_unlabeled_count": len(eval_unlabeled_rows),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    args.report_path.write_text(_render_report(payload), encoding="utf-8")
    return payload


def main() -> int:
    args = build_parser().parse_args()
    payload = run_sweep(args)
    print(
        f"Evaluated {len(payload['train_rows'])} reference weight profile(s) over "
        f"{payload['train_reports']} train report(s) and {payload['eval_reports']} eval report(s)."
    )
    if payload["selected_config_id"]:
        print(f"Train-selected config: {payload['selected_config_id']}")
    print(f"Wrote: {Path(payload['output_dir']) / 'train_summary.csv'}")
    if payload["eval_rows"]:
        print(f"Wrote: {Path(payload['output_dir']) / 'eval_summary.csv'}")
    print(f"Wrote: {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
