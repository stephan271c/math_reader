"""Run the larger statement verifier threshold/weight grid.

The intended default is a weight-only sweep at fixed recommended thresholds.
Full threshold grids are legacy diagnostics and require an explicit allow flag
because profile counts grow quickly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from project_paths import DATA_ROOT, PROCESSED_OUTPUT_ROOT, REPORTS_ROOT

from .sweep_statement_fuzzy_params import (
    ACCEPTED_RESULTS,
    DEFAULT_MIN_COMPOSITE_VALUES,
    DEFAULT_MIN_LEN_RATIO_VALUES,
    DEFAULT_MIN_PARTIAL_VALUES,
    DEFAULT_MIN_TOKEN_SET_VALUES,
    REVIEW_LABEL_FIELDS,
    SUMMARY_FIELDS,
    LabelRecord,
    SweepProfile,
    _accepted_case_ids,
    _baseline_lookup,
    _collect_review_rows,
    _label_stub,
    _parse_float_values,
    _write_csv,
    build_case_id,
    compute_labeled_metrics,
    evaluate_profile,
    find_llm_output_dirs,
    load_label_records,
)
from .statement_verifier.io import (
    find_all_statements_files,
    load_candidates,
    load_gold_statements,
)
from .statement_verifier.policy_eval import LoadedPaper
from doc_processing.matching.scoring import CompositeWeights
from .statement_verifier.types import MatchResult

TRAIN_BUCKETS = ("1-100", "101-200", "201-300")
EVAL_BUCKET = "301-400"
EVAL_PAPER_LIMIT = 50
DEFAULT_MODEL = "GLM-5"
DEFAULT_LOOKAHEAD = 120
DEFAULT_SELECTION = "earliest_acceptable"
DEFAULT_WEIGHT_STEP = 0.05
DEFAULT_MIN_WEIGHT = 0.05
TOP_CONFIG_LIMIT = 5
DEFAULT_THRESHOLD_MODE = "fixed-recommended"
MAX_PROFILES_WITHOUT_ALLOW = 5_000

CURRENT_BASELINE_WEIGHTS = CompositeWeights(0.50, 0.25, 0.25)
CURRENT_BASELINE_THRESHOLDS = {
    "min_composite": 84.0,
    "min_token_set": 72.0,
    "min_partial": 75.0,
    "min_len_ratio": 0.50,
}

DEFAULT_TRAIN_LABEL_PATHS = (
    REPORTS_ROOT
    / "statement_verifier"
    / "fuzzy_sweep"
    / "20260516T162909Z"
    / "review_labels.csv",
    REPORTS_ROOT
    / "statement_verifier"
    / "fuzzy_sweep"
    / "101-200_20260517T035921Z"
    / "review_labels.csv",
    REPORTS_ROOT
    / "statement_verifier"
    / "fuzzy_sweep"
    / "201-300_20260517T041904Z"
    / "review_labels.csv",
)

FULL_SUMMARY_FIELDS = [
    "split",
    "weight_profile",
    "composite_token_set_weight",
    "composite_token_ratio_weight",
    "composite_partial_weight",
    "accepted_case_count",
    "unlabeled_accepted",
    *SUMMARY_FIELDS,
]

LABEL_PROVENANCE_FIELDS = [
    "case_origin",
    "generated_by_run_id",
    "generated_at_utc",
    "source_config_id",
    "source_weight_profile",
    "source_token_set_weight",
    "source_token_ratio_weight",
    "source_partial_weight",
    "source_min_composite",
    "source_min_token_set",
    "source_min_partial",
    "source_min_len_ratio",
    "source_case_kinds",
    "source_risk_reasons",
    "seed_label_source_path",
]

FULL_REVIEW_LABEL_FIELDS = [
    *REVIEW_LABEL_FIELDS,
    *LABEL_PROVENANCE_FIELDS,
]

REVIEW_QUEUE_FIELDS = [
    "case_id",
    "paper_id",
    "gold_index",
    "candidate_global_index",
    "gold_type",
    "gold_label",
    "gold_line_number",
    "candidate_type",
    "candidate_part_file",
    "candidate_part_number",
    "candidate_index_in_part",
    "gold_excerpt",
    "candidate_excerpt",
    "surfaced_by_config_count",
    "surfaced_by_weight_profiles",
    "surfaced_by_case_kinds",
    "risk_reasons",
    "max_composite",
    "max_token_set_ratio",
    "max_partial_ratio",
    "max_token_ratio",
    "max_token_recall",
    "max_token_precision",
    "min_len_ratio",
    "example_config_id",
    "example_weight_profile",
    "example_token_set_weight",
    "example_token_ratio_weight",
    "example_partial_weight",
    "example_current_result",
    "example_min_composite",
    "example_min_token_set",
    "example_min_partial",
    "example_min_len_ratio_threshold",
    "baseline_result",
    "baseline_candidate_global_index",
]

_WORKER_PAPERS: list[LoadedPaper] = []
_WORKER_LABELS: dict[str, LabelRecord] = {}
_WORKER_BASELINE_MATCHES: dict[tuple[str, int], dict[str, Any]] = {}
_WORKER_INCLUDE_DIAGNOSTICS = True


@dataclass(frozen=True, slots=True)
class ProfileResult:
    """Worker result for one statement verifier grid profile."""

    index: int
    row: dict[str, Any]
    review_rows: list[dict[str, Any]]
    accepted_case_ids: set[str]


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


def current_baseline_profile(
    *, lookahead: int = DEFAULT_LOOKAHEAD, selection: str = DEFAULT_SELECTION
) -> SweepProfile:
    return SweepProfile(
        min_composite=CURRENT_BASELINE_THRESHOLDS["min_composite"],
        min_token_set=CURRENT_BASELINE_THRESHOLDS["min_token_set"],
        min_partial=CURRENT_BASELINE_THRESHOLDS["min_partial"],
        min_len_ratio=CURRENT_BASELINE_THRESHOLDS["min_len_ratio"],
        lookahead=lookahead,
        selection=selection,
        accept_covered=True,
        reorder_recovery=True,
        composite_weights=CURRENT_BASELINE_WEIGHTS,
    )


def iter_simplex_weights(
    *, step: float = DEFAULT_WEIGHT_STEP, min_weight: float = DEFAULT_MIN_WEIGHT
) -> list[CompositeWeights]:
    """Generate normalized composite weights on a discrete simplex."""

    units = round(1.0 / step)
    min_units = round(min_weight / step)
    if abs(units * step - 1.0) > 1e-9:
        raise ValueError("Weight step must divide 1.0 exactly.")
    weights: list[CompositeWeights] = []
    for token_set_units in range(min_units, units + 1):
        for token_ratio_units in range(min_units, units + 1 - token_set_units):
            partial_units = units - token_set_units - token_ratio_units
            if partial_units < min_units:
                continue
            weights.append(
                CompositeWeights(
                    token_set=round(token_set_units * step, 10),
                    token_ratio=round(token_ratio_units * step, 10),
                    partial=round(partial_units * step, 10),
                )
            )
    return weights


def iter_full_grid_profiles(
    *,
    min_composite_values: Iterable[float],
    min_token_set_values: Iterable[float],
    min_partial_values: Iterable[float],
    min_len_ratio_values: Iterable[float],
    weights: Iterable[CompositeWeights],
    lookahead: int,
    selection: str,
    max_profiles: int | None = None,
) -> list[SweepProfile]:
    profiles: list[SweepProfile] = []
    for composite_weights in weights:
        for min_composite in min_composite_values:
            for min_token_set in min_token_set_values:
                for min_partial in min_partial_values:
                    for min_len_ratio in min_len_ratio_values:
                        profiles.append(
                            SweepProfile(
                                min_composite=min_composite,
                                min_token_set=min_token_set,
                                min_partial=min_partial,
                                min_len_ratio=min_len_ratio,
                                lookahead=lookahead,
                                selection=selection,
                                accept_covered=True,
                                reorder_recovery=True,
                                composite_weights=composite_weights,
                            )
                        )
                        if max_profiles is not None and len(profiles) >= max_profiles:
                            return profiles
    return profiles


def iter_threshold_mode_profiles(
    *,
    threshold_mode: str,
    min_composite_values: Iterable[float],
    min_token_set_values: Iterable[float],
    min_partial_values: Iterable[float],
    min_len_ratio_values: Iterable[float],
    weights: Iterable[CompositeWeights],
    lookahead: int,
    selection: str,
    max_profiles: int | None = None,
) -> list[SweepProfile]:
    if threshold_mode == "fixed-recommended":
        min_composite_values = (CURRENT_BASELINE_THRESHOLDS["min_composite"],)
        min_token_set_values = (CURRENT_BASELINE_THRESHOLDS["min_token_set"],)
        min_partial_values = (CURRENT_BASELINE_THRESHOLDS["min_partial"],)
        min_len_ratio_values = (CURRENT_BASELINE_THRESHOLDS["min_len_ratio"],)
    elif threshold_mode != "full-grid":
        raise ValueError(f"Unsupported threshold mode: {threshold_mode}")

    return iter_full_grid_profiles(
        min_composite_values=min_composite_values,
        min_token_set_values=min_token_set_values,
        min_partial_values=min_partial_values,
        min_len_ratio_values=min_len_ratio_values,
        weights=weights,
        lookahead=lookahead,
        selection=selection,
        max_profiles=max_profiles,
    )


def validate_profile_count(
    profile_count: int,
    *,
    allow_large_grid: bool,
    max_profiles_without_allow: int = MAX_PROFILES_WITHOUT_ALLOW,
) -> None:
    """Fail fast before accidentally launching an expensive legacy grid."""

    if allow_large_grid or profile_count <= max_profiles_without_allow:
        return
    raise ValueError(
        f"Refusing to evaluate {profile_count} profiles without --allow-large-grid. "
        f"Use --threshold-mode {DEFAULT_THRESHOLD_MODE} for the intended "
        "weight-only sweep, or pass --allow-large-grid for the legacy full grid."
    )


def _weight_profile(weights: CompositeWeights | None) -> str:
    return (weights or CURRENT_BASELINE_WEIGHTS).id


def _annotate_summary_row(
    row: dict[str, Any],
    profile: SweepProfile,
    accepted_case_ids: set[str],
    labels: dict[str, LabelRecord],
    *,
    split: str,
) -> dict[str, Any]:
    weights = profile.composite_weights or CURRENT_BASELINE_WEIGHTS
    row = dict(row)
    row.update(
        {
            "split": split,
            "weight_profile": weights.id,
            "composite_token_set_weight": weights.token_set,
            "composite_token_ratio_weight": weights.token_ratio,
            "composite_partial_weight": weights.partial,
            "accepted_case_count": len(accepted_case_ids),
            "unlabeled_accepted": len(accepted_case_ids - set(labels)),
        }
    )
    return row


def _accepted_review_rows(
    paper: LoadedPaper,
    matches: list[MatchResult],
    profile: SweepProfile,
    labels: dict[str, LabelRecord],
    baseline_matches: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    candidate_by_gold: dict[int, set[int]] = {}
    for match in matches:
        candidate = match.best_same_type_candidate
        if match.result in ACCEPTED_RESULTS and candidate is not None:
            candidate_by_gold.setdefault(match.gold_index, set()).add(
                candidate.global_index
            )

    for match in matches:
        candidate = match.best_same_type_candidate
        if match.result not in ACCEPTED_RESULTS or candidate is None:
            continue
        case_id = build_case_id(
            paper.paper_id,
            match.gold_index,
            candidate.global_index,
        )
        case_kinds = ["accepted"]
        risk_reasons: list[str] = []
        if case_id not in labels:
            case_kinds.append("accepted_unlabeled")
            risk_reasons.append("accepted_case_missing_label")
        if len(candidate_by_gold.get(match.gold_index, set())) > 1:
            case_kinds.append("candidate_choice_conflict")
            risk_reasons.append("different_configs_choose_different_candidate")
        baseline_entry = baseline_matches.get((paper.paper_id, match.gold_index))
        if baseline_entry and baseline_entry.get("case_id") != case_id:
            case_kinds.append("changed_from_baseline")
            risk_reasons.append("candidate_differs_from_current_baseline")
        if _near_decision_boundary(candidate.metrics, profile):
            case_kinds.append("near_decision_boundary")
            risk_reasons.append("accepted_near_threshold_boundary")
        rows.append(
            {
                "case_id": case_id,
                "case_kind": ";".join(case_kinds),
                "risk_reasons": ";".join(risk_reasons),
                **profile.to_config_dict(),
                "paper_id": paper.paper_id,
                "gold_index": match.gold_index,
                "gold_type": match.gold_type,
                "gold_label": match.gold_label,
                "gold_line_number": match.gold_line_number,
                "candidate_global_index": candidate.global_index,
                "candidate_type": candidate.type,
                "candidate_part_file": candidate.part_file,
                "candidate_part_number": candidate.part_number,
                "candidate_index_in_part": candidate.index_in_part,
                "current_result": match.result,
                "baseline_result": baseline_entry.get("result")
                if baseline_entry
                else None,
                "baseline_candidate_global_index": baseline_entry.get(
                    "candidate_global_index"
                )
                if baseline_entry
                else None,
                "token_set_ratio": candidate.metrics.get("token_set_ratio"),
                "token_ratio": candidate.metrics.get("token_ratio"),
                "partial_ratio": candidate.metrics.get("partial_ratio"),
                "composite": candidate.metrics.get("composite"),
                "len_ratio": candidate.metrics.get("len_ratio"),
                "token_recall": candidate.metrics.get("token_recall"),
                "token_precision": candidate.metrics.get("token_precision"),
                "gold_excerpt": match.gold_excerpt,
                "candidate_excerpt": candidate.excerpt,
            }
        )
    return rows


def _near_decision_boundary(
    metrics: dict[str, float], profile: SweepProfile, *, score_band: float = 2.0
) -> bool:
    composite = float(metrics.get("composite") or 0.0)
    token_set = float(metrics.get("token_set_ratio") or 0.0)
    partial = float(metrics.get("partial_ratio") or 0.0)
    len_ratio = float(metrics.get("len_ratio") or 0.0)
    return (
        0.0 <= composite - profile.min_composite <= score_band
        or 0.0 <= token_set - profile.min_token_set <= score_band
        or 0.0 <= partial - profile.min_partial <= score_band
        or 0.0 <= len_ratio - profile.min_len_ratio <= 0.05
    )


def _review_rows_for_profile(
    papers: list[LoadedPaper],
    matches_by_paper: dict[str, list[MatchResult]],
    profile: SweepProfile,
    labels: dict[str, LabelRecord],
    baseline_matches: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    review_rows: list[dict[str, Any]] = []
    papers_by_id = {paper.paper_id: paper for paper in papers}
    for paper_id, matches in matches_by_paper.items():
        paper = papers_by_id[paper_id]
        review_rows.extend(
            _accepted_review_rows(paper, matches, profile, labels, baseline_matches)
        )
        review_rows.extend(
            _collect_review_rows(paper, matches, profile, baseline_matches)
        )
    return review_rows


def _evaluate_one_profile(
    index: int,
    profile: SweepProfile,
    papers: list[LoadedPaper],
    labels: dict[str, LabelRecord],
    baseline_matches: dict[tuple[str, int], dict[str, Any]],
    *,
    split: str,
    include_diagnostics: bool,
) -> ProfileResult:
    row, _, matches_by_paper = evaluate_profile(
        papers,
        profile,
        labels,
        include_diagnostics=include_diagnostics,
        baseline_matches=baseline_matches,
    )
    accepted_case_ids = _accepted_case_ids(matches_by_paper)
    review_rows = _review_rows_for_profile(
        papers,
        matches_by_paper,
        profile,
        labels,
        baseline_matches,
    )
    return ProfileResult(
        index=index,
        row=_annotate_summary_row(row, profile, accepted_case_ids, labels, split=split),
        review_rows=review_rows,
        accepted_case_ids=accepted_case_ids,
    )


def _init_worker(
    papers: list[LoadedPaper],
    labels: dict[str, LabelRecord],
    baseline_matches: dict[tuple[str, int], dict[str, Any]],
    include_diagnostics: bool,
) -> None:
    global \
        _WORKER_PAPERS, \
        _WORKER_LABELS, \
        _WORKER_BASELINE_MATCHES, \
        _WORKER_INCLUDE_DIAGNOSTICS
    _WORKER_PAPERS = papers
    _WORKER_LABELS = labels
    _WORKER_BASELINE_MATCHES = baseline_matches
    _WORKER_INCLUDE_DIAGNOSTICS = include_diagnostics


def _evaluate_worker(
    split_index_profile: tuple[str, int, SweepProfile],
) -> ProfileResult:
    split, index, profile = split_index_profile
    return _evaluate_one_profile(
        index,
        profile,
        _WORKER_PAPERS,
        _WORKER_LABELS,
        _WORKER_BASELINE_MATCHES,
        split=split,
        include_diagnostics=_WORKER_INCLUDE_DIAGNOSTICS,
    )


def _profile_result_record(result: ProfileResult) -> dict[str, Any]:
    return {
        "index": result.index,
        "config_id": result.row.get("config_id"),
        "row": result.row,
        "accepted_case_ids": sorted(result.accepted_case_ids),
    }


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                yield payload


def _refresh_label_dependent_fields(
    row: dict[str, Any],
    accepted_case_ids: set[str],
    labels: dict[str, LabelRecord],
) -> dict[str, Any]:
    row = dict(row)
    metrics = compute_labeled_metrics(labels, accepted_case_ids)
    row.update(metrics.to_summary_fields())
    row["accepted_case_count"] = len(accepted_case_ids)
    row["unlabeled_accepted"] = len(accepted_case_ids - set(labels))
    return row


def _load_profile_rows(
    path: Path, labels: dict[str, LabelRecord] | None = None
) -> list[dict[str, Any]]:
    rows_by_config: dict[str, tuple[int, dict[str, Any]]] = {}
    for record in _iter_jsonl(path):
        row = record.get("row")
        config_id = str(record.get("config_id") or "")
        if not config_id or not isinstance(row, dict):
            continue
        if labels is not None and isinstance(record.get("accepted_case_ids"), list):
            row = _refresh_label_dependent_fields(
                row,
                {str(case_id) for case_id in record["accepted_case_ids"]},
                labels,
            )
        try:
            index = int(record.get("index") or 0)
        except (TypeError, ValueError):
            index = 0
        rows_by_config[config_id] = (index, row)
    return [
        row
        for _, row in sorted(
            rows_by_config.values(),
            key=lambda item: (item[0] != -1, item[0], str(item[1].get("config_id"))),
        )
    ]


def _completed_config_ids(path: Path) -> set[str]:
    return {
        str(record.get("config_id"))
        for record in _iter_jsonl(path)
        if str(record.get("config_id") or "")
    }


def _write_progress(
    path: Path,
    *,
    split: str,
    completed: int,
    total: int,
    last_config_id: str | None,
    status: str = "running",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "status": status,
        "completed_profiles": completed,
        "total_profiles": total,
        "completion_fraction": round(completed / total, 6) if total else 1.0,
        "last_config_id": last_config_id,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _evaluate_profiles_incremental(
    *,
    split: str,
    papers: list[LoadedPaper],
    labels: dict[str, LabelRecord],
    profiles: list[SweepProfile],
    baseline_profile: SweepProfile,
    workers: int,
    include_diagnostics: bool,
    results_path: Path,
    review_state_path: Path,
    progress_path: Path,
    progress_interval: int,
) -> list[dict[str, Any]]:
    baseline_raw_row, _, baseline_matches_by_paper = evaluate_profile(
        papers,
        baseline_profile,
        labels,
        include_diagnostics=include_diagnostics,
    )
    baseline_matches = _baseline_lookup(baseline_matches_by_paper)
    baseline_accepted_ids = _accepted_case_ids(baseline_matches_by_paper)
    baseline_row = _annotate_summary_row(
        baseline_raw_row,
        baseline_profile,
        baseline_accepted_ids,
        labels,
        split=split,
    )
    baseline_reviews = _review_rows_for_profile(
        papers, baseline_matches_by_paper, baseline_profile, labels, baseline_matches
    )

    all_config_ids = {baseline_profile.config_id}
    all_config_ids.update(profile.config_id for profile in profiles)
    total_profiles = len(all_config_ids)
    done_config_ids = _completed_config_ids(results_path)
    review_state = _load_review_state(review_state_path)
    pending_records: list[dict[str, Any]] = []
    pending_config_ids: set[str] = set()
    last_config_id: str | None = None

    def completed_count() -> int:
        return len(done_config_ids | pending_config_ids)

    def flush_checkpoint(*, status: str = "running") -> None:
        nonlocal last_config_id
        if pending_records:
            _save_review_state(review_state_path, review_state)
            for record in pending_records:
                _append_jsonl(results_path, record)
                done_config_ids.add(str(record["config_id"]))
            pending_config_ids.clear()
            pending_records.clear()
        _write_progress(
            progress_path,
            split=split,
            completed=len(done_config_ids),
            total=total_profiles,
            last_config_id=last_config_id,
            status=status,
        )

    def stage_result(result: ProfileResult) -> None:
        nonlocal last_config_id
        config_id = str(result.row["config_id"])
        _update_review_state(review_state, result.review_rows)
        pending_records.append(_profile_result_record(result))
        pending_config_ids.add(config_id)
        last_config_id = config_id

    if baseline_profile.config_id not in done_config_ids:
        baseline_result = ProfileResult(
            index=-1,
            row=baseline_row,
            review_rows=baseline_reviews,
            accepted_case_ids=baseline_accepted_ids,
        )
        stage_result(baseline_result)
        flush_checkpoint()

    jobs = [
        (split, index, profile)
        for index, profile in enumerate(profiles)
        if profile.config_id not in done_config_ids
    ]
    workers = max(1, int(workers or 1))
    if workers == 1 or len(jobs) <= 1:
        for split_name, index, profile in jobs:
            result = _evaluate_one_profile(
                index,
                profile,
                papers,
                labels,
                baseline_matches,
                split=split_name,
                include_diagnostics=include_diagnostics,
            )
            stage_result(result)
            if completed_count() % max(1, progress_interval) == 0:
                flush_checkpoint()
                print(
                    f"[{split}] checkpointed {len(done_config_ids)}/{total_profiles} profiles",
                    flush=True,
                )
    else:
        max_pending = max(workers, workers * 2)
        job_iter = iter(jobs)
        pending: dict[Future[ProfileResult], tuple[str, int, SweepProfile]] = {}

        def submit_next(executor: ProcessPoolExecutor) -> bool:
            try:
                job = next(job_iter)
            except StopIteration:
                return False
            pending[executor.submit(_evaluate_worker, job)] = job
            return True

        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(papers, labels, baseline_matches, include_diagnostics),
        ) as executor:
            for _ in range(min(max_pending, len(jobs))):
                submit_next(executor)

            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    pending.pop(future)
                    result = future.result()
                    stage_result(result)
                    if completed_count() % max(1, progress_interval) == 0:
                        flush_checkpoint()
                        print(
                            f"[{split}] checkpointed {len(done_config_ids)}/{total_profiles} profiles",
                            flush=True,
                        )
                    submit_next(executor)

    flush_checkpoint(status="complete")
    rows = _load_profile_rows(results_path, labels)
    baseline_row = _baseline_row(rows)
    _add_deltas(rows, baseline_row)
    return rows


def _evaluate_profiles(
    *,
    split: str,
    papers: list[LoadedPaper],
    labels: dict[str, LabelRecord],
    profiles: list[SweepProfile],
    baseline_profile: SweepProfile,
    workers: int,
    include_diagnostics: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, set[str]]]:
    baseline_raw_row, _, baseline_matches_by_paper = evaluate_profile(
        papers,
        baseline_profile,
        labels,
        include_diagnostics=include_diagnostics,
    )
    baseline_matches = _baseline_lookup(baseline_matches_by_paper)
    baseline_accepted_ids = _accepted_case_ids(baseline_matches_by_paper)
    baseline_row = _annotate_summary_row(
        baseline_raw_row,
        baseline_profile,
        baseline_accepted_ids,
        labels,
        split=split,
    )
    baseline_reviews = _review_rows_for_profile(
        papers, baseline_matches_by_paper, baseline_profile, labels, baseline_matches
    )

    results_by_index: dict[int, ProfileResult] = {
        -1: ProfileResult(
            index=-1,
            row=baseline_row,
            review_rows=baseline_reviews,
            accepted_case_ids=baseline_accepted_ids,
        )
    }
    jobs = [
        (split, index, profile)
        for index, profile in enumerate(profiles)
        if profile.config_id != baseline_profile.config_id
    ]
    workers = max(1, int(workers or 1))
    if workers == 1 or len(jobs) <= 1:
        for split_name, index, profile in jobs:
            results_by_index[index] = _evaluate_one_profile(
                index,
                profile,
                papers,
                labels,
                baseline_matches,
                split=split_name,
                include_diagnostics=include_diagnostics,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(papers, labels, baseline_matches, include_diagnostics),
        ) as executor:
            futures = [executor.submit(_evaluate_worker, job) for job in jobs]
            for future in wait(futures).done:
                result = future.result()
                results_by_index[result.index] = result

    ordered_results = [
        results_by_index[index] for index in sorted(results_by_index) if index != -1
    ]
    rows = [result.row for result in ordered_results]
    if not any(row["config_id"] == baseline_row["config_id"] for row in rows):
        rows.insert(0, baseline_row)

    review_rows: list[dict[str, Any]] = []
    accepted_by_config: dict[str, set[str]] = {
        baseline_row["config_id"]: baseline_accepted_ids
    }
    for result in [results_by_index[-1], *ordered_results]:
        review_rows.extend(result.review_rows)
        accepted_by_config[str(result.row["config_id"])] = result.accepted_case_ids

    _add_deltas(rows, baseline_row)
    return rows, review_rows, accepted_by_config


def _add_deltas(rows: list[dict[str, Any]], baseline_row: dict[str, Any]) -> None:
    for row in rows:
        row["delta_matched_total"] = int(row.get("matched_total", 0)) - int(
            baseline_row.get("matched_total", 0)
        )
        row["delta_missing"] = int(row.get("missing", 0)) - int(
            baseline_row.get("missing", 0)
        )
        row["delta_truncated_like"] = int(row.get("truncated_like", 0)) - int(
            baseline_row.get("truncated_like", 0)
        )
        row["delta_type_mismatch_only"] = int(row.get("type_mismatch_only", 0)) - int(
            baseline_row.get("type_mismatch_only", 0)
        )


def _metric_float(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if value in (None, ""):
        return -1.0
    return float(value)


def _selection_distance(row: dict[str, Any]) -> float:
    weight_distance = (
        abs(
            float(row["composite_token_set_weight"])
            - CURRENT_BASELINE_WEIGHTS.token_set
        )
        + abs(
            float(row["composite_token_ratio_weight"])
            - CURRENT_BASELINE_WEIGHTS.token_ratio
        )
        + abs(float(row["composite_partial_weight"]) - CURRENT_BASELINE_WEIGHTS.partial)
    ) * 100.0
    threshold_distance = (
        abs(float(row["min_composite"]) - CURRENT_BASELINE_THRESHOLDS["min_composite"])
        + abs(
            float(row["min_token_set"]) - CURRENT_BASELINE_THRESHOLDS["min_token_set"]
        )
        + abs(float(row["min_partial"]) - CURRENT_BASELINE_THRESHOLDS["min_partial"])
        + abs(
            float(row["min_len_ratio"]) - CURRENT_BASELINE_THRESHOLDS["min_len_ratio"]
        )
        * 100.0
    )
    return weight_distance + threshold_distance


def _selection_key(row: dict[str, Any]) -> tuple[float, int, float, int, float, float]:
    return (
        _metric_float(row, "labeled_f1"),
        -int(row.get("labeled_false_positive") or 0),
        _metric_float(row, "labeled_recall"),
        -int(row.get("truncated_like") or 0),
        float(row.get("min_len_ratio") or 0.0),
        -_selection_distance(row),
    )


def _top_rows(
    rows: list[dict[str, Any]], limit: int = TOP_CONFIG_LIMIT
) -> list[dict[str, Any]]:
    return sorted(rows, key=_selection_key, reverse=True)[:limit]


def _baseline_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_id = current_baseline_profile().config_id
    for row in rows:
        if row["config_id"] == baseline_id:
            return row
    raise ValueError("Current baseline row was not found in sweep summary.")


def _select_train_config(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    baseline = _baseline_row(rows)
    baseline_precision = baseline.get("labeled_precision")
    if baseline_precision in (None, ""):
        return None
    precision_floor = float(baseline_precision) - 0.002
    eligible = [
        row
        for row in rows
        if row.get("labeled_precision") not in (None, "")
        and int(row.get("unlabeled_accepted") or 0) == 0
        and float(row["labeled_precision"]) >= precision_floor
    ]
    if not eligible:
        return None
    return max(eligible, key=_selection_key)


def _selection_blocked_by_unlabeled(
    rows: list[dict[str, Any]], *, limit: int = TOP_CONFIG_LIMIT
) -> bool:
    candidates = {_baseline_row(rows)["config_id"]: _baseline_row(rows)}
    for row in _top_rows(rows, limit=limit):
        candidates[str(row["config_id"])] = row
    return any(
        int(row.get("unlabeled_accepted") or 0) > 0 for row in candidates.values()
    )


def _find_matching_profile(
    profiles: list[SweepProfile], row: dict[str, Any]
) -> SweepProfile:
    for profile in profiles:
        if profile.config_id == row["config_id"]:
            return profile
    baseline = current_baseline_profile()
    if baseline.config_id == row["config_id"]:
        return baseline
    raise ValueError(f"No profile object found for config_id={row['config_id']}")


def _new_review_state() -> dict[str, Any]:
    return {
        "cases": {},
        "config_sets": {},
        "weight_sets": {},
        "kind_sets": {},
        "risk_sets": {},
        "gold_case_ids": {},
        "gold_candidate_ids": {},
    }


def _gold_state_key(paper_id: str, gold_index: int) -> str:
    return f"{paper_id}\t{gold_index}"


def _load_review_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _new_review_state()
    payload = json.loads(path.read_text(encoding="utf-8"))
    state = _new_review_state()
    state["cases"] = dict(payload.get("cases") or {})
    for key in (
        "config_sets",
        "weight_sets",
        "kind_sets",
        "risk_sets",
        "gold_case_ids",
    ):
        state[key] = {
            str(item_key): set(item_values or [])
            for item_key, item_values in dict(payload.get(key) or {}).items()
        }
    state["gold_candidate_ids"] = {
        str(item_key): {int(value) for value in (item_values or [])}
        for item_key, item_values in dict(
            payload.get("gold_candidate_ids") or {}
        ).items()
    }
    return state


def _save_review_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cases": state["cases"],
        "config_sets": {
            key: sorted(values) for key, values in state["config_sets"].items()
        },
        "weight_sets": {
            key: sorted(values) for key, values in state["weight_sets"].items()
        },
        "kind_sets": {
            key: sorted(values) for key, values in state["kind_sets"].items()
        },
        "risk_sets": {
            key: sorted(values) for key, values in state["risk_sets"].items()
        },
        "gold_case_ids": {
            key: sorted(values) for key, values in state["gold_case_ids"].items()
        },
        "gold_candidate_ids": {
            key: sorted(values) for key, values in state["gold_candidate_ids"].items()
        },
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def _update_review_state(state: dict[str, Any], rows: Iterable[dict[str, Any]]) -> None:
    cases: dict[str, dict[str, Any]] = state["cases"]
    config_sets: dict[str, set[str]] = state["config_sets"]
    weight_sets: dict[str, set[str]] = state["weight_sets"]
    kind_sets: dict[str, set[str]] = state["kind_sets"]
    risk_sets: dict[str, set[str]] = state["risk_sets"]
    gold_case_ids: dict[str, set[str]] = state["gold_case_ids"]
    gold_candidate_ids: dict[str, set[int]] = state["gold_candidate_ids"]

    for row in rows:
        case_id = str(row.get("case_id") or "")
        if not case_id:
            continue
        case = cases.setdefault(
            case_id,
            {
                "case_id": case_id,
                "paper_id": row.get("paper_id"),
                "gold_index": row.get("gold_index"),
                "candidate_global_index": row.get("candidate_global_index"),
                "gold_type": row.get("gold_type"),
                "gold_label": row.get("gold_label"),
                "gold_line_number": row.get("gold_line_number"),
                "candidate_type": row.get("candidate_type"),
                "candidate_part_file": row.get("candidate_part_file"),
                "candidate_part_number": row.get("candidate_part_number"),
                "candidate_index_in_part": row.get("candidate_index_in_part"),
                "gold_excerpt": row.get("gold_excerpt"),
                "candidate_excerpt": row.get("candidate_excerpt"),
                "max_composite": row.get("composite"),
                "max_token_set_ratio": row.get("token_set_ratio"),
                "max_partial_ratio": row.get("partial_ratio"),
                "max_token_ratio": row.get("token_ratio"),
                "max_token_recall": row.get("token_recall"),
                "max_token_precision": row.get("token_precision"),
                "min_len_ratio": row.get("len_ratio"),
                "example_config_id": row.get("config_id"),
                "example_weight_profile": _weight_profile_from_row(row),
                "example_token_set_weight": row.get("composite_token_set_weight"),
                "example_token_ratio_weight": row.get("composite_token_ratio_weight"),
                "example_partial_weight": row.get("composite_partial_weight"),
                "example_current_result": row.get("current_result"),
                "example_min_composite": row.get("min_composite"),
                "example_min_token_set": row.get("min_token_set"),
                "example_min_partial": row.get("min_partial"),
                "example_min_len_ratio_threshold": row.get("min_len_ratio"),
                "baseline_result": row.get("baseline_result"),
                "baseline_candidate_global_index": row.get(
                    "baseline_candidate_global_index"
                ),
            },
        )
        config_sets.setdefault(case_id, set()).add(str(row.get("config_id") or ""))
        weight_sets.setdefault(case_id, set()).add(_weight_profile_from_row(row))
        kind_sets.setdefault(case_id, set()).update(
            item for item in str(row.get("case_kind") or "").split(";") if item
        )
        risk_sets.setdefault(case_id, set()).update(
            item for item in str(row.get("risk_reasons") or "").split(";") if item
        )

        _max_into(case, "max_composite", row.get("composite"))
        _max_into(case, "max_token_set_ratio", row.get("token_set_ratio"))
        _max_into(case, "max_partial_ratio", row.get("partial_ratio"))
        _max_into(case, "max_token_ratio", row.get("token_ratio"))
        _max_into(case, "max_token_recall", row.get("token_recall"))
        _max_into(case, "max_token_precision", row.get("token_precision"))
        _min_into(case, "min_len_ratio", row.get("len_ratio"))
        gold_key = (
            str(row.get("paper_id") or ""),
            int(row.get("gold_index") or 0),
        )
        gold_key_text = _gold_state_key(*gold_key)
        gold_case_ids.setdefault(gold_key_text, set()).add(case_id)
        gold_candidate_ids.setdefault(gold_key_text, set()).add(
            int(row.get("candidate_global_index") or -1)
        )


def _finalize_review_state(state: dict[str, Any]) -> list[dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = state["cases"]
    config_sets: dict[str, set[str]] = state["config_sets"]
    weight_sets: dict[str, set[str]] = state["weight_sets"]
    kind_sets: dict[str, set[str]] = state["kind_sets"]
    risk_sets: dict[str, set[str]] = state["risk_sets"]
    gold_case_ids: dict[str, set[str]] = state["gold_case_ids"]
    gold_candidate_ids: dict[str, set[int]] = state["gold_candidate_ids"]

    for gold_key, candidate_ids in gold_candidate_ids.items():
        if len(candidate_ids) <= 1:
            continue
        for case_id in gold_case_ids.get(gold_key, set()):
            kind_sets.setdefault(case_id, set()).add("candidate_choice_conflict")
            risk_sets.setdefault(case_id, set()).add(
                "different_configs_choose_different_candidate"
            )

    for case_id, case in cases.items():
        case["surfaced_by_config_count"] = len(config_sets.get(case_id, set()))
        case["surfaced_by_weight_profiles"] = ";".join(
            sorted(weight_sets.get(case_id, set()))
        )
        case["surfaced_by_case_kinds"] = ";".join(sorted(kind_sets.get(case_id, set())))
        case["risk_reasons"] = ";".join(sorted(risk_sets.get(case_id, set())))

    return sorted(
        cases.values(),
        key=lambda row: (
            str(row.get("paper_id") or ""),
            int(row.get("gold_index") or 0),
            int(row.get("candidate_global_index") or -1),
        ),
    )


def _aggregate_review_queue(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    state = _new_review_state()
    _update_review_state(state, rows)
    return _finalize_review_state(state)


def _weight_profile_from_row(row: dict[str, Any]) -> str:
    if row.get("weight_profile"):
        return str(row["weight_profile"])
    if row.get("composite_token_set_weight") not in (None, ""):
        weights = CompositeWeights(
            float(row["composite_token_set_weight"]),
            float(row["composite_token_ratio_weight"]),
            float(row["composite_partial_weight"]),
        )
        return weights.id
    config_id = str(row.get("config_id") or "")
    return config_id.split("_mc", 1)[0] if "_mc" in config_id else config_id


def _max_into(row: dict[str, Any], key: str, value: Any) -> None:
    if value in (None, ""):
        return
    if row.get(key) in (None, "") or float(value) > float(row[key]):
        row[key] = value


def _min_into(row: dict[str, Any], key: str, value: Any) -> None:
    if value in (None, ""):
        return
    if row.get(key) in (None, "") or float(value) < float(row[key]):
        row[key] = value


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
                    field: row.get(field, "") for field in FULL_REVIEW_LABEL_FIELDS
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


def _label_stub_with_provenance(
    review_row: dict[str, Any],
    *,
    run_id: str,
    generated_at_utc: str,
) -> dict[str, Any]:
    row = {field: "" for field in FULL_REVIEW_LABEL_FIELDS}
    row.update(_label_stub(review_row))
    row.update(
        {
            "case_origin": "generated_weight_sweep",
            "generated_by_run_id": run_id,
            "generated_at_utc": generated_at_utc,
            "source_config_id": _first_present(
                review_row.get("example_config_id"), review_row.get("config_id")
            ),
            "source_weight_profile": _first_present(
                review_row.get("example_weight_profile"),
                _weight_profile_from_row(review_row),
            ),
            "source_token_set_weight": _first_present(
                review_row.get("example_token_set_weight"),
                review_row.get("composite_token_set_weight"),
            ),
            "source_token_ratio_weight": _first_present(
                review_row.get("example_token_ratio_weight"),
                review_row.get("composite_token_ratio_weight"),
            ),
            "source_partial_weight": _first_present(
                review_row.get("example_partial_weight"),
                review_row.get("composite_partial_weight"),
            ),
            "source_min_composite": _first_present(
                review_row.get("example_min_composite"),
                review_row.get("min_composite"),
            ),
            "source_min_token_set": _first_present(
                review_row.get("example_min_token_set"),
                review_row.get("min_token_set"),
            ),
            "source_min_partial": _first_present(
                review_row.get("example_min_partial"),
                review_row.get("min_partial"),
            ),
            "source_min_len_ratio": _first_present(
                review_row.get("example_min_len_ratio_threshold"),
                review_row.get("min_len_ratio"),
            ),
            "source_case_kinds": _first_present(
                review_row.get("surfaced_by_case_kinds"),
                review_row.get("case_kind"),
            ),
            "source_risk_reasons": review_row.get("risk_reasons"),
        }
    )
    return row


def _sync_labels(
    path: Path,
    review_rows: list[dict[str, Any]],
    seed_label_rows: dict[str, dict[str, Any]],
    *,
    run_id: str,
    generated_at_utc: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
            int(row.get("gold_index") or 0),
            int(row.get("candidate_global_index") or -1),
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(path, FULL_REVIEW_LABEL_FIELDS, ordered)
    unlabeled = [row for row in ordered if str(row.get("label") or "").strip() == ""]
    return ordered, unlabeled


def _write_summary_json(
    path: Path,
    *,
    run_id: str,
    split: str,
    rows: list[dict[str, Any]],
    review_rows: list[dict[str, Any]],
    label_rows: list[dict[str, Any]],
    unlabeled_rows: list[dict[str, Any]],
    selected_config: dict[str, Any] | None,
    dataset: dict[str, Any],
    outputs: dict[str, str],
) -> None:
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "split": split,
        "dataset": dataset,
        "grid": {
            "threshold_mode": dataset.get("threshold_mode"),
            "fixed_recommended_thresholds": dict(CURRENT_BASELINE_THRESHOLDS),
            "min_composite": list(DEFAULT_MIN_COMPOSITE_VALUES),
            "min_token_set": list(DEFAULT_MIN_TOKEN_SET_VALUES),
            "min_partial": list(DEFAULT_MIN_PARTIAL_VALUES),
            "min_len_ratio": list(DEFAULT_MIN_LEN_RATIO_VALUES),
            "weight_step": DEFAULT_WEIGHT_STEP,
            "min_weight": DEFAULT_MIN_WEIGHT,
        },
        "review_queue_cases": len(review_rows),
        "label_count": len(label_rows),
        "unlabeled_case_count": len(unlabeled_rows),
        "label_counts": dict(Counter(row.get("label") or "" for row in label_rows)),
        "selected_config": selected_config,
        "current_baseline": _baseline_row(rows) if rows else None,
        "top_configs": _top_rows(rows),
        "outputs": outputs,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_usable_papers(
    data_dir: Path,
    processed_dir: Path,
    model: str | None,
    *,
    limit: int | None = None,
) -> list[LoadedPaper]:
    papers: list[LoadedPaper] = []
    statement_files = sorted(
        find_all_statements_files(data_dir), key=lambda path: path.parent.name
    )
    for statements_path in statement_files:
        paper_id = statements_path.parent.name
        gold = load_gold_statements(statements_path)
        llm_output_dirs = find_llm_output_dirs(processed_dir, paper_id, model)
        candidates, parse_errors, output_files, parse_warnings = load_candidates(
            llm_output_dirs
        )
        if parse_errors:
            continue
        papers.append(
            LoadedPaper(
                paper_id=paper_id,
                gold=gold,
                candidates=candidates,
                output_files=output_files,
                skipped_candidates=len(parse_warnings),
            )
        )
        if limit is not None and len(papers) >= limit:
            break
    return papers


def _load_train_papers(
    *,
    data_root: Path,
    processed_root: Path,
    model: str | None,
    limit: int | None,
) -> list[LoadedPaper]:
    papers: list[LoadedPaper] = []
    remaining = limit
    for bucket in TRAIN_BUCKETS:
        bucket_limit = remaining if remaining is not None else None
        bucket_papers = _load_usable_papers(
            data_root / bucket,
            processed_root / bucket,
            model,
            limit=bucket_limit,
        )
        papers.extend(bucket_papers)
        if remaining is not None:
            remaining -= len(bucket_papers)
            if remaining <= 0:
                break
    return papers


def _metric_cells(row: dict[str, Any]) -> list[str]:
    return [
        str(row.get("weight_profile") or ""),
        str(row.get("config_id") or ""),
        _format_metric(row.get("labeled_precision")),
        _format_metric(row.get("labeled_recall")),
        _format_metric(row.get("labeled_f1")),
        str(row.get("labeled_true_positive") or 0),
        str(row.get("labeled_false_positive") or 0),
        str(row.get("labeled_false_negative") or 0),
        str(row.get("unlabeled_accepted") or 0),
        str(row.get("truncated_like") or 0),
    ]


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _write_report(
    *,
    path: Path,
    run_id: str,
    output_dir: Path,
    threshold_mode: str,
    profile_count: int,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    train_label_count: int,
    train_unlabeled_count: int,
    eval_label_count: int | None,
    eval_unlabeled_count: int | None,
    selected_train: dict[str, Any] | None,
) -> None:
    train_baseline = _baseline_row(train_rows)
    selected_train = selected_train or {}
    eval_baseline = _baseline_row(eval_rows) if eval_rows else {}
    selected_eval = {}
    if eval_rows and selected_train:
        selected_eval = next(
            (
                row
                for row in eval_rows
                if row.get("config_id") == selected_train.get("config_id")
            ),
            {},
        )

    metric_headers = [
        "Weights",
        "Config",
        "Precision",
        "Recall",
        "F1",
        "TP",
        "FP",
        "FN",
        "Unlabeled Accepted",
        "Truncated",
    ]
    metric_rows = [
        ["Baseline train", *_metric_cells(train_baseline)],
        ["Selected train", *_metric_cells(selected_train)] if selected_train else None,
        ["Baseline eval", *_metric_cells(eval_baseline)] if eval_baseline else None,
        ["Selected eval", *_metric_cells(selected_eval)] if selected_eval else None,
    ]
    metric_rows = [row for row in metric_rows if row is not None]

    decision = (
        "Evaluation artifacts are present, but this report does not update production defaults."
        if eval_rows
        else "Evaluation is blocked until the training review labels needed for selection are complete."
    )

    if threshold_mode == "fixed-recommended":
        threshold_description = (
            "`fixed-recommended`: only `mc84_ts72_mp75_lr0p5` is crossed with "
            "the weight simplex."
        )
    else:
        threshold_description = (
            "`full-grid`: the legacy threshold grid is crossed with the weight simplex."
        )

    text = f"""# Statement Composite Weight Sweep

## Purpose

This run optimizes the statement verifier composite score weights. By default it fixes the fuzzy thresholds at the prior recommended config and searches the weight simplex, avoiding the large threshold x weight grid.

## Splits And Grid

- Run id: `{run_id}`
- Training split: papers `1-300`, from `{", ".join(TRAIN_BUCKETS)}`.
- Evaluation split: first `{EVAL_PAPER_LIMIT}` usable papers from `data/{EVAL_BUCKET}` by sorted paper id order.
- Matcher policy: `model={DEFAULT_MODEL}`, `lookahead=120`, `selection=earliest_acceptable`, `accept_covered=true`, `reorder_recovery=true`.
- Threshold mode: {threshold_description}
- Fixed recommended thresholds: `min_composite=84`, `min_token_set=72`, `min_partial=75`, `min_len_ratio=0.50`.
- Weight grid: `token_set_weight + token_ratio_weight + partial_weight = 1.0`, each weight `>= 0.05`, step `0.05`.
- Training profile count: `{profile_count}`.

## Review Queue

The review queue is unified across all weight profiles and threshold configs. It is deduplicated by `paper_id`, `gold_index`, and `candidate_global_index`, and carries provenance columns for config count, weight profiles, case kinds, peak similarity scores, and an example config/result.

Existing labels from the three prior fuzzy sweeps were seeded into `train_review_labels.csv`; new cases are added with blank label metadata. Training labels currently include `{train_label_count}` rows, with `{train_unlabeled_count}` blank rows requiring review. Evaluation labels currently include `{eval_label_count if eval_label_count is not None else 0}` rows, with `{eval_unlabeled_count if eval_unlabeled_count is not None else 0}` blank rows.

## Results

{_markdown_table(["Scenario", *metric_headers], metric_rows)}

## Selected Config

`{selected_train.get("config_id", "selection_pending") if selected_train else "selection_pending"}`

Selection uses the requested precision floor against the current baseline, then maximizes labeled F1 and applies the tie-breakers in order: fewer false positives, higher recall, fewer `truncated_like`, higher `min_len_ratio`, and closeness to the current formula/config.

## Production Default Decision

{decision}

Machine-readable artifacts were written to `{output_dir}`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Statement verifier composite-weight sweep."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_OUTPUT_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPORTS_ROOT / "statement_verifier" / "full_grid_sweep",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPORTS_ROOT / "statement_full_grid_sweep.md",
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
    parser.add_argument("--lookahead", type=int, default=DEFAULT_LOOKAHEAD)
    parser.add_argument(
        "--selection",
        choices=["earliest_acceptable", "best_composite"],
        default=DEFAULT_SELECTION,
    )
    parser.add_argument(
        "--threshold-mode",
        choices=["fixed-recommended", "full-grid"],
        default=DEFAULT_THRESHOLD_MODE,
        help=(
            "fixed-recommended sweeps weights only at mc84_ts72_mp75_lr0p5; "
            "full-grid runs the legacy threshold x weight grid."
        ),
    )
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
    parser.add_argument("--weight-step", type=float, default=DEFAULT_WEIGHT_STEP)
    parser.add_argument("--min-weight", type=float, default=DEFAULT_MIN_WEIGHT)
    parser.add_argument("--max-profiles", type=int, default=None)
    parser.add_argument("--limit-train-papers", type=int, default=None)
    parser.add_argument("--limit-eval-papers", type=int, default=EVAL_PAPER_LIMIT)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--allow-large-grid",
        action="store_true",
        help="Allow profile counts above the safety limit, such as the legacy full grid.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=250,
        help="Print and persist progress every N completed profiles.",
    )
    parser.add_argument(
        "--reset-intermediate",
        action="store_true",
        help="Delete resumable intermediate files for this run id before starting.",
    )
    parser.add_argument(
        "--include-diagnostics", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    run_id = args.run_id or _utc_run_id()
    generated_at_utc = datetime.now(timezone.utc).isoformat()
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir = output_dir / "intermediate"
    train_results_path = intermediate_dir / "train_profile_results.jsonl"
    train_review_state_path = intermediate_dir / "train_review_state.json"
    train_progress_path = intermediate_dir / "train_progress.json"
    eval_results_path = intermediate_dir / "eval_profile_results.jsonl"
    eval_review_state_path = intermediate_dir / "eval_review_state.json"
    eval_progress_path = intermediate_dir / "eval_progress.json"

    if args.reset_intermediate:
        for path in (
            train_results_path,
            train_review_state_path,
            train_progress_path,
            eval_results_path,
            eval_review_state_path,
            eval_progress_path,
        ):
            path.unlink(missing_ok=True)

    model = args.model.strip() or None
    train_label_paths = (
        list(args.train_label_path)
        if args.train_label_path
        else list(DEFAULT_TRAIN_LABEL_PATHS)
    )
    seed_train_label_rows = _read_label_rows(train_label_paths, seed_origin=True)
    train_label_records = {}
    for label_path in train_label_paths:
        train_label_records.update(load_label_records(label_path))
    existing_train_labels = load_label_records(output_dir / "train_review_labels.csv")
    train_label_records.update(existing_train_labels)

    train_papers = _load_train_papers(
        data_root=args.data_root,
        processed_root=args.processed_root,
        model=model,
        limit=args.limit_train_papers,
    )
    weights = iter_simplex_weights(step=args.weight_step, min_weight=args.min_weight)
    profiles = iter_threshold_mode_profiles(
        threshold_mode=args.threshold_mode,
        min_composite_values=_parse_float_values(args.min_composite_values),
        min_token_set_values=_parse_float_values(args.min_token_set_values),
        min_partial_values=_parse_float_values(args.min_partial_values),
        min_len_ratio_values=_parse_float_values(args.min_len_ratio_values),
        weights=weights,
        lookahead=args.lookahead,
        selection=args.selection,
        max_profiles=args.max_profiles,
    )
    validate_profile_count(
        len(profiles),
        allow_large_grid=args.allow_large_grid,
    )
    baseline = current_baseline_profile(
        lookahead=args.lookahead, selection=args.selection
    )

    train_rows = _evaluate_profiles_incremental(
        split="train",
        papers=train_papers,
        labels=train_label_records,
        profiles=profiles,
        baseline_profile=baseline,
        workers=args.workers,
        include_diagnostics=args.include_diagnostics,
        results_path=train_results_path,
        review_state_path=train_review_state_path,
        progress_path=train_progress_path,
        progress_interval=args.progress_interval,
    )
    selection_blocked = _selection_blocked_by_unlabeled(train_rows)
    selected_train = None if selection_blocked else _select_train_config(train_rows)
    for row in train_rows:
        row["is_recommended"] = bool(
            selected_train and row["config_id"] == selected_train["config_id"]
        )
    train_review_rows = _finalize_review_state(
        _load_review_state(train_review_state_path)
    )
    train_label_rows, train_unlabeled_rows = _sync_labels(
        output_dir / "train_review_labels.csv",
        train_review_rows,
        seed_train_label_rows,
        run_id=run_id,
        generated_at_utc=generated_at_utc,
    )

    _write_csv(output_dir / "train_sweep_summary.csv", FULL_SUMMARY_FIELDS, train_rows)
    _write_csv(
        output_dir / "train_review_queue.csv", REVIEW_QUEUE_FIELDS, train_review_rows
    )
    _write_csv(
        output_dir / "train_unlabeled_cases.csv",
        FULL_REVIEW_LABEL_FIELDS,
        train_unlabeled_rows,
    )
    train_outputs = {
        "train_sweep_summary_csv": str(output_dir / "train_sweep_summary.csv"),
        "train_review_queue_csv": str(output_dir / "train_review_queue.csv"),
        "train_review_labels_csv": str(output_dir / "train_review_labels.csv"),
        "train_unlabeled_cases_csv": str(output_dir / "train_unlabeled_cases.csv"),
        "train_profile_results_jsonl": str(train_results_path),
        "train_progress_json": str(train_progress_path),
    }
    _write_summary_json(
        output_dir / "train_sweep_summary.json",
        run_id=run_id,
        split="train",
        rows=train_rows,
        review_rows=train_review_rows,
        label_rows=train_label_rows,
        unlabeled_rows=train_unlabeled_rows,
        selected_config=selected_train,
        dataset={
            "buckets": TRAIN_BUCKETS,
            "paper_count": len(train_papers),
            "model": model,
            "profile_count": len(profiles),
            "weight_profile_count": len(weights),
            "threshold_mode": args.threshold_mode,
        },
        outputs=train_outputs,
    )

    eval_rows: list[dict[str, Any]] | None = None
    eval_label_rows: list[dict[str, Any]] | None = None
    eval_unlabeled_rows: list[dict[str, Any]] | None = None
    eval_review_rows: list[dict[str, Any]] | None = None
    if selected_train and not args.skip_eval:
        top_train_profiles = [
            _find_matching_profile([baseline, *profiles], row)
            for row in _top_rows(train_rows, limit=TOP_CONFIG_LIMIT)
        ]
        selected_profile = _find_matching_profile([baseline, *profiles], selected_train)
        eval_profiles_by_id = {
            baseline.config_id: baseline,
            selected_profile.config_id: selected_profile,
        }
        for profile in top_train_profiles:
            eval_profiles_by_id[profile.config_id] = profile

        eval_label_paths = list(args.eval_label_path) if args.eval_label_path else []
        eval_seed_labels = _read_label_rows(eval_label_paths, seed_origin=True)
        eval_seed_labels.update(
            _read_label_rows([output_dir / "eval_review_labels.csv"])
        )
        eval_label_records = {}
        for label_path in eval_label_paths:
            eval_label_records.update(load_label_records(label_path))
        eval_label_records.update(
            load_label_records(output_dir / "eval_review_labels.csv")
        )
        eval_papers = _load_usable_papers(
            args.data_root / EVAL_BUCKET,
            args.processed_root / EVAL_BUCKET,
            model,
            limit=args.limit_eval_papers,
        )
        eval_rows = _evaluate_profiles_incremental(
            split="eval",
            papers=eval_papers,
            labels=eval_label_records,
            profiles=list(eval_profiles_by_id.values()),
            baseline_profile=baseline,
            workers=args.workers,
            include_diagnostics=args.include_diagnostics,
            results_path=eval_results_path,
            review_state_path=eval_review_state_path,
            progress_path=eval_progress_path,
            progress_interval=args.progress_interval,
        )
        eval_review_rows = _finalize_review_state(
            _load_review_state(eval_review_state_path)
        )
        eval_label_rows, eval_unlabeled_rows = _sync_labels(
            output_dir / "eval_review_labels.csv",
            eval_review_rows,
            eval_seed_labels,
            run_id=run_id,
            generated_at_utc=generated_at_utc,
        )
        _write_csv(
            output_dir / "eval_sweep_summary.csv", FULL_SUMMARY_FIELDS, eval_rows
        )
        _write_csv(
            output_dir / "eval_review_queue.csv", REVIEW_QUEUE_FIELDS, eval_review_rows
        )
        _write_csv(
            output_dir / "eval_unlabeled_cases.csv",
            FULL_REVIEW_LABEL_FIELDS,
            eval_unlabeled_rows,
        )
        eval_outputs = {
            "eval_sweep_summary_csv": str(output_dir / "eval_sweep_summary.csv"),
            "eval_review_queue_csv": str(output_dir / "eval_review_queue.csv"),
            "eval_review_labels_csv": str(output_dir / "eval_review_labels.csv"),
            "eval_unlabeled_cases_csv": str(output_dir / "eval_unlabeled_cases.csv"),
            "eval_profile_results_jsonl": str(eval_results_path),
            "eval_progress_json": str(eval_progress_path),
        }
        _write_summary_json(
            output_dir / "eval_sweep_summary.json",
            run_id=run_id,
            split="eval",
            rows=eval_rows,
            review_rows=eval_review_rows,
            label_rows=eval_label_rows,
            unlabeled_rows=eval_unlabeled_rows,
            selected_config=selected_train,
            dataset={
                "bucket": EVAL_BUCKET,
                "paper_count": len(eval_papers),
                "model": model,
                "evaluated_configs": list(eval_profiles_by_id),
                "threshold_mode": args.threshold_mode,
            },
            outputs=eval_outputs,
        )

    _write_report(
        path=args.report_path,
        run_id=run_id,
        output_dir=output_dir,
        threshold_mode=args.threshold_mode,
        profile_count=len(profiles),
        train_rows=train_rows,
        eval_rows=eval_rows,
        train_label_count=len(train_label_rows),
        train_unlabeled_count=len(train_unlabeled_rows),
        eval_label_count=len(eval_label_rows) if eval_label_rows is not None else None,
        eval_unlabeled_count=len(eval_unlabeled_rows)
        if eval_unlabeled_rows is not None
        else None,
        selected_train=selected_train,
    )

    return {
        "run_id": run_id,
        "output_dir": str(output_dir),
        "train_papers": len(train_papers),
        "profile_count": len(profiles),
        "weight_profile_count": len(weights),
        "selected_config_id": selected_train["config_id"] if selected_train else None,
        "train_unlabeled_count": len(train_unlabeled_rows),
        "selection_blocked_by_unlabeled": selection_blocked,
        "eval_unlabeled_count": len(eval_unlabeled_rows)
        if eval_unlabeled_rows is not None
        else None,
        "outputs": {
            **train_outputs,
            "report": str(args.report_path),
        },
    }


def main() -> int:
    args = build_parser().parse_args()
    payload = run(args)
    print(
        f"Evaluated {payload['profile_count']} train profile(s) over "
        f"{payload['train_papers']} paper(s)."
    )
    print(f"Weight profiles: {payload['weight_profile_count']}")
    if payload["selected_config_id"]:
        print(f"Selected training config: {payload['selected_config_id']}")
    elif payload["selection_blocked_by_unlabeled"]:
        print(
            "Selected training config: blocked by unlabeled accepted top-config cases"
        )
    else:
        print("Selected training config: pending review label completion")
    print(f"Blank training labels: {payload['train_unlabeled_count']}")
    if payload["eval_unlabeled_count"] is not None:
        print(f"Blank evaluation labels: {payload['eval_unlabeled_count']}")
    print(f"Wrote output directory: {payload['output_dir']}")
    print(f"Wrote report: {payload['outputs']['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
