"""Sweep statement verifier fuzzy thresholds against gold statement sets.

Gold statements come from TeX-derived ``statements.json`` files; candidates come
from model output part files. The generated review queues preserve stable case
IDs so human labels can be reused across threshold runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from project_paths import DATA_ROOT, PROCESSED_OUTPUT_ROOT, REPORTS_ROOT

from ..llm_artifacts.model_paths import find_llm_output_dir, sanitize_model_name
from .statement_verifier.io import (
    find_all_statements_files,
    load_candidates,
    load_gold_statements,
)
from .statement_verifier.policy_eval import LoadedPaper
from .statement_verifier.report import (
    compute_verification_statuses,
    summarize_matches,
)
from doc_processing.matching.scoring import CompositeWeights
from .statement_verifier.scoring import score_candidate
from .statement_verifier.match import compare_paper
from .statement_verifier.types import (
    CandidateReport,
    MatchResult,
    ParseabilityError,
    ThresholdConfig,
)

DEFAULT_MIN_COMPOSITE_VALUES = (72.0, 75.0, 78.0, 81.0, 84.0)
DEFAULT_MIN_TOKEN_SET_VALUES = (64.0, 68.0, 72.0, 76.0, 80.0)
DEFAULT_MIN_PARTIAL_VALUES = (75.0, 80.0, 86.0, 90.0)
DEFAULT_MIN_LEN_RATIO_VALUES = (0.50, 0.55, 0.60, 0.65, 0.70)

BASELINE_MIN_COMPOSITE = 78.0
BASELINE_MIN_TOKEN_SET = 72.0
BASELINE_MIN_PARTIAL = 75.0
BASELINE_MIN_LEN_RATIO = 0.60

FALSE_NEGATIVE_RESULTS = {"missing", "truncated_like", "type_mismatch"}
ACCEPTED_RESULTS = {"matched", "covered"}
MEANINGFUL_COMPOSITE_MIN = 60.0
MEANINGFUL_TOKEN_RECALL_MIN = 0.45
LOW_TOKEN_RECALL_PRECISION_MIN = 0.70
LEN_RATIO_LOW = 0.60
LEN_RATIO_HIGH = 1.80

VALID_REVIEW_LABELS = {
    "correct_match",
    "should_match_different_candidate",
    "should_be_missing",
    "bad_gold",
    "bad_candidate",
    "uncertain",
}

_WORKER_PAPERS: list["LoadedPaper"] = []
_WORKER_LABELS: dict[str, "LabelRecord"] = {}
_WORKER_INCLUDE_DIAGNOSTICS = True
_WORKER_BASELINE_MATCHES: dict[tuple[str, int], dict[str, Any]] = {}

SUMMARY_FIELDS = [
    "config_id",
    "min_composite",
    "min_token_set",
    "min_partial",
    "min_len_ratio",
    "lookahead",
    "selection",
    "accept_covered",
    "reorder_recovery",
    "papers_total",
    "pass",
    "fail",
    "gold_total",
    "matched_exact",
    "matched_covered",
    "matched_total",
    "matched_full",
    "missing",
    "truncated_like",
    "type_mismatch_only",
    "unmatched_total",
    "output_total",
    "output_files",
    "parse_errors",
    "skipped_candidates",
    "delta_matched_total",
    "delta_missing",
    "delta_truncated_like",
    "delta_type_mismatch_only",
    "labeled_true_positive",
    "labeled_false_positive",
    "labeled_false_negative",
    "labeled_precision",
    "labeled_recall",
    "labeled_f1",
    "is_recommended",
]

REVIEW_QUEUE_FIELDS = [
    "case_id",
    "case_kind",
    "risk_reasons",
    "config_id",
    "min_composite",
    "min_token_set",
    "min_partial",
    "min_len_ratio",
    "paper_id",
    "gold_index",
    "gold_type",
    "gold_label",
    "gold_line_number",
    "candidate_global_index",
    "candidate_type",
    "candidate_part_file",
    "candidate_part_number",
    "candidate_index_in_part",
    "current_result",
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

REVIEW_LABEL_FIELDS = [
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
]


@dataclass(frozen=True, slots=True)
class SweepProfile:
    """Statement verifier thresholds and policy flags for one sweep run."""

    min_composite: float
    min_token_set: float
    min_partial: float
    min_len_ratio: float
    lookahead: int = 120
    selection: str = "earliest_acceptable"
    accept_covered: bool = True
    reorder_recovery: bool = True
    composite_weights: CompositeWeights | None = None

    @property
    def config_id(self) -> str:
        threshold_id = (
            f"mc{_format_number(self.min_composite)}"
            f"_ts{_format_number(self.min_token_set)}"
            f"_mp{_format_number(self.min_partial)}"
            f"_lr{_format_number(self.min_len_ratio)}"
        )
        if self.composite_weights is None:
            return threshold_id
        return f"{self.composite_weights.id}_{threshold_id}"

    def thresholds(self) -> ThresholdConfig:
        return ThresholdConfig.from_preset(
            "balanced",
            min_composite=self.min_composite,
            min_token_set=self.min_token_set,
            min_partial=self.min_partial,
            min_len_ratio=self.min_len_ratio,
        )

    def to_config_dict(self) -> dict[str, Any]:
        config = {
            "config_id": self.config_id,
            "min_composite": self.min_composite,
            "min_token_set": self.min_token_set,
            "min_partial": self.min_partial,
            "min_len_ratio": self.min_len_ratio,
            "lookahead": self.lookahead,
            "selection": self.selection,
            "accept_covered": self.accept_covered,
            "reorder_recovery": self.reorder_recovery,
        }
        if self.composite_weights is not None:
            config.update(
                {
                    "composite_token_set_weight": self.composite_weights.token_set,
                    "composite_token_ratio_weight": self.composite_weights.token_ratio,
                    "composite_partial_weight": self.composite_weights.partial,
                }
            )
        return config


@dataclass(frozen=True, slots=True)
class LabelRecord:
    """Human review label keyed by a stable gold/candidate case id."""

    case_id: str
    paper_id: str
    gold_index: int
    candidate_global_index: int
    label: str


@dataclass(frozen=True, slots=True)
class LabeledMetrics:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None

    def to_summary_fields(self) -> dict[str, int | float | None]:
        return {
            "labeled_true_positive": self.true_positive,
            "labeled_false_positive": self.false_positive,
            "labeled_false_negative": self.false_negative,
            "labeled_precision": self.precision,
            "labeled_recall": self.recall,
            "labeled_f1": self.f1,
        }


def _format_number(value: float) -> str:
    text = f"{value:g}"
    return text.replace(".", "p")


def build_case_id(paper_id: str, gold_index: int, candidate_global_index: int) -> str:
    raw = f"statement_fuzzy|{paper_id}|{gold_index}|{candidate_global_index}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def baseline_profile(
    *, lookahead: int = 120, selection: str = "earliest_acceptable"
) -> SweepProfile:
    return SweepProfile(
        min_composite=BASELINE_MIN_COMPOSITE,
        min_token_set=BASELINE_MIN_TOKEN_SET,
        min_partial=BASELINE_MIN_PARTIAL,
        min_len_ratio=BASELINE_MIN_LEN_RATIO,
        lookahead=lookahead,
        selection=selection,
    )


def find_llm_output_dirs(
    processed_dir: Path, paper_id: str, model: str | None
) -> list[Path]:
    llm_output_dir = find_llm_output_dir(processed_dir, paper_id)
    if llm_output_dir is None:
        return []

    model_dir_name = sanitize_model_name(model) if model else None
    if model_dir_name is None:
        return [llm_output_dir]

    model_dir = llm_output_dir / model_dir_name
    return [model_dir] if model_dir.is_dir() else []


def load_sweep_papers(
    data_dir: Path, processed_dir: Path, model: str | None
) -> list[LoadedPaper]:
    """Load gold/candidate pairs, skipping papers with candidate parse errors."""

    papers: list[LoadedPaper] = []
    all_parse_errors: list[dict[str, str]] = []

    for statements_path in find_all_statements_files(data_dir):
        paper_id = statements_path.parent.name
        gold = load_gold_statements(statements_path)
        llm_output_dirs = find_llm_output_dirs(processed_dir, paper_id, model)
        candidates, parse_errors, output_files, parse_warnings = load_candidates(
            llm_output_dirs
        )

        if parse_errors:
            all_parse_errors.extend(issue.to_dict() for issue in parse_errors)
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

    if all_parse_errors:
        raise ParseabilityError(all_parse_errors)

    return papers


def iter_sweep_profiles(
    min_composite_values: Iterable[float] = DEFAULT_MIN_COMPOSITE_VALUES,
    min_token_set_values: Iterable[float] = DEFAULT_MIN_TOKEN_SET_VALUES,
    min_partial_values: Iterable[float] = DEFAULT_MIN_PARTIAL_VALUES,
    min_len_ratio_values: Iterable[float] = DEFAULT_MIN_LEN_RATIO_VALUES,
    *,
    lookahead: int = 120,
    selection: str = "earliest_acceptable",
    max_profiles: int | None = None,
) -> list[SweepProfile]:
    profiles: list[SweepProfile] = []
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
                        )
                    )
                    if max_profiles is not None and len(profiles) >= max_profiles:
                        return profiles
    return profiles


def _candidate_is_meaningful(candidate: CandidateReport | None) -> bool:
    if candidate is None:
        return False
    metrics = candidate.metrics
    return (
        float(metrics.get("composite", 0.0)) >= MEANINGFUL_COMPOSITE_MIN
        or float(metrics.get("token_recall", 0.0)) >= MEANINGFUL_TOKEN_RECALL_MIN
    )


def _candidate_metric_fields(candidate: CandidateReport) -> dict[str, Any]:
    return {
        "candidate_global_index": candidate.global_index,
        "candidate_type": candidate.type,
        "candidate_part_file": candidate.part_file,
        "candidate_part_number": candidate.part_number,
        "candidate_index_in_part": candidate.index_in_part,
        "token_set_ratio": candidate.metrics.get("token_set_ratio"),
        "token_ratio": candidate.metrics.get("token_ratio"),
        "partial_ratio": candidate.metrics.get("partial_ratio"),
        "composite": candidate.metrics.get("composite"),
        "len_ratio": candidate.metrics.get("len_ratio"),
        "token_recall": candidate.metrics.get("token_recall"),
        "token_precision": candidate.metrics.get("token_precision"),
        "candidate_excerpt": candidate.excerpt,
    }


def _baseline_lookup(
    matches_by_paper: dict[str, list[MatchResult]],
) -> dict[tuple[str, int], dict[str, Any]]:
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for paper_id, matches in matches_by_paper.items():
        for match in matches:
            candidate = match.best_same_type_candidate
            accepted = match.result in ACCEPTED_RESULTS and candidate is not None
            lookup[(paper_id, match.gold_index)] = {
                "result": match.result,
                "candidate_global_index": candidate.global_index
                if accepted and candidate
                else None,
                "case_id": build_case_id(
                    paper_id, match.gold_index, candidate.global_index
                )
                if accepted and candidate
                else None,
            }
    return lookup


def _nearby_conflict_reason(
    paper: LoadedPaper,
    match: MatchResult,
    candidate_report: CandidateReport,
    composite_weights: CompositeWeights | None,
) -> str | None:
    if candidate_report.global_index < 0 or candidate_report.global_index >= len(
        paper.candidates
    ):
        return None
    candidate = paper.candidates[candidate_report.global_index]
    current_score = float(candidate_report.metrics.get("composite", 0.0))
    current_position = match.gold_index - 1
    start = max(0, current_position - 3)
    end = min(len(paper.gold), current_position + 4)

    for position in range(start, end):
        other_gold = paper.gold[position]
        if (
            other_gold.index == match.gold_index
            or other_gold.statement_type != candidate.statement_type
        ):
            continue
        scores = (
            score_candidate(other_gold, candidate)
            if composite_weights is None
            else score_candidate(
                other_gold, candidate, composite_weights=composite_weights
            )
        )
        if (
            scores.composite >= max(78.0, current_score - 5.0)
            or scores.token_recall >= 0.70
        ):
            return f"nearby_gold_conflict:{other_gold.index}"
    return None


def _false_positive_reasons(
    paper: LoadedPaper,
    profile: SweepProfile,
    match: MatchResult,
    baseline_entry: dict[str, Any] | None,
) -> list[str]:
    candidate = match.best_same_type_candidate
    if candidate is None:
        return []

    reasons: list[str] = []
    if baseline_entry is None or baseline_entry.get("case_id") != build_case_id(
        paper.paper_id,
        match.gold_index,
        candidate.global_index,
    ):
        if (
            profile.config_id
            != baseline_profile(
                lookahead=profile.lookahead, selection=profile.selection
            ).config_id
        ):
            reasons.append("accepted_only_by_lenient_or_changed_from_baseline")

    len_ratio = float(candidate.metrics.get("len_ratio", 0.0))
    if len_ratio < LEN_RATIO_LOW or len_ratio > LEN_RATIO_HIGH:
        reasons.append("length_ratio_outside_review_band")

    token_recall = float(candidate.metrics.get("token_recall", 0.0))
    token_precision = float(candidate.metrics.get("token_precision", 0.0))
    if (
        token_recall < LOW_TOKEN_RECALL_PRECISION_MIN
        or token_precision < LOW_TOKEN_RECALL_PRECISION_MIN
    ):
        reasons.append("low_token_recall_or_precision")

    conflict_reason = _nearby_conflict_reason(
        paper, match, candidate, profile.composite_weights
    )
    if conflict_reason is not None:
        reasons.append(conflict_reason)

    return reasons


def _review_row(
    *,
    paper_id: str,
    match: MatchResult,
    candidate: CandidateReport,
    profile: SweepProfile,
    case_kind: str,
    risk_reasons: list[str],
    baseline_entry: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "case_id": build_case_id(paper_id, match.gold_index, candidate.global_index),
        "case_kind": case_kind,
        "risk_reasons": ";".join(risk_reasons),
        **profile.to_config_dict(),
        "paper_id": paper_id,
        "gold_index": match.gold_index,
        "gold_type": match.gold_type,
        "gold_label": match.gold_label,
        "gold_line_number": match.gold_line_number,
        **_candidate_metric_fields(candidate),
        "current_result": match.result,
        "baseline_result": baseline_entry.get("result") if baseline_entry else None,
        "baseline_candidate_global_index": baseline_entry.get("candidate_global_index")
        if baseline_entry
        else None,
        "gold_excerpt": match.gold_excerpt,
    }


def _collect_review_rows(
    paper: LoadedPaper,
    matches: list[MatchResult],
    profile: SweepProfile,
    baseline_matches: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in matches:
        baseline_entry = baseline_matches.get((paper.paper_id, match.gold_index))
        if match.result in FALSE_NEGATIVE_RESULTS:
            candidates = [
                ("same_type_candidate", match.best_same_type_candidate),
                ("cross_type_candidate", match.best_cross_type_candidate),
            ]
            for reason, candidate in candidates:
                if candidate is not None and _candidate_is_meaningful(candidate):
                    rows.append(
                        _review_row(
                            paper_id=paper.paper_id,
                            match=match,
                            candidate=candidate,
                            profile=profile,
                            case_kind="false_negative",
                            risk_reasons=[reason],
                            baseline_entry=baseline_entry,
                        )
                    )
            continue

        if (
            match.result in ACCEPTED_RESULTS
            and match.best_same_type_candidate is not None
        ):
            reasons = _false_positive_reasons(paper, profile, match, baseline_entry)
            if reasons:
                rows.append(
                    _review_row(
                        paper_id=paper.paper_id,
                        match=match,
                        candidate=match.best_same_type_candidate,
                        profile=profile,
                        case_kind="false_positive",
                        risk_reasons=reasons,
                        baseline_entry=baseline_entry,
                    )
                )

    return rows


def _accepted_case_ids(matches_by_paper: dict[str, list[MatchResult]]) -> set[str]:
    case_ids: set[str] = set()
    for paper_id, matches in matches_by_paper.items():
        for match in matches:
            candidate = match.best_same_type_candidate
            if match.result in ACCEPTED_RESULTS and candidate is not None:
                case_ids.add(
                    build_case_id(paper_id, match.gold_index, candidate.global_index)
                )
    return case_ids


def load_label_records(path: Path | None) -> dict[str, LabelRecord]:
    if path is None or not path.exists():
        return {}

    records: dict[str, LabelRecord] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            case_id = str(row.get("case_id") or "").strip()
            label = str(row.get("label") or "").strip()
            if not case_id or label not in VALID_REVIEW_LABELS:
                continue
            try:
                gold_index = int(row.get("gold_index") or 0)
                candidate_global_index = int(row.get("candidate_global_index") or -1)
            except ValueError:
                continue
            records[case_id] = LabelRecord(
                case_id=case_id,
                paper_id=str(row.get("paper_id") or "").strip(),
                gold_index=gold_index,
                candidate_global_index=candidate_global_index,
                label=label,
            )
    return records


def compute_labeled_metrics(
    labels: dict[str, LabelRecord],
    accepted_case_ids: set[str],
) -> LabeledMetrics:
    if not labels:
        return LabeledMetrics()

    positive_gold: set[tuple[str, int]] = set()
    correct_case_by_gold: dict[tuple[str, int], set[str]] = defaultdict(set)
    for record in labels.values():
        gold_key = (record.paper_id, record.gold_index)
        if record.label == "correct_match":
            positive_gold.add(gold_key)
            correct_case_by_gold[gold_key].add(record.case_id)
        elif record.label == "should_match_different_candidate":
            positive_gold.add(gold_key)

    true_positive = 0
    false_positive = 0
    for case_id in accepted_case_ids:
        record = labels.get(case_id)
        if record is None:
            continue
        if record.label == "correct_match":
            true_positive += 1
        elif record.label in {
            "should_match_different_candidate",
            "should_be_missing",
            "bad_candidate",
        }:
            false_positive += 1

    false_negative = 0
    for gold_key in positive_gold:
        correct_cases = correct_case_by_gold.get(gold_key, set())
        if not correct_cases or accepted_case_ids.isdisjoint(correct_cases):
            false_negative += 1

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else None
    recall = true_positive / recall_denominator if recall_denominator else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None

    return LabeledMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=round(precision, 6) if precision is not None else None,
        recall=round(recall, 6) if recall is not None else None,
        f1=round(f1, 6) if f1 is not None else None,
    )


def _summary_row(
    profile: SweepProfile,
    matches_by_paper: dict[str, list[MatchResult]],
    papers_by_id: dict[str, LoadedPaper],
    labels: dict[str, LabelRecord],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pass_count = 0
    fail_count = 0
    totals = Counter()
    review_rows: list[dict[str, Any]] = []

    for paper_id, matches in matches_by_paper.items():
        paper = papers_by_id[paper_id]
        summary = summarize_matches(
            matches,
            output_total=len(paper.candidates),
            output_files=paper.output_files,
            parse_errors=0,
            skipped_candidates=paper.skipped_candidates,
        )
        status, _ = compute_verification_statuses(
            summary, accept_covered=profile.accept_covered
        )
        if status == "pass":
            pass_count += 1
        else:
            fail_count += 1
        totals.update(summary.to_dict())

    labeled_metrics = compute_labeled_metrics(
        labels, _accepted_case_ids(matches_by_paper)
    )
    row = {
        **profile.to_config_dict(),
        "papers_total": len(matches_by_paper),
        "pass": pass_count,
        "fail": fail_count,
        **dict(totals),
        **labeled_metrics.to_summary_fields(),
        "is_recommended": False,
    }
    return row, review_rows


def evaluate_profile(
    papers: list[LoadedPaper],
    profile: SweepProfile,
    labels: dict[str, LabelRecord],
    *,
    include_diagnostics: bool,
    baseline_matches: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[MatchResult]]]:
    papers_by_id = {paper.paper_id: paper for paper in papers}
    matches_by_paper: dict[str, list[MatchResult]] = {}
    review_rows: list[dict[str, Any]] = []
    thresholds = profile.thresholds()
    baseline_matches = baseline_matches or {}

    for paper in papers:
        matches = compare_paper(
            paper.gold,
            paper.candidates,
            thresholds,
            profile.lookahead,
            selection=profile.selection,
            reorder_recovery_enabled=profile.reorder_recovery,
            accept_covered=profile.accept_covered,
            include_diagnostics=include_diagnostics,
            composite_weights=profile.composite_weights,
        )
        matches_by_paper[paper.paper_id] = matches
        review_rows.extend(
            _collect_review_rows(paper, matches, profile, baseline_matches)
        )

    row, _ = _summary_row(profile, matches_by_paper, papers_by_id, labels)
    return row, review_rows, matches_by_paper


def _init_profile_worker(
    papers: list[LoadedPaper],
    labels: dict[str, LabelRecord],
    include_diagnostics: bool,
    baseline_matches: dict[tuple[str, int], dict[str, Any]],
) -> None:
    global \
        _WORKER_PAPERS, \
        _WORKER_LABELS, \
        _WORKER_INCLUDE_DIAGNOSTICS, \
        _WORKER_BASELINE_MATCHES
    _WORKER_PAPERS = papers
    _WORKER_LABELS = labels
    _WORKER_INCLUDE_DIAGNOSTICS = include_diagnostics
    _WORKER_BASELINE_MATCHES = baseline_matches


def _evaluate_profile_worker(
    index_and_profile: tuple[int, SweepProfile],
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    index, profile = index_and_profile
    row, review_rows, _ = evaluate_profile(
        _WORKER_PAPERS,
        profile,
        _WORKER_LABELS,
        include_diagnostics=_WORKER_INCLUDE_DIAGNOSTICS,
        baseline_matches=_WORKER_BASELINE_MATCHES,
    )
    return index, row, review_rows


def _config_distance_from_baseline(row: dict[str, Any]) -> float:
    return (
        abs(float(row["min_composite"]) - BASELINE_MIN_COMPOSITE)
        + abs(float(row["min_token_set"]) - BASELINE_MIN_TOKEN_SET)
        + abs(float(row["min_partial"]) - BASELINE_MIN_PARTIAL)
        + abs(float(row["min_len_ratio"]) - BASELINE_MIN_LEN_RATIO) * 100.0
    )


def choose_recommended_config(rows: list[dict[str, Any]]) -> str | None:
    labeled_rows = [row for row in rows if row.get("labeled_f1") is not None]
    if not labeled_rows:
        return None

    best = max(
        labeled_rows,
        key=lambda row: (
            float(row["labeled_f1"]),
            -int(row["labeled_false_positive"]),
            -int(row["truncated_like"]),
            float(row["min_len_ratio"]),
            -_config_distance_from_baseline(row),
        ),
    )
    return str(best["config_id"])


def _with_deltas(
    rows: list[dict[str, Any]], baseline_row: dict[str, Any]
) -> list[dict[str, Any]]:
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
    return rows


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


def sync_review_labels(path: Path, review_rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_case_ids: set[str] = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            existing_case_ids = {
                str(row.get("case_id") or "").strip()
                for row in csv.DictReader(handle)
                if str(row.get("case_id") or "").strip()
            }

    unique_cases: dict[str, dict[str, Any]] = {}
    for row in review_rows:
        case_id = str(row.get("case_id") or "")
        if case_id and case_id not in unique_cases:
            unique_cases[case_id] = row

    missing_rows = [
        row
        for case_id, row in sorted(unique_cases.items())
        if case_id not in existing_case_ids
    ]
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=REVIEW_LABEL_FIELDS, extrasaction="ignore"
            )
            writer.writeheader()
            for row in missing_rows:
                writer.writerow(_label_stub(row))
        return

    if missing_rows:
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=REVIEW_LABEL_FIELDS, extrasaction="ignore"
            )
            for row in missing_rows:
                writer.writerow(_label_stub(row))


def _label_stub(review_row: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": review_row.get("case_id"),
        "paper_id": review_row.get("paper_id"),
        "gold_index": review_row.get("gold_index"),
        "candidate_global_index": review_row.get("candidate_global_index"),
        "gold_type": review_row.get("gold_type"),
        "candidate_type": review_row.get("candidate_type"),
        "label": "",
        "reviewer": "",
        "notes": "",
        "updated_at_utc": "",
    }


def _parse_float_values(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep statement verifier fuzzy-match parameters."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "1-100")
    parser.add_argument(
        "--processed-dir", type=Path, default=PROCESSED_OUTPUT_ROOT / "1-100"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPORTS_ROOT / "statement_verifier" / "fuzzy_sweep",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument(
        "--model",
        default="GLM-5",
        help="Model subdirectory under llm_output to sweep. Use an empty string to scan all model subdirectories.",
    )
    parser.add_argument("--lookahead", type=int, default=120)
    parser.add_argument(
        "--selection",
        choices=["earliest_acceptable", "best_composite"],
        default="earliest_acceptable",
    )
    parser.add_argument(
        "--include-diagnostics", action=argparse.BooleanOptionalAction, default=True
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
    parser.add_argument("--max-profiles", type=int, default=None)
    parser.add_argument("--limit-papers", type=int, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for non-baseline profile evaluation.",
    )
    return parser


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    run_id = args.run_id or _utc_run_id()
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    labels_path = args.labels_csv or output_dir / "review_labels.csv"
    labels = load_label_records(labels_path)
    model = args.model.strip() or None
    papers = load_sweep_papers(args.data_dir, args.processed_dir, model)
    if args.limit_papers is not None:
        papers = papers[: args.limit_papers]

    baseline = baseline_profile(lookahead=args.lookahead, selection=args.selection)
    baseline_row, _, baseline_matches_by_paper = evaluate_profile(
        papers,
        baseline,
        labels,
        include_diagnostics=args.include_diagnostics,
    )
    baseline_matches = _baseline_lookup(baseline_matches_by_paper)
    baseline_review_rows: list[dict[str, Any]] = []
    for paper in papers:
        baseline_review_rows.extend(
            _collect_review_rows(
                paper,
                baseline_matches_by_paper.get(paper.paper_id, []),
                baseline,
                baseline_matches,
            )
        )

    profiles = iter_sweep_profiles(
        _parse_float_values(args.min_composite_values),
        _parse_float_values(args.min_token_set_values),
        _parse_float_values(args.min_partial_values),
        _parse_float_values(args.min_len_ratio_values),
        lookahead=args.lookahead,
        selection=args.selection,
        max_profiles=args.max_profiles,
    )

    rows_by_index: dict[int, dict[str, Any]] = {}
    review_rows: list[dict[str, Any]] = list(baseline_review_rows)
    seen_profile_ids: set[str] = set()
    worker_jobs: list[tuple[int, SweepProfile]] = []
    for index, profile in enumerate(profiles):
        if profile.config_id == baseline.config_id:
            row = dict(baseline_row)
            rows_by_index[index] = row
        else:
            worker_jobs.append((index, profile))
        seen_profile_ids.add(profile.config_id)

    workers = max(1, int(args.workers or 1))
    if workers == 1 or len(worker_jobs) <= 1:
        for index, profile in worker_jobs:
            row, profile_review_rows, _ = evaluate_profile(
                papers,
                profile,
                labels,
                include_diagnostics=args.include_diagnostics,
                baseline_matches=baseline_matches,
            )
            review_rows.extend(profile_review_rows)
            rows_by_index[index] = row
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_profile_worker,
            initargs=(papers, labels, args.include_diagnostics, baseline_matches),
        ) as executor:
            futures = [
                executor.submit(_evaluate_profile_worker, job) for job in worker_jobs
            ]
            for future in as_completed(futures):
                index, row, profile_review_rows = future.result()
                review_rows.extend(profile_review_rows)
                rows_by_index[index] = row

    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    if baseline.config_id not in seen_profile_ids:
        rows.insert(0, dict(baseline_row))

    _with_deltas(rows, baseline_row)
    recommended_config_id = choose_recommended_config(rows)
    for row in rows:
        row["is_recommended"] = row["config_id"] == recommended_config_id

    _write_csv(output_dir / "sweep_summary.csv", SUMMARY_FIELDS, rows)
    _write_csv(output_dir / "review_queue.csv", REVIEW_QUEUE_FIELDS, review_rows)
    sync_review_labels(output_dir / "review_labels.csv", review_rows)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "data_dir": str(args.data_dir),
            "processed_dir": str(args.processed_dir),
            "model": model,
            "paper_count": len(papers),
        },
        "baseline_config_id": baseline.config_id,
        "recommended_config_id": recommended_config_id,
        "label_source": str(labels_path) if labels_path.exists() else None,
        "valid_review_labels": sorted(VALID_REVIEW_LABELS),
        "outputs": {
            "sweep_summary_csv": str(output_dir / "sweep_summary.csv"),
            "review_queue_csv": str(output_dir / "review_queue.csv"),
            "review_labels_csv": str(output_dir / "review_labels.csv"),
        },
        "summaries": rows,
    }
    (output_dir / "sweep_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> int:
    args = build_parser().parse_args()
    for directory, label in (
        (args.data_dir, "data"),
        (args.processed_dir, "processed"),
    ):
        if not directory.exists():
            print(f"Error: {label} directory not found: {directory}")
            return 1

    payload = run_sweep(args)
    outputs = payload["outputs"]
    print(
        f"Evaluated {len(payload['summaries'])} profile(s) over "
        f"{payload['dataset']['paper_count']} paper(s) with {max(1, int(args.workers or 1))} worker(s)."
    )
    if payload["recommended_config_id"]:
        print(f"Recommended config from labels: {payload['recommended_config_id']}")
    else:
        print(
            "Recommended config from labels: unavailable until review labels are populated."
        )
    print(f"Wrote sweep summary: {outputs['sweep_summary_csv']}")
    print(f"Wrote review queue: {outputs['review_queue_csv']}")
    print(f"Wrote review labels: {outputs['review_labels_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
