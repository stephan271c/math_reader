"""Neutral statement-assignment evaluation across saved pipeline checkpoints.

The historical review files label candidate pairs, while a verifier report
selects at most one candidate for each TeX gold statement.  This module first
collapses duplicate review rows to one exact target per gold statement and then
scores persisted checkpoint reports without importing either checkpoint's
matcher implementation.

Only gold statements with exactly one reviewed ``correct_match`` candidate are
used for the confusion matrix.  Selecting that candidate is a true positive;
selecting no candidate is a false negative; selecting a different candidate is
both a false positive and a false negative.  The last rule is important: a
wrong assignment invents one statement link and also misses the reviewed link.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Collection
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .exact_target_scoring import (
    ExactTargetCounts,
    ExactTargetTruth,
    paired_exact_target_counts,
    rate,
    score_exact_targets,
)


SCHEMA_VERSION = "statement-checkpoint-comparison-v1"
REVIEW_LABELS = {
    "correct_match",
    "bad_candidate",
    "should_be_missing",
    "should_match_different_candidate",
    "bad_gold",
    "uncertain",
}

GoldKey = tuple[str, int]


@dataclass(frozen=True, slots=True)
class ReviewRow:
    case_id: str
    paper_id: str
    gold_index: int
    candidate_global_index: int
    label: str
    stratum: str | None = None

    @property
    def gold_key(self) -> GoldKey:
        return (self.paper_id, self.gold_index)

    @property
    def pair_key(self) -> tuple[str, int, int]:
        return (self.paper_id, self.gold_index, self.candidate_global_index)


@dataclass(frozen=True, slots=True)
class GoldReview:
    paper_id: str
    gold_index: int
    exact_candidate_global_index: int | None
    labels: tuple[str, ...]
    reviewed_candidate_global_indices: tuple[int, ...]
    strata: tuple[str, ...]
    review_row_count: int

    @property
    def gold_key(self) -> GoldKey:
        return (self.paper_id, self.gold_index)


@dataclass(frozen=True, slots=True)
class LoadedPolicy:
    policy_id: str
    kind: str
    processed_root: Path
    report_name: str
    assignments: dict[GoldKey, int | None]
    report_count: int
    report_paper_ids: tuple[str, ...]
    report_manifest_sha256: str
    configuration_counts: dict[str, int]
    input_corpus_sha256_by_paper: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CurrentPolicies:
    """Selected and confirmed projections loaded from one current report scan."""

    selected: LoadedPolicy
    confirmed: LoadedPolicy


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _required_text(row: dict[str, str], field: str, *, source: Path) -> str:
    value = str(row.get(field) or "").strip()
    if not value:
        raise ValueError(f"{source} contains a row without {field}")
    return value


def load_stratum_mapping(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    mapping: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            case_id = str(row.get("case_id") or row.get("sample_id") or "").strip()
            stratum = str(row.get("stratum") or "").strip()
            if not case_id or not stratum:
                raise ValueError(
                    f"{path} requires case_id/sample_id and stratum on every row"
                )
            previous = mapping.setdefault(case_id, stratum)
            if previous != stratum:
                raise ValueError(f"{path} maps case {case_id!r} to multiple strata")
    return mapping


def load_review_rows(
    labels_csv: Path,
    *,
    stratum_mapping: dict[str, str] | None = None,
) -> tuple[list[ReviewRow], dict[str, int]]:
    mapping = stratum_mapping or {}
    rows: list[ReviewRow] = []
    total_rows = blank_label_rows = unmapped_rows = 0
    with labels_csv.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            total_rows += 1
            label = str(raw.get("label") or "").strip()
            if not label:
                blank_label_rows += 1
                continue
            if label not in REVIEW_LABELS:
                raise ValueError(f"{labels_csv} contains unsupported label {label!r}")
            case_id = _required_text(raw, "case_id", source=labels_csv)
            try:
                gold_index = int(_required_text(raw, "gold_index", source=labels_csv))
                candidate_index = int(
                    _required_text(raw, "candidate_global_index", source=labels_csv)
                )
            except ValueError as exc:
                raise ValueError(
                    f"{labels_csv} contains a non-integer statement index"
                ) from exc
            stratum = mapping.get(case_id)
            if mapping and stratum is None:
                unmapped_rows += 1
            rows.append(
                ReviewRow(
                    case_id=case_id,
                    paper_id=_required_text(raw, "paper_id", source=labels_csv),
                    gold_index=gold_index,
                    candidate_global_index=candidate_index,
                    label=label,
                    stratum=stratum,
                )
            )
    return rows, {
        "csv_row_count": total_rows,
        "labeled_row_count": len(rows),
        "blank_label_row_count": blank_label_rows,
        "unmapped_stratum_row_count": unmapped_rows,
    }


def collapse_reviews(
    rows: Iterable[ReviewRow],
) -> tuple[dict[GoldKey, GoldReview], dict[str, Any]]:
    materialized = list(rows)
    labels_by_pair: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    by_gold: dict[GoldKey, list[ReviewRow]] = defaultdict(list)
    for row in materialized:
        labels_by_pair[row.pair_key].add(row.label)
        by_gold[row.gold_key].append(row)

    conflicting_pairs = {
        pair: sorted(labels)
        for pair, labels in labels_by_pair.items()
        if len(labels) > 1
    }
    if conflicting_pairs:
        examples = list(conflicting_pairs.items())[:5]
        raise ValueError(f"review labels disagree for candidate pairs: {examples}")

    collapsed: dict[GoldKey, GoldReview] = {}
    label_set_counts: Counter[str] = Counter()
    exact_target_count = multiple_exact_target_count = 0
    for key, gold_rows in sorted(by_gold.items()):
        exact_ids = {
            row.candidate_global_index
            for row in gold_rows
            if row.label == "correct_match"
        }
        exact_id = next(iter(exact_ids)) if len(exact_ids) == 1 else None
        if len(exact_ids) == 1:
            exact_target_count += 1
        elif len(exact_ids) > 1:
            multiple_exact_target_count += 1
        labels = tuple(sorted({row.label for row in gold_rows}))
        label_set_counts["+".join(labels)] += 1
        collapsed[key] = GoldReview(
            paper_id=key[0],
            gold_index=key[1],
            exact_candidate_global_index=exact_id,
            labels=labels,
            reviewed_candidate_global_indices=tuple(
                sorted({row.candidate_global_index for row in gold_rows})
            ),
            strata=tuple(
                sorted({row.stratum for row in gold_rows if row.stratum is not None})
            ),
            review_row_count=len(gold_rows),
        )

    unique_pairs = len(labels_by_pair)
    return collapsed, {
        "reviewed_row_count": len(materialized),
        "unique_reviewed_pair_count": unique_pairs,
        "duplicate_pair_row_excess": len(materialized) - unique_pairs,
        "unique_reviewed_gold_count": len(collapsed),
        "exact_target_gold_count": exact_target_count,
        "unresolved_gold_count": len(collapsed) - exact_target_count,
        "multiple_exact_target_gold_count": multiple_exact_target_count,
        "gold_label_set_counts": dict(sorted(label_set_counts.items())),
    }


def _candidate_index(candidate: Any, *, context: str) -> int:
    if not isinstance(candidate, dict) or not isinstance(
        candidate.get("global_index"), int
    ):
        raise ValueError(
            f"{context} selects a candidate without an integer global_index"
        )
    return int(candidate["global_index"])


def _legacy_assignment(match: dict[str, Any], config: dict[str, Any]) -> int | None:
    result = str(match.get("result") or "")
    accepted = result == "matched" or (
        result == "covered" and config.get("accept_covered") is True
    )
    if not accepted:
        return None
    return _candidate_index(
        match.get("best_same_type_candidate"),
        context=f"legacy gold index {match.get('gold_index')}",
    )


def _current_assignment(match: dict[str, Any], *, confirmed: bool) -> int | None:
    field = "identity_confirmed" if confirmed else "identity_selected"
    if match.get(field) is not True:
        return None
    return _candidate_index(
        match.get("best_candidate"),
        context=f"current gold index {match.get('gold_index')} at {field}",
    )


def _validate_report_name(report_name: str) -> None:
    if Path(report_name).name != report_name or not report_name.endswith(".json"):
        raise ValueError("report_name must be a JSON filename without directories")


def _report_manifest_sha256(rows: list[dict[str, str]]) -> str:
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _legacy_configuration_key(report: dict[str, Any]) -> str:
    config = report["config"]
    return json.dumps(
        {
            "accept_covered": config.get("accept_covered"),
            "reorder_recovery": config.get("reorder_recovery"),
            "strictness": config.get("strictness"),
            "strictness_thresholds": config.get("strictness_thresholds"),
            "coverage_thresholds": config.get("coverage_thresholds"),
            "lookahead": config.get("lookahead"),
            "in_window_selection": config.get("in_window_selection"),
        },
        sort_keys=True,
    )


def _load_legacy_reports(
    *,
    policy_id: str,
    processed_root: Path,
    report_name: str,
    expected_flags: tuple[bool, bool],
    expected_thresholds: dict[str, float],
) -> LoadedPolicy:
    _validate_report_name(report_name)
    assignments: dict[GoldKey, int | None] = {}
    report_paper_ids: list[str] = []
    report_manifest: list[dict[str, str]] = []
    configuration_counts: Counter[str] = Counter()
    seen_papers: set[str] = set()
    for path in sorted(processed_root.rglob(report_name)):
        report_bytes = path.read_bytes()
        report = json.loads(report_bytes)
        report_manifest.append(
            {
                "relative_path": path.relative_to(processed_root).as_posix(),
                "sha256": hashlib.sha256(report_bytes).hexdigest(),
            }
        )
        paper_id = str(report.get("paper_id") or "").strip()
        if not paper_id:
            raise ValueError(f"{path} is missing paper_id")
        if paper_id in seen_papers:
            raise ValueError(
                f"multiple {report_name} reports found for paper {paper_id!r}"
            )
        seen_papers.add(paper_id)
        report_paper_ids.append(paper_id)
        config = report.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"{path} is missing config")
        actual_flags = (
            config.get("accept_covered"),
            config.get("reorder_recovery"),
        )
        if actual_flags != expected_flags:
            raise ValueError(
                f"{path} has legacy flags {actual_flags}, expected {expected_flags}"
            )
        if expected_thresholds:
            actual_thresholds = config.get("strictness_thresholds")
            if not isinstance(actual_thresholds, dict):
                raise ValueError(f"{path} is missing legacy strictness_thresholds")
            mismatches = {
                field: {
                    "actual": actual_thresholds.get(field),
                    "expected": expected,
                }
                for field, expected in expected_thresholds.items()
                if actual_thresholds.get(field) != expected
            }
            if mismatches:
                raise ValueError(
                    f"{path} has unexpected historical thresholds: {mismatches}"
                )
        configuration_counts[_legacy_configuration_key(report)] += 1
        matches = report.get("matches")
        if not isinstance(matches, list):
            raise ValueError(f"{path} is missing matches")
        for match in matches:
            if not isinstance(match, dict) or not isinstance(
                match.get("gold_index"), int
            ):
                raise ValueError(f"{path} contains a match without integer gold_index")
            key = (paper_id, int(match["gold_index"]))
            if key in assignments:
                raise ValueError(f"{path} repeats gold index {match['gold_index']}")
            assignments[key] = _legacy_assignment(match, config)
    if not report_paper_ids:
        raise ValueError(f"no {report_name} reports found under {processed_root}")
    return LoadedPolicy(
        policy_id=policy_id,
        kind="legacy",
        processed_root=processed_root,
        report_name=report_name,
        assignments=assignments,
        report_count=len(report_paper_ids),
        report_paper_ids=tuple(sorted(report_paper_ids)),
        report_manifest_sha256=_report_manifest_sha256(report_manifest),
        configuration_counts=dict(sorted(configuration_counts.items())),
    )


def load_legacy_default_reports(
    *, processed_root: Path, report_name: str
) -> LoadedPolicy:
    return _load_legacy_reports(
        policy_id="legacy_checkpoint_default",
        processed_root=processed_root,
        report_name=report_name,
        expected_flags=(False, False),
        expected_thresholds={},
    )


def load_legacy_historical_reports(
    *, processed_root: Path, report_name: str
) -> LoadedPolicy:
    return _load_legacy_reports(
        policy_id="legacy_historical_tuned",
        processed_root=processed_root,
        report_name=report_name,
        expected_flags=(True, True),
        expected_thresholds={
            "min_composite": 84.0,
            "min_token_set": 72.0,
            "min_partial": 75.0,
            "min_len_ratio": 0.5,
        },
    )


def load_current_reports(
    *,
    processed_root: Path,
    report_name: str,
) -> CurrentPolicies:
    _validate_report_name(report_name)
    selected_assignments: dict[GoldKey, int | None] = {}
    confirmed_assignments: dict[GoldKey, int | None] = {}
    report_paper_ids: list[str] = []
    report_manifest: list[dict[str, str]] = []
    configuration_counts: Counter[str] = Counter()
    input_hashes: dict[str, str] = {}
    seen_papers: set[str] = set()
    for path in sorted(processed_root.rglob(report_name)):
        report_bytes = path.read_bytes()
        report = json.loads(report_bytes)
        report_manifest.append(
            {
                "relative_path": path.relative_to(processed_root).as_posix(),
                "sha256": hashlib.sha256(report_bytes).hexdigest(),
            }
        )
        paper_id = str(report.get("paper_id") or "").strip()
        if not paper_id:
            raise ValueError(f"{path} is missing paper_id")
        if paper_id in seen_papers:
            raise ValueError(
                f"multiple {report_name} reports found for paper {paper_id!r}"
            )
        seen_papers.add(paper_id)
        report_paper_ids.append(paper_id)
        config = report.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"{path} is missing config")
        actual_identity = {
            "policy_id": report.get("policy_id"),
            "profile_id": config.get("profile_id"),
            "semantic_sha256": config.get("semantic_sha256"),
        }
        configuration_counts[json.dumps(actual_identity, sort_keys=True)] += 1
        input_manifest = report.get("input_manifest")
        input_hash = (
            input_manifest.get("corpus_sha256")
            if isinstance(input_manifest, dict)
            else None
        )
        if isinstance(input_hash, str) and input_hash:
            input_hashes[paper_id] = input_hash
        matches = report.get("matches")
        if not isinstance(matches, list):
            raise ValueError(f"{path} is missing matches")
        for match in matches:
            if not isinstance(match, dict) or not isinstance(
                match.get("gold_index"), int
            ):
                raise ValueError(f"{path} contains a match without integer gold_index")
            key = (paper_id, int(match["gold_index"]))
            if key in selected_assignments:
                raise ValueError(f"{path} repeats gold index {match['gold_index']}")
            selected_assignments[key] = _current_assignment(match, confirmed=False)
            confirmed_assignments[key] = _current_assignment(match, confirmed=True)
    if not report_paper_ids:
        raise ValueError(f"no {report_name} reports found under {processed_root}")

    common = {
        "processed_root": processed_root,
        "report_name": report_name,
        "report_count": len(report_paper_ids),
        "report_paper_ids": tuple(sorted(report_paper_ids)),
        "report_manifest_sha256": _report_manifest_sha256(report_manifest),
        "configuration_counts": dict(sorted(configuration_counts.items())),
        "input_corpus_sha256_by_paper": dict(sorted(input_hashes.items())),
    }
    return CurrentPolicies(
        selected=LoadedPolicy(
            policy_id="current_v2_selected",
            kind="current_selected",
            assignments=selected_assignments,
            **common,
        ),
        confirmed=LoadedPolicy(
            policy_id="current_v2_confirmed",
            kind="current_confirmed",
            assignments=confirmed_assignments,
            **common,
        ),
    )


def load_frozen_current_reports(
    *,
    processed_root: Path,
    report_name: str,
    policy_id: str,
    profile_id: str,
    semantic_sha256: str,
) -> CurrentPolicies:
    current = load_current_reports(
        processed_root=processed_root,
        report_name=report_name,
    )
    expected_configuration = json.dumps(
        {
            "policy_id": policy_id,
            "profile_id": profile_id,
            "semantic_sha256": semantic_sha256,
        },
        sort_keys=True,
    )
    if current.selected.configuration_counts != {
        expected_configuration: current.selected.report_count
    }:
        raise ValueError(
            "current reports have unexpected V2 policy identity: "
            f"{current.selected.configuration_counts}"
        )
    missing_input_hashes = sorted(
        set(current.selected.report_paper_ids)
        - set(current.selected.input_corpus_sha256_by_paper)
    )
    if missing_input_hashes:
        raise ValueError(
            "current reports are missing input_manifest.corpus_sha256 for papers: "
            f"{missing_input_hashes[:10]}"
        )
    return current


def _exact_target_truths(
    reviews: Iterable[GoldReview],
) -> dict[GoldKey, ExactTargetTruth]:
    return {
        review.gold_key: ExactTargetTruth(review.exact_candidate_global_index)
        for review in reviews
    }


def exact_target_counts_for_policy(
    reviews: Iterable[GoldReview], policy: LoadedPolicy
) -> ExactTargetCounts:
    """Adapt one persisted or in-memory policy to canonical raw scoring."""

    return exact_target_counts_for_assignments(reviews, policy.assignments)


def exact_target_counts_for_assignments(
    reviews: Iterable[GoldReview],
    assignments: dict[GoldKey, int | None],
    *,
    available_keys: Collection[GoldKey] | None = None,
) -> ExactTargetCounts:
    """Adapt checkpoint/profile identities and availability to canonical scoring."""

    return score_exact_targets(
        _exact_target_truths(reviews),
        assignments,
        available_keys=available_keys,
    )


def score_policy(reviews: Iterable[GoldReview], policy: LoadedPolicy) -> dict[str, Any]:
    materialized_reviews = list(reviews)
    counts = exact_target_counts_for_policy(materialized_reviews, policy)
    reviewed_paper_ids = {review.paper_id for review in materialized_reviews}
    report_gold_keys_in_scope = {
        key for key in policy.assignments if key[0] in reviewed_paper_ids
    }
    reviewed_gold_keys = {review.gold_key for review in materialized_reviews}
    exact_keys = {
        review.gold_key
        for review in materialized_reviews
        if review.exact_candidate_global_index is not None
    }
    evaluated_papers = {
        paper_id
        for paper_id, index in exact_keys
        if (paper_id, index) in policy.assignments
    }
    missing_papers = {
        paper_id
        for paper_id, index in exact_keys
        if (paper_id, index) not in policy.assignments
    }
    rendered = counts.render()
    return {
        "reviewed_paper_count": len(reviewed_paper_ids),
        "reviewed_gold_count": len(materialized_reviews),
        "exact_target_gold_count": counts.exact_target_truth,
        "exact_target_rate_among_reviewed_gold": rate(
            counts.exact_target_truth, counts.reviewed
        ),
        "report_gold_count_on_reviewed_papers": len(report_gold_keys_in_scope),
        "reviewed_gold_rate_among_report_gold": rate(
            len(reviewed_gold_keys & report_gold_keys_in_scope),
            len(report_gold_keys_in_scope),
        ),
        "exact_target_rate_among_report_gold": rate(
            counts.exact_target_truth, len(report_gold_keys_in_scope)
        ),
        "assignment_record_count": counts.assignment_record,
        "evaluated_paper_count": len(evaluated_papers),
        "missing_paper_ids": sorted(missing_papers),
        "correct_assignment_count": counts.true_positive,
        "wrong_assignment_count": counts.wrong_target,
        **rendered,
        "wrong_assignment_semantics": "one_false_positive_and_one_false_negative",
    }


def compare_policies(
    reviews: Iterable[GoldReview],
    *,
    baseline: LoadedPolicy,
    challenger: LoadedPolicy,
) -> dict[str, Any]:
    counts = paired_exact_target_counts(
        _exact_target_truths(reviews),
        baseline.assignments,
        challenger.assignments,
    )
    return {
        "baseline_policy": baseline.policy_id,
        "challenger_policy": challenger.policy_id,
        **counts.render(),
    }


def _comparison_specs(
    policies: dict[str, LoadedPolicy],
) -> list[tuple[LoadedPolicy, LoadedPolicy]]:
    return [
        (policies["legacy_checkpoint_default"], policies["current_v2_selected"]),
        (policies["legacy_checkpoint_default"], policies["current_v2_confirmed"]),
        (policies["legacy_historical_tuned"], policies["current_v2_selected"]),
        (policies["legacy_historical_tuned"], policies["current_v2_confirmed"]),
    ]


def _evaluate_slice(
    reviews: list[GoldReview], policies: dict[str, LoadedPolicy]
) -> dict[str, Any]:
    scores = {
        policy_id: score_policy(reviews, policy)
        for policy_id, policy in policies.items()
    }
    comparisons = {}
    for baseline, challenger in _comparison_specs(policies):
        comparison_id = f"{challenger.policy_id}_vs_{baseline.policy_id}"
        comparisons[comparison_id] = compare_policies(
            reviews, baseline=baseline, challenger=challenger
        )
    return {"policy_metrics": scores, "paired_comparisons": comparisons}


def build_comparison(
    *,
    labels_csv: Path,
    legacy_default_root: Path,
    legacy_historical_root: Path,
    current_root: Path,
    review_queue_csv: Path | None = None,
    legacy_default_report_name: str = "verification_report.legacy-a9ed9b2d.json",
    legacy_historical_report_name: str = (
        "verification_report.legacy-a9ed9b2d-historical-tuned.json"
    ),
    current_report_name: str = (
        "verification_report.evidence-v2-recall-first-2026.json"
    ),
) -> dict[str, Any]:
    stratum_mapping = load_stratum_mapping(review_queue_csv)
    review_rows, csv_coverage = load_review_rows(
        labels_csv, stratum_mapping=stratum_mapping
    )
    reviews_by_key, review_coverage = collapse_reviews(review_rows)
    reviews = list(reviews_by_key.values())

    legacy_default = load_legacy_default_reports(
        processed_root=legacy_default_root,
        report_name=legacy_default_report_name,
    )
    legacy_historical = load_legacy_historical_reports(
        processed_root=legacy_historical_root,
        report_name=legacy_historical_report_name,
    )
    current = load_current_reports(
        processed_root=current_root,
        report_name=current_report_name,
    )
    policies = {
        policy.policy_id: policy
        for policy in (
            legacy_default,
            legacy_historical,
            current.selected,
            current.confirmed,
        )
    }

    all_strata = sorted({stratum for review in reviews for stratum in review.strata})
    strata = {
        stratum: {
            "gold_membership_semantics": (
                "a gold statement belongs to every stratum represented by its "
                "review rows; stratum totals can overlap"
            ),
            **_evaluate_slice(
                [review for review in reviews if stratum in review.strata], policies
            ),
        }
        for stratum in all_strata
    }
    policy_provenance = {
        policy_id: {
            "kind": policy.kind,
            "processed_root": str(policy.processed_root),
            "report_name": policy.report_name,
            "report_count": policy.report_count,
            "assignment_record_count": len(policy.assignments),
            "report_manifest_sha256": policy.report_manifest_sha256,
            "configuration_counts": policy.configuration_counts,
        }
        for policy_id, policy in policies.items()
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric_scope": "gold_statements_with_exact_reviewed_candidate_target",
        "input_provenance": {
            "labels_csv": str(labels_csv),
            "labels_csv_sha256": _sha256(labels_csv),
            "review_queue_csv": (
                str(review_queue_csv) if review_queue_csv is not None else None
            ),
            "review_queue_csv_sha256": (
                _sha256(review_queue_csv) if review_queue_csv is not None else None
            ),
        },
        "review_coverage": {**csv_coverage, **review_coverage},
        "policy_provenance": policy_provenance,
        "overall": _evaluate_slice(reviews, policies),
        "strata": strata,
        "interpretation_limits": [
            (
                "precision covers assignments on gold statements with one exact "
                "reviewed target; it is not exhaustive corpus precision"
            ),
            (
                "gold statements without an exact correct_match target are reported "
                "as unresolved and excluded from the confusion matrix"
            ),
            (
                "stratified samples must not be treated as prevalence-weighted corpus "
                "samples without inclusion-probability weighting"
            ),
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--review-queue-csv", type=Path)
    parser.add_argument("--legacy-default-root", type=Path, required=True)
    parser.add_argument("--legacy-historical-root", type=Path, required=True)
    parser.add_argument("--current-root", type=Path, required=True)
    parser.add_argument(
        "--legacy-default-report-name",
        default="verification_report.legacy-a9ed9b2d.json",
    )
    parser.add_argument(
        "--legacy-historical-report-name",
        default="verification_report.legacy-a9ed9b2d-historical-tuned.json",
    )
    parser.add_argument(
        "--current-report-name",
        default="verification_report.evidence-v2-recall-first-2026.json",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    payload = build_comparison(
        labels_csv=args.labels_csv,
        review_queue_csv=args.review_queue_csv,
        legacy_default_root=args.legacy_default_root,
        legacy_historical_root=args.legacy_historical_root,
        current_root=args.current_root,
        legacy_default_report_name=args.legacy_default_report_name,
        legacy_historical_report_name=args.legacy_historical_report_name,
        current_report_name=args.current_report_name,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["review_coverage"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
