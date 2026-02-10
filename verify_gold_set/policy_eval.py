from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import (
    dedupe_gold_statements,
    find_all_statements_files,
    find_llm_output_dirs,
    load_candidates,
    load_gold_statements,
)
from .match import compare_paper
from .report import summarize_matches
from .types import ParseabilityError, ThresholdConfig, VerificationSummary


@dataclass(frozen=True, slots=True)
class LoadedPaper:
    paper_id: str
    gold: list[Any]
    candidates: list[Any]
    output_files: int
    skipped_candidates: int
    gold_duplicates_ignored: int
    gold_duplicate_groups: list[list[int]]


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    strictness: str
    accept_covered: bool
    reorder_recovery: bool
    min_partial: float | None = None

    def thresholds(self) -> ThresholdConfig:
        return ThresholdConfig.from_preset(self.strictness, min_partial=self.min_partial)


def _status(summary: VerificationSummary, accept_covered: bool) -> str:
    has_issues = summary.missing or summary.truncated_like or summary.type_mismatch_only
    return "fail" if (has_issues or (summary.matched_covered and not accept_covered)) else "pass"


def _to_sorted_counts(counter: Counter[str], limit: int = 20) -> list[dict[str, int | str]]:
    return [
        {"paper_id": paper_id, "count": count}
        for paper_id, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def load_papers(data_dir: Path, processed_dir: Path) -> list[LoadedPaper]:
    papers: list[LoadedPaper] = []
    all_parse_errors: list[dict[str, str]] = []

    for statements_path in find_all_statements_files(data_dir):
        paper_id = statements_path.parent.name
        gold = load_gold_statements(statements_path)
        deduped_gold = dedupe_gold_statements(gold)
        llm_output_dirs = find_llm_output_dirs(paper_id, processed_dir)
        candidates, parse_errors, output_files, parse_warnings = load_candidates(llm_output_dirs)

        if parse_errors:
            all_parse_errors.extend(issue.to_dict() for issue in parse_errors)
            continue

        papers.append(
            LoadedPaper(
                paper_id=paper_id,
                gold=deduped_gold.statements,
                candidates=candidates,
                output_files=output_files,
                skipped_candidates=len(parse_warnings),
                gold_duplicates_ignored=deduped_gold.duplicates_ignored,
                gold_duplicate_groups=deduped_gold.duplicate_groups,
            )
        )

    if all_parse_errors:
        raise ParseabilityError(all_parse_errors)

    return papers


def evaluate_profile(
    papers: list[LoadedPaper],
    profile: Profile,
    lookahead: int,
    selection: str,
    include_diagnostics: bool,
) -> dict[str, Any]:
    thresholds = profile.thresholds()
    pass_count = 0
    fail_count = 0
    fail_papers: list[str] = []
    paper_summaries: dict[str, dict[str, int | str]] = {}
    totals = Counter()

    residual_totals = Counter()
    residual_by_paper: dict[str, Counter[str]] = defaultdict(Counter)
    missing_breakdown = Counter()

    for paper in papers:
        matches = compare_paper(
            paper.gold,
            paper.candidates,
            thresholds,
            lookahead,
            selection=selection,
            reorder_recovery_enabled=profile.reorder_recovery,
            accept_covered=profile.accept_covered,
            include_diagnostics=include_diagnostics,
        )
        summary = summarize_matches(matches)
        summary.gold_duplicates_ignored = paper.gold_duplicates_ignored
        summary.output_total = len(paper.candidates)
        summary.output_files = paper.output_files
        summary.parse_errors = 0
        summary.skipped_candidates = paper.skipped_candidates

        status = _status(summary, profile.accept_covered)
        if status == "pass":
            pass_count += 1
        else:
            fail_count += 1
            fail_papers.append(paper.paper_id)

        summary_dict = summary.to_dict()
        for key, value in summary_dict.items():
            totals[key] += value

        paper_summaries[paper.paper_id] = {"status": status, **summary_dict}

        for match in matches:
            if match.result == "missing":
                residual_totals["true_low_similarity_misses"] += 1
                residual_by_paper["true_low_similarity_misses"][paper.paper_id] += 1
                if match.best_same_type_candidate is None:
                    missing_breakdown["no_same_type_candidate"] += 1
                else:
                    missing_breakdown["same_type_candidate_below_threshold"] += 1
            elif match.result == "truncated_like":
                residual_totals["truncated_outputs"] += 1
                residual_by_paper["truncated_outputs"][paper.paper_id] += 1
            elif match.result == "type_mismatch":
                residual_totals["remaining_type_mismatches"] += 1
                residual_by_paper["remaining_type_mismatches"][paper.paper_id] += 1

    residual_report = {
        "true_low_similarity_misses": {
            "total": residual_totals["true_low_similarity_misses"],
            "paper_count": len(residual_by_paper["true_low_similarity_misses"]),
            "top_papers": _to_sorted_counts(residual_by_paper["true_low_similarity_misses"]),
            "breakdown": dict(missing_breakdown),
        },
        "truncated_outputs": {
            "total": residual_totals["truncated_outputs"],
            "paper_count": len(residual_by_paper["truncated_outputs"]),
            "top_papers": _to_sorted_counts(residual_by_paper["truncated_outputs"]),
        },
        "remaining_type_mismatches": {
            "total": residual_totals["remaining_type_mismatches"],
            "paper_count": len(residual_by_paper["remaining_type_mismatches"]),
            "top_papers": _to_sorted_counts(residual_by_paper["remaining_type_mismatches"]),
        },
    }

    return {
        "config": {
            "strictness": profile.strictness,
            "accept_covered": profile.accept_covered,
            "reorder_recovery": profile.reorder_recovery,
            "min_partial": profile.min_partial,
            "dedupe_gold": True,
            "thresholds": {
                "min_composite": thresholds.min_composite,
                "min_token_set": thresholds.min_token_set,
                "min_partial": thresholds.min_partial,
                "min_len_ratio": thresholds.min_len_ratio,
                "cov_min_composite": thresholds.cov_min_composite,
                "cov_min_token_set": thresholds.cov_min_token_set,
                "cov_min_recall": thresholds.cov_min_recall,
            },
            "lookahead": lookahead,
            "selection": selection,
            "include_diagnostics": include_diagnostics,
        },
        "summary": {
            "papers_total": len(papers),
            "pass": pass_count,
            "fail": fail_count,
            **dict(totals),
        },
        "fail_papers": sorted(fail_papers),
        "paper_summaries": paper_summaries,
        "residual_failures": residual_report,
    }


def compare_profiles(baseline: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    baseline_failed = set(baseline["fail_papers"])
    target_failed = set(target["fail_papers"])
    rescued = sorted(baseline_failed - target_failed)
    regressions = sorted(target_failed - baseline_failed)
    return {
        "rescued_count": len(rescued),
        "rescued_papers": rescued,
        "regressions_count": len(regressions),
        "regression_papers": regressions,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate verify_gold_set policy on a dataset split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/1-100"))
    parser.add_argument("--processed-dir", type=Path, default=Path("processed_output/1-100"))
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/verify_gold_set/1-100/policy_evaluation.json"),
    )
    parser.add_argument("--lookahead", type=int, default=120)
    parser.add_argument(
        "--selection",
        choices=["earliest_acceptable", "best_composite"],
        default="earliest_acceptable",
    )
    parser.add_argument("--include-diagnostics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--skip-partial80-experiment",
        action="store_true",
        help="Skip the optional min_partial=80 controlled experiment profile.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for directory, label in ((args.data_dir, "data"), (args.processed_dir, "processed")):
        if not directory.exists():
            print(f"Error: {label} directory not found: {directory}")
            return 1

    papers = load_papers(args.data_dir, args.processed_dir)

    profiles = [
        Profile(
            name="baseline_balanced",
            strictness="balanced",
            accept_covered=False,
            reorder_recovery=False,
        ),
        Profile(
            name="policy_balanced_accept_covered_reorder",
            strictness="balanced",
            accept_covered=True,
            reorder_recovery=True,
            min_partial=75.0,
        ),
    ]
    if not args.skip_partial80_experiment:
        profiles.append(
            Profile(
                name="experiment_balanced_accept_covered_reorder_min_partial_80",
                strictness="balanced",
                accept_covered=True,
                reorder_recovery=True,
                min_partial=80.0,
            )
        )

    evaluations: dict[str, dict[str, Any]] = {}
    for profile in profiles:
        evaluations[profile.name] = evaluate_profile(
            papers,
            profile,
            lookahead=args.lookahead,
            selection=args.selection,
            include_diagnostics=args.include_diagnostics,
        )

    baseline_key = "baseline_balanced"
    policy_key = "policy_balanced_accept_covered_reorder"
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "data_dir": str(args.data_dir),
            "processed_dir": str(args.processed_dir),
            "paper_count": len(papers),
        },
        "evaluations": evaluations,
        "comparisons": {
            f"{baseline_key}_to_{policy_key}": compare_profiles(evaluations[baseline_key], evaluations[policy_key]),
        },
    }
    experiment_key = "experiment_balanced_accept_covered_reorder_min_partial_80"
    if experiment_key in evaluations:
        payload["comparisons"][f"{policy_key}_to_{experiment_key}"] = compare_profiles(
            evaluations[policy_key],
            evaluations[experiment_key],
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    baseline_summary = evaluations[baseline_key]["summary"]
    policy_summary = evaluations[policy_key]["summary"]
    print(
        f"Baseline (balanced): {baseline_summary['pass']} pass, "
        f"{baseline_summary['fail']} fail, {baseline_summary['papers_total']} total"
    )
    print(
        "Policy (balanced + accept_covered + reorder_recovery + min_partial=75): "
        f"{policy_summary['pass']} pass, {policy_summary['fail']} fail, {policy_summary['papers_total']} total"
    )
    if experiment_key in evaluations:
        exp_summary = evaluations[experiment_key]["summary"]
        print(
            "Experiment (policy + min_partial=80): "
            f"{exp_summary['pass']} pass, {exp_summary['fail']} fail, {exp_summary['papers_total']} total"
        )
    print(f"Wrote evaluation report: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
