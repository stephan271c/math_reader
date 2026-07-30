"""Compare a named in-memory statement policy with frozen checkpoint reports.

This driver uses the same exact-target contract as the neutral checkpoint
comparison: one reviewed ``correct_match`` candidate defines the target for a
gold TeX statement.  A wrong candidate is one false positive and one false
negative; selecting no candidate is one false negative.

The challenger is executed directly through ``compare_paper_v2`` on only the
papers represented in the review labels.  The two baselines are loaded from
persisted reports, so evaluating a proposed named profile does not overwrite
or silently regenerate either baseline.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Literal

from .evaluate_statement_checkpoint_comparison import (
    GoldReview,
    LoadedPolicy,
    collapse_reviews,
    compare_policies,
    load_policy_reports,
    load_review_rows,
    load_stratum_mapping,
    score_policy,
)
from .statement_verifier.evaluation_v2 import EvaluationPaper, load_evaluation_papers
from .statement_verifier.v2 import (
    EvidenceV2PolicyProfile,
    RECALL_FIRST_2026_POLICY_ID,
    V2MatchResult,
    compare_paper_v2,
    historical_checkpoint_by_id,
    policy_profile_by_id,
    recall_policy_profiles,
)


SCHEMA_VERSION = "statement-profile-comparison-v1"
ProfileBoundary = Literal["selected", "confirmed"]
RequestedBoundary = Literal["selected", "confirmed", "both"]


@dataclass(frozen=True, slots=True)
class InMemoryRun:
    policies: tuple[LoadedPolicy, ...]
    profile: EvidenceV2PolicyProfile
    requested_paper_ids: tuple[str, ...]
    evaluated_paper_ids: tuple[str, ...]
    corpus_manifest: dict[str, Any]
    corpus_sha256_by_paper: dict[str, str]


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paper_corpus_manifest(papers: Iterable[EvaluationPaper]) -> dict[str, Any]:
    ordered = sorted(papers, key=lambda item: item.paper_id)
    payload = [
        {
            "paper_id": paper.paper_id,
            "gold": [
                {
                    "index": item.index,
                    "raw_statement_type": item.raw_statement_type,
                    "content_raw": item.content_raw,
                }
                for item in paper.gold
            ],
            "candidates": [
                {
                    "global_index": item.global_index,
                    "raw_statement_type": item.raw_statement_type,
                    "statement_raw": item.statement_raw,
                    "part_file": item.part_file,
                    "part_number": item.part_number,
                    "index_in_part": item.index_in_part,
                }
                for item in paper.candidates
            ],
            "candidate_file_count": paper.candidate_file_count,
            "parse_warning_count": paper.parse_warning_count,
        }
        for paper in ordered
    ]
    return {
        "corpus_sha256": _canonical_sha256(payload),
        "paper_count": len(ordered),
        "gold_statement_count": sum(len(paper.gold) for paper in ordered),
        "candidate_statement_count": sum(len(paper.candidates) for paper in ordered),
        "candidate_file_count": sum(paper.candidate_file_count for paper in ordered),
        "parse_warning_count": sum(paper.parse_warning_count for paper in ordered),
    }


def _report_input_corpus_sha256(paper: EvaluationPaper) -> str:
    """Hash one paper exactly as a persisted V2 verifier report does."""

    payload = {
        "paper_id": paper.paper_id,
        "gold": [
            {
                "index": item.index,
                "raw_statement_type": item.raw_statement_type,
                "content_raw": item.content_raw,
            }
            for item in paper.gold
        ],
        "candidates": [
            {
                "global_index": item.global_index,
                "raw_statement_type": item.raw_statement_type,
                "statement_raw": item.statement_raw,
                "part_file": item.part_file,
                "index_in_part": item.index_in_part,
            }
            for item in paper.candidates
        ],
    }
    return _canonical_sha256(payload)


def _corpus_sha256_by_paper(
    papers: Iterable[EvaluationPaper],
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for paper in papers:
        if paper.paper_id in hashes:
            raise ValueError(f"evaluation input repeats paper {paper.paper_id!r}")
        hashes[paper.paper_id] = _report_input_corpus_sha256(paper)
    return dict(sorted(hashes.items()))


def assignments_from_profile_results(
    results_by_paper: Iterable[tuple[str, Iterable[V2MatchResult]]],
    *,
    boundary: ProfileBoundary,
) -> dict[tuple[str, int], int | None]:
    """Convert matcher results to exact-target assignment records.

    Every matcher result creates a record, including rejected results.  This
    lets downstream scoring distinguish a deliberate non-assignment from a
    paper or gold statement that could not be evaluated.
    """

    assignments: dict[tuple[str, int], int | None] = {}
    seen_papers: set[str] = set()
    for paper_id, results in results_by_paper:
        if paper_id in seen_papers:
            raise ValueError(f"profile evaluation repeats paper {paper_id!r}")
        seen_papers.add(paper_id)
        used_candidates: set[int] = set()
        for match in results:
            key = (paper_id, match.gold_index)
            if key in assignments:
                raise ValueError(
                    f"profile evaluation repeats gold index {match.gold_index} "
                    f"for paper {paper_id!r}"
                )
            admitted = (
                match.identity_selected
                if boundary == "selected"
                else match.identity_confirmed
            )
            if not admitted:
                assignments[key] = None
                continue
            if match.best_candidate is None:
                raise ValueError(
                    f"profile {boundary} boundary admitted paper {paper_id!r} "
                    f"gold {match.gold_index} without a best candidate"
                )
            candidate_index = match.best_candidate.global_index
            if candidate_index in used_candidates:
                raise ValueError(
                    f"profile {boundary} boundary assigned candidate "
                    f"{candidate_index} more than once in paper {paper_id!r}"
                )
            used_candidates.add(candidate_index)
            assignments[key] = candidate_index
    return assignments


def run_named_profile(
    *,
    profile_id: str,
    boundary: RequestedBoundary,
    data_dir: Path,
    processed_dir: Path,
    model: str,
    requested_paper_ids: set[str],
) -> InMemoryRun:
    """Execute one named V2 profile on the requested review papers."""

    profile = policy_profile_by_id(profile_id)
    papers = load_evaluation_papers(
        data_dir=data_dir,
        processed_dir=processed_dir,
        model=model,
        paper_ids=requested_paper_ids,
    )
    paper_ids = [paper.paper_id for paper in papers]
    if len(paper_ids) != len(set(paper_ids)):
        duplicates = sorted(
            paper_id for paper_id, count in Counter(paper_ids).items() if count > 1
        )
        raise ValueError(f"evaluation input repeats papers: {duplicates}")
    results_by_paper = [
        (
            paper.paper_id,
            compare_paper_v2(paper.gold, paper.candidates, profile=profile),
        )
        for paper in sorted(papers, key=lambda item: item.paper_id)
    ]
    manifest = _paper_corpus_manifest(papers)
    evaluated_paper_ids = tuple(sorted(paper_ids))
    boundaries: tuple[ProfileBoundary, ...] = (
        ("selected", "confirmed") if boundary == "both" else (boundary,)
    )
    policies = tuple(
        LoadedPolicy(
            policy_id=f"in_memory_{profile.profile_id}_{active_boundary}",
            kind=(
                "in_memory_selected"
                if active_boundary == "selected"
                else "in_memory_confirmed"
            ),
            processed_root=processed_dir,
            report_name=f"in-memory:{profile.profile_id}",
            assignments=assignments_from_profile_results(
                results_by_paper,
                boundary=active_boundary,
            ),
            report_count=len(evaluated_paper_ids),
            report_paper_ids=evaluated_paper_ids,
            report_manifest_sha256=manifest["corpus_sha256"],
            configuration_counts={
                f"{profile.profile_id}:{profile.semantic_hash}": len(
                    evaluated_paper_ids
                )
            },
        )
        for active_boundary in boundaries
    )
    return InMemoryRun(
        policies=policies,
        profile=profile,
        requested_paper_ids=tuple(sorted(requested_paper_ids)),
        evaluated_paper_ids=evaluated_paper_ids,
        corpus_manifest=manifest,
        corpus_sha256_by_paper=_corpus_sha256_by_paper(papers),
    )


def _validate_corpus_compatibility(
    *,
    requested_paper_ids: set[str],
    in_memory_run: InMemoryRun,
    current_selected: LoadedPolicy,
    current_confirmed: LoadedPolicy,
    legacy_papers: list[EvaluationPaper],
) -> dict[str, Any]:
    """Fail before scoring when report-local integer identities are incompatible."""

    if (
        current_selected.input_corpus_sha256_by_paper
        != current_confirmed.input_corpus_sha256_by_paper
    ):
        raise ValueError(
            "selected and confirmed frozen-current reports disagree on input hashes"
        )

    current_hashes = in_memory_run.corpus_sha256_by_paper
    frozen_hashes = current_selected.input_corpus_sha256_by_paper
    missing_frozen_hashes = sorted(set(current_hashes) - set(frozen_hashes))
    if missing_frozen_hashes:
        raise ValueError(
            "frozen-current reports are missing input hashes for evaluated papers: "
            f"{missing_frozen_hashes[:10]}"
        )
    frozen_mismatches = sorted(
        paper_id
        for paper_id, actual_hash in current_hashes.items()
        if frozen_hashes[paper_id] != actual_hash
    )
    if frozen_mismatches:
        raise ValueError(
            "fresh challenger inputs do not match frozen-current report inputs for "
            f"papers: {frozen_mismatches[:10]}"
        )

    legacy_hashes = _corpus_sha256_by_paper(legacy_papers)
    common_paper_ids = sorted(set(current_hashes) & set(legacy_hashes))
    checkpoint_mismatches = [
        paper_id
        for paper_id in common_paper_ids
        if current_hashes[paper_id] != legacy_hashes[paper_id]
    ]
    if checkpoint_mismatches:
        raise ValueError(
            "legacy and current gold/candidate identities differ for reviewed "
            f"papers: {checkpoint_mismatches[:10]}"
        )

    requested = set(requested_paper_ids)
    return {
        "identity_semantics": (
            "same SHA-256 means the paper id, ordered TeX gold statements, and "
            "ordered LLM candidate identities/text are byte-for-byte equivalent "
            "under the verifier's canonical JSON payload"
        ),
        "requested_paper_count": len(requested),
        "fresh_current_paper_count": len(current_hashes),
        "legacy_paper_count": len(legacy_hashes),
        "frozen_current_manifest_verified_paper_count": len(current_hashes),
        "legacy_current_identity_verified_paper_count": len(common_paper_ids),
        "missing_fresh_current_paper_ids": sorted(requested - set(current_hashes)),
        "missing_legacy_paper_ids": sorted(requested - set(legacy_hashes)),
        "frozen_current_manifest_mismatch_count": 0,
        "legacy_current_identity_mismatch_count": 0,
    }


def _evaluate_slice(
    reviews: list[GoldReview],
    *,
    historical: LoadedPolicy,
    current_selected: LoadedPolicy,
    current_confirmed: LoadedPolicy,
    challengers: tuple[LoadedPolicy, ...],
) -> dict[str, Any]:
    policies = (historical, current_selected, current_confirmed, *challengers)
    comparisons: dict[str, Any] = {}
    for challenger in challengers:
        if challenger.kind == "in_memory_selected":
            current = current_selected
        elif challenger.kind == "in_memory_confirmed":
            current = current_confirmed
        else:
            raise ValueError(
                f"challenger {challenger.policy_id!r} is not an in-memory policy"
            )
        comparisons[f"{challenger.policy_id}_vs_{current.policy_id}"] = (
            compare_policies(
                reviews,
                baseline=current,
                challenger=challenger,
            )
        )
        comparisons[f"{challenger.policy_id}_vs_{historical.policy_id}"] = (
            compare_policies(
                reviews,
                baseline=historical,
                challenger=challenger,
            )
        )
    return {
        "policy_metrics": {
            policy.policy_id: score_policy(reviews, policy) for policy in policies
        },
        "paired_comparisons": comparisons,
    }


def build_profile_comparison(
    *,
    labels_csv: Path,
    data_dir: Path,
    processed_dir: Path,
    legacy_historical_root: Path,
    current_report_root: Path,
    challenger_profile_id: str,
    challenger_boundary: RequestedBoundary = "both",
    model: str = "GLM-5",
    review_queue_csv: Path | None = None,
    legacy_historical_report_name: str = (
        "verification_report.legacy-a9ed9b2d-historical-tuned.json"
    ),
    current_report_name: str = (
        "verification_report.evidence-v2-recall-first-2026.json"
    ),
) -> dict[str, Any]:
    stratum_mapping = load_stratum_mapping(review_queue_csv)
    review_rows, csv_coverage = load_review_rows(
        labels_csv,
        stratum_mapping=stratum_mapping,
    )
    reviews_by_key, review_coverage = collapse_reviews(review_rows)
    reviews = list(reviews_by_key.values())
    requested_paper_ids = {review.paper_id for review in reviews}

    historical = load_policy_reports(
        policy_id="legacy_historical_tuned",
        kind="legacy",
        processed_root=legacy_historical_root,
        report_name=legacy_historical_report_name,
        expected_legacy_flags=(True, True),
        expected_legacy_thresholds={
            "min_composite": 84.0,
            "min_token_set": 72.0,
            "min_partial": 75.0,
            "min_len_ratio": 0.5,
        },
    )
    frozen_current_profile = historical_checkpoint_by_id(RECALL_FIRST_2026_POLICY_ID)
    current_selected = load_policy_reports(
        policy_id="current_v2_selected",
        kind="current_selected",
        processed_root=current_report_root,
        report_name=current_report_name,
        expected_v2_policy_id=frozen_current_profile.policy_id,
        expected_v2_profile_id=frozen_current_profile.policy_id,
        expected_v2_semantic_sha256=frozen_current_profile.semantic_sha256,
        require_input_corpus_sha256=True,
    )
    current_confirmed = load_policy_reports(
        policy_id="current_v2_confirmed",
        kind="current_confirmed",
        processed_root=current_report_root,
        report_name=current_report_name,
        expected_v2_policy_id=frozen_current_profile.policy_id,
        expected_v2_profile_id=frozen_current_profile.policy_id,
        expected_v2_semantic_sha256=frozen_current_profile.semantic_sha256,
        require_input_corpus_sha256=True,
    )
    in_memory_run = run_named_profile(
        profile_id=challenger_profile_id,
        boundary=challenger_boundary,
        data_dir=data_dir,
        processed_dir=processed_dir,
        model=model,
        requested_paper_ids=requested_paper_ids,
    )
    challengers = in_memory_run.policies
    legacy_papers = load_evaluation_papers(
        data_dir=data_dir,
        processed_dir=legacy_historical_root,
        model=model,
        paper_ids=requested_paper_ids,
    )
    corpus_compatibility = _validate_corpus_compatibility(
        requested_paper_ids=requested_paper_ids,
        in_memory_run=in_memory_run,
        current_selected=current_selected,
        current_confirmed=current_confirmed,
        legacy_papers=legacy_papers,
    )
    corpus_compatibility["frozen_current_policy_identity"] = {
        "policy_id": frozen_current_profile.policy_id,
        "profile_id": frozen_current_profile.policy_id,
        "semantic_sha256": frozen_current_profile.semantic_sha256,
    }

    all_strata = sorted({stratum for review in reviews for stratum in review.strata})
    strata = {
        stratum: {
            "gold_membership_semantics": (
                "a gold statement belongs to every stratum represented by its "
                "review rows; stratum totals can overlap"
            ),
            **_evaluate_slice(
                [review for review in reviews if stratum in review.strata],
                historical=historical,
                current_selected=current_selected,
                current_confirmed=current_confirmed,
                challengers=challengers,
            ),
        }
        for stratum in all_strata
    }

    policies = (historical, current_selected, current_confirmed, *challengers)
    challenger_ids = {policy.policy_id for policy in challengers}
    policy_provenance = {
        policy.policy_id: {
            "kind": policy.kind,
            "processed_root": str(policy.processed_root),
            "report_name": policy.report_name,
            "report_count": policy.report_count,
            "assignment_record_count": len(policy.assignments),
            "report_or_corpus_manifest_sha256": policy.report_manifest_sha256,
            "configuration_counts": policy.configuration_counts,
            "execution_mode": (
                "in_memory"
                if policy.policy_id in challenger_ids
                else "persisted_report"
            ),
        }
        for policy in policies
    }
    missing_input_papers = sorted(
        set(in_memory_run.requested_paper_ids) - set(in_memory_run.evaluated_paper_ids)
    )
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
            "data_dir": str(data_dir),
            "processed_dir": str(processed_dir),
            "model": model,
        },
        "review_coverage": {**csv_coverage, **review_coverage},
        "corpus_compatibility": corpus_compatibility,
        "in_memory_execution": {
            "profile_id": in_memory_run.profile.profile_id,
            "profile_configuration": in_memory_run.profile.to_dict(),
            "requested_boundary": challenger_boundary,
            "emitted_boundaries": [
                "selected" if policy.kind == "in_memory_selected" else "confirmed"
                for policy in challengers
            ],
            "boundary_definitions": {
                "selected": (
                    "identity_selected: the matcher chose this candidate as the "
                    "statement identity"
                ),
                "confirmed": (
                    "identity_confirmed: the chosen identity also passed the "
                    "profile's confirmation gates"
                ),
            },
            "requested_paper_count": len(in_memory_run.requested_paper_ids),
            "evaluated_paper_count": len(in_memory_run.evaluated_paper_ids),
            "missing_input_paper_count": len(missing_input_papers),
            "missing_input_paper_ids": missing_input_papers,
            "corpus_manifest": in_memory_run.corpus_manifest,
        },
        "policy_provenance": policy_provenance,
        "overall": _evaluate_slice(
            reviews,
            historical=historical,
            current_selected=current_selected,
            current_confirmed=current_confirmed,
            challengers=challengers,
        ),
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
                "a paper absent from the in-memory input is retained in the recall "
                "denominator as missing assignment records"
            ),
            (
                "stratified samples must not be treated as prevalence-weighted "
                "corpus samples without inclusion-probability weighting"
            ),
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    available = ", ".join(profile.profile_id for profile in recall_policy_profiles())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--review-queue-csv", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--legacy-historical-root", type=Path, required=True)
    parser.add_argument("--current-report-root", type=Path, required=True)
    parser.add_argument(
        "--challenger-profile",
        required=True,
        help=f"named V2 profile to execute (currently registered: {available})",
    )
    parser.add_argument(
        "--challenger-boundary",
        choices=("selected", "confirmed", "both"),
        default="both",
        help=(
            "assignment boundary to score; 'both' derives selected and confirmed "
            "policies from one matcher execution"
        ),
    )
    parser.add_argument("--model", default="GLM-5")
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
    payload = build_profile_comparison(
        labels_csv=args.labels_csv,
        review_queue_csv=args.review_queue_csv,
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        model=args.model,
        legacy_historical_root=args.legacy_historical_root,
        current_report_root=args.current_report_root,
        challenger_profile_id=args.challenger_profile,
        challenger_boundary=args.challenger_boundary,
        legacy_historical_report_name=args.legacy_historical_report_name,
        current_report_name=args.current_report_name,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "review_coverage": payload["review_coverage"],
        "in_memory_execution": payload["in_memory_execution"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
