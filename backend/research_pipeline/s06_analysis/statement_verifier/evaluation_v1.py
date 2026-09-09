"""Labeled, side-by-side legacy/V1 statement-verifier evaluation.

Historical review CSVs label candidate pairs, not completeness or truncation.
This evaluator therefore reports pair-identity metrics only where labels support
them and emits explicit zero denominators for the unreviewed axes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from core.digests import canonical_json_bytes, canonical_json_sha256
from ...workspace import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PROCESSED_OUTPUT_ROOT,
    DEFAULT_REPORTS_ROOT,
)

from ...llm_artifacts.model_paths import find_llm_output_dir, sanitize_model_name
from .io import find_all_statements_files, load_candidates, load_gold_statements
from .report import clip_text
from .match import compare_paper
from .types import (
    Candidate,
    GoldStatement,
    MatchResult,
    ThresholdConfig,
    classify_statement_type_agreement,
)
from .v1 import (
    DEFAULT_DIAGNOSTIC_ALTERNATIVE_LIMIT,
    EVIDENCE_V1_BASELINE_PROFILE,
    EVIDENCE_V1_SCHEMA_VERSION,
    LEGACY_POLICY_ID,
    EvidenceV1PolicyProfile,
    V1MatchResult,
    compare_paper_v1,
    policy_profile_by_id,
    recall_policy_profiles,
)

EVIDENCE_V1_EVALUATION_SCHEMA_VERSION = "statement-verifier-evaluation-v1"
EVALUATION_CORPUS_HASH_SCHEMA_VERSION = "statement-verifier-evaluation-corpus-v1"
REVIEWED_PAIRS_HASH_SCHEMA_VERSION = "statement-verifier-reviewed-pairs-v1"
_SCORABLE_LABELS = {
    "correct_match",
    "bad_candidate",
    "should_be_missing",
    "should_match_different_candidate",
}
_LEGACY_EVALUATION_THRESHOLDS = ThresholdConfig.from_preset("balanced")
_LEGACY_EVALUATION_LOOKAHEAD = 120
_LEGACY_EVALUATION_SELECTION = "earliest_acceptable"
_LEGACY_EVALUATION_REORDER_RECOVERY = False
_LEGACY_EVALUATION_ACCEPT_COVERED = False


@dataclass(frozen=True, slots=True)
class ReviewedPair:
    case_id: str
    paper_id: str
    gold_index: int
    candidate_global_index: int
    label: str


@dataclass(frozen=True, slots=True)
class EvaluationPaper:
    paper_id: str
    gold: list[GoldStatement]
    candidates: list[Candidate]
    candidate_file_count: int = 0
    parse_warning_count: int = 0


def _selected_legacy_candidate(match: MatchResult) -> int | None:
    if match.result not in {"matched", "covered"}:
        return None
    candidate = match.reference_candidate
    return candidate.global_index if candidate else None


def _legacy_tier(match: MatchResult) -> str:
    if match.result == "matched":
        return "legacy_strict"
    if match.result == "covered":
        return "legacy_covered"
    return "unaccepted"


def _candidate_rank_v1(match: V1MatchResult, candidate_global_index: int) -> int | None:
    ranked = [match.best_candidate, *match.alternatives]
    for rank, candidate in enumerate(ranked, start=1):
        if candidate is not None and candidate.global_index == candidate_global_index:
            return rank
    return None


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def evaluation_corpus_payload_v1(
    papers: list[EvaluationPaper],
) -> list[dict[str, Any]]:
    """Build the versioned corpus identity payload owned by this evaluator."""

    return [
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
        for paper in sorted(papers, key=lambda item: item.paper_id)
    ]


def serialize_evaluation_corpus_v1(papers: list[EvaluationPaper]) -> bytes:
    """Serialize the V1 evaluation-corpus identity contract deterministically."""

    return canonical_json_bytes(
        evaluation_corpus_payload_v1(papers), ensure_ascii=False
    )


def evaluation_corpus_sha256_v1(papers: list[EvaluationPaper]) -> str:
    """Hash the V1 evaluation-corpus identity payload."""

    return hashlib.sha256(serialize_evaluation_corpus_v1(papers)).hexdigest()


def _reviewed_pairs_sha256_v1(reviewed_pairs: list[ReviewedPair]) -> str:
    return canonical_json_sha256(
        [asdict(item) for item in reviewed_pairs],
        ensure_ascii=False,
    )


def _evaluation_manifest(
    papers: list[EvaluationPaper],
    reviewed_pairs: list[ReviewedPair],
) -> dict[str, Any]:
    return {
        "corpus_hash_schema_version": EVALUATION_CORPUS_HASH_SCHEMA_VERSION,
        "corpus_sha256": evaluation_corpus_sha256_v1(papers),
        "reviewed_pairs_hash_schema_version": REVIEWED_PAIRS_HASH_SCHEMA_VERSION,
        "reviewed_pairs_sha256": _reviewed_pairs_sha256_v1(reviewed_pairs),
        "gold_statement_count": sum(len(paper.gold) for paper in papers),
        "candidate_statement_count": sum(len(paper.candidates) for paper in papers),
        "candidate_file_count": sum(paper.candidate_file_count for paper in papers),
        "parse_warning_count": sum(paper.parse_warning_count for paper in papers),
    }


def _policy_configurations(
    profile: EvidenceV1PolicyProfile = EVIDENCE_V1_BASELINE_PROFILE,
) -> dict[str, Any]:
    return {
        LEGACY_POLICY_ID: {
            "thresholds": asdict(_LEGACY_EVALUATION_THRESHOLDS),
            "lookahead": _LEGACY_EVALUATION_LOOKAHEAD,
            "selection": _LEGACY_EVALUATION_SELECTION,
            "reorder_recovery": _LEGACY_EVALUATION_REORDER_RECOVERY,
            "accept_covered": _LEGACY_EVALUATION_ACCEPT_COVERED,
            "include_diagnostics": True,
        },
        profile.profile_id: profile.to_dict(),
    }


def _identity_metrics(
    rows: list[dict[str, Any]],
    *,
    policy: str,
    candidate_field: str = "selected_candidate_global_index",
) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    tier_counts: dict[str, Counter[str]] = defaultdict(Counter)
    best_ranks: list[int] = []
    for row in rows:
        label = row["label"]
        if label not in _SCORABLE_LABELS:
            continue
        expected_positive = label == "correct_match"
        selected = row[policy][candidate_field]
        predicted_positive = selected == row["candidate_global_index"]
        tier = str(row[policy]["tier"])
        if expected_positive and predicted_positive:
            tp += 1
            tier_counts[tier]["true_positive"] += 1
        elif expected_positive:
            fn += 1
            tier_counts[tier]["false_negative"] += 1
            rank = row[policy].get("reviewed_candidate_rank")
            if isinstance(rank, int):
                best_ranks.append(rank)
        elif predicted_positive:
            fp += 1
            tier_counts[tier]["false_positive"] += 1
        else:
            tn += 1
            tier_counts[tier]["true_negative"] += 1
    positive_count = tp + fn
    by_tier = {}
    for tier, counts in sorted(tier_counts.items()):
        tier_tp = counts["true_positive"]
        tier_fp = counts["false_positive"]
        by_tier[tier] = {
            **dict(sorted(counts.items())),
            "accepted_precision": _rate(tier_tp, tier_tp + tier_fp),
            "positive_capture_rate": _rate(tier_tp, positive_count),
        }
    return {
        "reviewed_pair_count": tp + fp + fn + tn,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "by_selected_tier": by_tier,
        "best_candidate_rank_for_missed_positive": {
            "reviewed_count": len(best_ranks),
            "mean_rank": (
                round(sum(best_ranks) / len(best_ranks), 4) if best_ranks else None
            ),
            "rank_one_count": sum(rank == 1 for rank in best_ranks),
        },
    }


def _candidate_recall_metrics(
    rows: list[dict[str, Any]], *, policy: str, retained_limit: int
) -> dict[str, Any]:
    positives = [row for row in rows if row["label"] == "correct_match"]
    ranks = [row[policy].get("reviewed_candidate_rank") for row in positives]
    denominator = len(positives)
    return {
        "labeled_positive_count": denominator,
        "rank_1": _rate(sum(rank == 1 for rank in ranks), denominator),
        "rank_3": _rate(
            sum(isinstance(rank, int) and rank <= 3 for rank in ranks), denominator
        ),
        "retained_limit": retained_limit,
        "at_retained_limit": _rate(
            sum(isinstance(rank, int) and rank <= retained_limit for rank in ranks),
            denominator,
        ),
        "no_ranked_candidate_count": sum(rank is None for rank in ranks),
    }


def _paper_recall_summary(
    rows: list[dict[str, Any]], *, policy: str, candidate_field: str
) -> dict[str, Any]:
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["label"] == "correct_match":
            by_paper[row["paper_id"]].append(row)
    per_paper = {
        paper_id: {
            "labeled_positive_count": len(items),
            "recall": _rate(
                sum(
                    item[policy][candidate_field] == item["candidate_global_index"]
                    for item in items
                ),
                len(items),
            ),
        }
        for paper_id, items in sorted(by_paper.items())
    }
    paper_ids = sorted(by_paper)
    bootstrap_values: list[float] = []
    if paper_ids:
        generator = random.Random(0)
        for _ in range(500):
            sampled = [generator.choice(paper_ids) for _ in paper_ids]
            sampled_rows = [row for paper_id in sampled for row in by_paper[paper_id]]
            positives = len(sampled_rows)
            true_positives = sum(
                row[policy][candidate_field] == row["candidate_global_index"]
                for row in sampled_rows
            )
            bootstrap_values.append(true_positives / positives if positives else 0.0)
    bootstrap_values.sort()
    lower_index = int(0.025 * (len(bootstrap_values) - 1)) if bootstrap_values else 0
    upper_index = int(0.975 * (len(bootstrap_values) - 1)) if bootstrap_values else 0
    return {
        "by_paper": per_paper,
        "bootstrap": {
            "method": "paper_resampling_with_replacement",
            "seed": 0,
            "samples": len(bootstrap_values),
            "recall_95_percent_interval": (
                [
                    round(bootstrap_values[lower_index], 6),
                    round(bootstrap_values[upper_index], 6),
                ]
                if bootstrap_values
                else None
            ),
        },
    }


def _paper_comparison_against_legacy(
    rows: list[dict[str, Any]], *, challenger: str
) -> dict[str, Any]:
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["label"] == "correct_match":
            by_paper[row["paper_id"]].append(row)
    comparisons: dict[str, Any] = {}
    wins = ties = losses = 0
    material_losses: list[str] = []
    for paper_id, items in sorted(by_paper.items()):
        denominator = len(items)
        legacy_recall = (
            sum(
                row[LEGACY_POLICY_ID]["selected_candidate_global_index"]
                == row["candidate_global_index"]
                for row in items
            )
            / denominator
        )
        challenger_recall = (
            sum(
                row[challenger]["selected_candidate_global_index"]
                == row["candidate_global_index"]
                for row in items
            )
            / denominator
        )
        delta = challenger_recall - legacy_recall
        if delta > 0:
            wins += 1
        elif delta < 0:
            losses += 1
        else:
            ties += 1
        if denominator >= 5 and delta < -0.05:
            material_losses.append(paper_id)
        comparisons[paper_id] = {
            "labeled_positive_count": denominator,
            "legacy_recall": round(legacy_recall, 6),
            "challenger_recall": round(challenger_recall, 6),
            "recall_delta": round(delta, 6),
        }
    return {
        "win_count": wins,
        "tie_count": ties,
        "loss_count": losses,
        "material_loss_definition": "at_least_5_positives_and_recall_delta_below_-0.05",
        "material_loss_paper_ids": material_losses,
        "by_paper": comparisons,
    }


def _failure_slices(rows: list[dict[str, Any]], *, policy: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            "short_statement"
            if len(row["gold_excerpt"].split()) <= 12
            else "long_statement"
        ].append(row)
        groups[f"type:{row['reviewed_pair_type_agreement']}"].append(row)
        groups[f"tier:{row[policy]['tier']}"].append(row)
        for gate in row[policy].get("failed_gates", []):
            groups[f"failed_gate:{gate}"].append(row)
    return {
        name: {
            "reviewed_row_count": len(items),
            "selected_identity": _identity_metrics(items, policy=policy),
        }
        for name, items in sorted(groups.items())
    }


def _reviewed_type_agreement(
    source: GoldStatement,
    candidate: Candidate | None,
) -> str:
    if candidate is None:
        return "unavailable"
    return classify_statement_type_agreement(
        source.raw_statement_type,
        candidate.raw_statement_type,
    )


def _type_agreement_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(
        row["reviewed_pair_type_agreement"]
        for row in rows
        if row["label"] == "correct_match"
    )
    available = counts["exact"] + counts["alias_equivalent"] + counts["mismatch"]
    correct = counts["exact"] + counts["alias_equivalent"]
    return {
        "confirmed_identity_pair_count": sum(counts.values()),
        "available_type_count": available,
        "accuracy": _rate(correct, available),
        "counts": dict(sorted(counts.items())),
        "reason": (
            "gold_type_is_authoritative_after_pair_identity_was_human_confirmed"
        ),
    }


def _disagreement_slice(row: dict[str, Any], *, challenger: str) -> str:
    legacy = row[LEGACY_POLICY_ID]
    v1 = row[challenger]
    legacy_candidate = legacy["selected_candidate_global_index"]
    v1_candidate = v1["selected_candidate_global_index"]
    if legacy_candidate == v1_candidate:
        raise ValueError("disagreement slices require different selected candidates")
    if legacy_candidate is None and v1_candidate is not None:
        return "newly_accepted"
    if legacy_candidate is not None and v1_candidate is None:
        return "newly_rejected"
    return "changed_candidate"


def _disagreement_slices(
    rows: list[dict[str, Any]], *, challenger: str
) -> dict[str, Any]:
    sliced: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        sliced[_disagreement_slice(row, challenger=challenger)].append(row)
    return {
        name: {
            "count": len(items),
            "label_counts": dict(
                sorted(Counter(item["label"] for item in items).items())
            ),
            "representative_examples": items[:5],
        }
        for name, items in sorted(sliced.items())
    }


def _operating_rates(counts: Counter[str], *, policy: str) -> dict[str, Any]:
    if policy == LEGACY_POLICY_ID:
        total = sum(value for key, value in counts.items() if key.startswith("result:"))
    else:
        total = sum(
            value for key, value in counts.items() if key.startswith("identity:")
        )
    ambiguous = counts["ambiguous"]
    retained = (
        total - counts["recovery:none"]
        if policy == LEGACY_POLICY_ID
        else counts["index_eligible"]
    )
    selected = (
        total - counts["recovery:none"]
        if policy == LEGACY_POLICY_ID
        else counts["identity_selected"]
    )
    confirmed = selected if policy == LEGACY_POLICY_ID else counts["identity_confirmed"]
    payload: dict[str, Any] = {
        "statement_count": total,
        "ambiguous_count": ambiguous,
        "ambiguous_rate": _rate(ambiguous, total),
        "index_eligible_count": retained,
        "index_eligible_rate": _rate(retained, total),
        "selected_identity_count": selected,
        "selected_identity_rate": _rate(selected, total),
        "confirmed_identity_count": confirmed,
        "confirmed_identity_rate": _rate(confirmed, total),
        "reported_candidate_count": counts["reported_candidate"],
        "reported_candidate_rate": _rate(counts["reported_candidate"], total),
        "estimated_context_token_count": counts["estimated_context_tokens"],
        "context_token_estimator": "whitespace_tokens_in_full_retained_candidate_text",
    }
    if policy == LEGACY_POLICY_ID:
        payload["historical_recovery"] = {
            "primary_match_count": counts["recovery:primary_monotonic"],
            "reorder_recovery_count": counts["recovery:reorder_recovery"],
            "unaccepted_count": counts["recovery:none"],
        }
    return payload


def build_side_by_side_evaluation(
    papers: list[EvaluationPaper],
    reviewed_pairs: list[ReviewedPair],
    *,
    input_provenance: dict[str, Any] | None = None,
    v1_profile: EvidenceV1PolicyProfile = EVIDENCE_V1_BASELINE_PROFILE,
) -> dict[str, Any]:
    """Compare policies on reviewed candidate pairs and honest proxy counts."""

    challenger = v1_profile.profile_id
    reviews_by_paper: dict[str, list[ReviewedPair]] = defaultdict(list)
    for review in reviewed_pairs:
        reviews_by_paper[review.paper_id].append(review)
    rows: list[dict[str, Any]] = []
    policy_counts: dict[str, Counter[str]] = {
        LEGACY_POLICY_ID: Counter(),
        challenger: Counter(),
    }
    for paper in papers:
        reviews = reviews_by_paper.get(paper.paper_id)
        if not reviews:
            continue
        legacy = compare_paper(
            paper.gold,
            paper.candidates,
            _LEGACY_EVALUATION_THRESHOLDS,
            lookahead=_LEGACY_EVALUATION_LOOKAHEAD,
            selection=_LEGACY_EVALUATION_SELECTION,
            reorder_recovery=_LEGACY_EVALUATION_REORDER_RECOVERY,
            accept_covered=_LEGACY_EVALUATION_ACCEPT_COVERED,
            include_diagnostics=True,
        )
        v1 = compare_paper_v1(
            paper.gold,
            paper.candidates,
            profile=v1_profile,
            collect_diagnostics=True,
        )
        legacy_by_gold = {match.gold_index: match for match in legacy}
        v1_by_gold = {match.gold_index: match for match in v1}
        gold_by_index = {item.index: item for item in paper.gold}
        candidate_by_index = {item.global_index: item for item in paper.candidates}
        for match in legacy:
            policy_counts[LEGACY_POLICY_ID][f"result:{match.result}"] += 1
            if match.result not in {"matched", "covered"}:
                recovery = "none"
            elif match.reason == "matched_second_pass_reorder":
                recovery = "reorder_recovery"
            else:
                recovery = "primary_monotonic"
            policy_counts[LEGACY_POLICY_ID][f"recovery:{recovery}"] += 1
            selected_legacy = _selected_legacy_candidate(match)
            if selected_legacy is not None and selected_legacy in candidate_by_index:
                policy_counts[LEGACY_POLICY_ID]["reported_candidate"] += 1
                policy_counts[LEGACY_POLICY_ID]["estimated_context_tokens"] += len(
                    candidate_by_index[selected_legacy].statement_raw.split()
                )
        for match in v1:
            policy_counts[challenger][f"identity:{match.identity}"] += 1
            policy_counts[challenger][f"completeness:{match.completeness}"] += 1
            policy_counts[challenger][f"type_agreement:{match.type_agreement}"] += 1
            policy_counts[challenger][
                "index_eligible" if match.index_eligible else "not_retained"
            ] += 1
            policy_counts[challenger][
                "identity_selected" if match.identity_selected else "not_selected"
            ] += 1
            policy_counts[challenger][
                "identity_confirmed" if match.identity_confirmed else "not_confirmed"
            ] += 1
            if match.decision_status == "ambiguous":
                policy_counts[challenger]["ambiguous"] += 1
            if match.best_candidate is None:
                policy_counts[challenger]["unreported_candidate"] += 1
            else:
                policy_counts[challenger]["reported_candidate"] += 1
            if match.index_eligible and match.best_candidate is not None:
                retained_candidate = candidate_by_index.get(
                    match.best_candidate.global_index
                )
                if retained_candidate is not None:
                    policy_counts[challenger]["estimated_context_tokens"] += len(
                        retained_candidate.statement_raw.split()
                    )

        for review in reviews:
            legacy_match = legacy_by_gold.get(review.gold_index)
            v1_match = v1_by_gold.get(review.gold_index)
            if legacy_match is None or v1_match is None:
                continue
            source = gold_by_index[review.gold_index]
            reviewed_candidate = candidate_by_index.get(review.candidate_global_index)
            legacy_candidate = _selected_legacy_candidate(legacy_match)
            v1_candidate = (
                v1_match.best_candidate.global_index
                if v1_match.identity_selected and v1_match.best_candidate
                else None
            )
            v1_confirmed_candidate = (
                v1_match.best_candidate.global_index
                if v1_match.identity_confirmed and v1_match.best_candidate
                else None
            )
            v1_retained_candidate = (
                v1_match.best_candidate.global_index
                if v1_match.index_eligible and v1_match.best_candidate
                else None
            )
            rows.append(
                {
                    "case_id": review.case_id,
                    "paper_id": review.paper_id,
                    "gold_index": review.gold_index,
                    "candidate_global_index": review.candidate_global_index,
                    "label": review.label,
                    "gold_excerpt": clip_text(source.content_raw),
                    "reviewed_candidate_excerpt": (
                        clip_text(reviewed_candidate.statement_raw)
                        if reviewed_candidate
                        else None
                    ),
                    "reviewed_pair_type_agreement": _reviewed_type_agreement(
                        source,
                        reviewed_candidate,
                    ),
                    LEGACY_POLICY_ID: {
                        "selected_candidate_global_index": legacy_candidate,
                        "confirmed_candidate_global_index": legacy_candidate,
                        "retained_candidate_global_index": legacy_candidate,
                        "accepted": legacy_candidate is not None,
                        "tier": _legacy_tier(legacy_match),
                        "recovered": legacy_match.reason
                        == "matched_second_pass_reorder",
                        "reviewed_candidate_rank": (
                            1
                            if legacy_match.best_same_type_candidate
                            and legacy_match.best_same_type_candidate.global_index
                            == review.candidate_global_index
                            else None
                        ),
                    },
                    challenger: {
                        "selected_candidate_global_index": v1_candidate,
                        "confirmed_candidate_global_index": v1_confirmed_candidate,
                        "retained_candidate_global_index": v1_retained_candidate,
                        "index_eligible": v1_match.index_eligible,
                        "identity_selected": v1_match.identity_selected,
                        "identity_confirmed": v1_match.identity_confirmed,
                        "tier": (
                            v1_match.best_candidate.evidence.tier
                            if v1_match.best_candidate
                            else "none"
                        ),
                        "reviewed_candidate_rank": _candidate_rank_v1(
                            v1_match,
                            review.candidate_global_index,
                        ),
                        "failed_gates": (
                            list(v1_match.best_candidate.evidence.failed_gates)
                            if v1_match.best_candidate
                            else []
                        ),
                        "other_assignment_gold_index": (
                            v1_match.best_candidate.other_assignment_gold_index
                            if v1_match.best_candidate
                            else None
                        ),
                    },
                }
            )

    disagreements = [
        row
        for row in rows
        if row[LEGACY_POLICY_ID]["selected_candidate_global_index"]
        != row[challenger]["selected_candidate_global_index"]
    ]
    label_counts = Counter(row["label"] for row in rows)
    type_metrics = _type_agreement_metrics(rows)
    requested_paper_ids = {item.paper_id for item in reviewed_pairs}
    evaluated_paper_ids = {item.paper_id for item in papers}
    operating_rates = {
        policy: _operating_rates(counts, policy=policy)
        for policy, counts in policy_counts.items()
    }
    legacy_retained = operating_rates[LEGACY_POLICY_ID]["index_eligible_count"]
    challenger_retained = operating_rates[challenger]["index_eligible_count"]
    operating_rates[challenger]["index_growth_relative_to_legacy"] = _rate(
        challenger_retained - legacy_retained,
        legacy_retained,
    )
    operating_rates[challenger]["additional_index_entries_vs_legacy"] = (
        challenger_retained - legacy_retained
    )
    paper_count = len(evaluated_paper_ids)
    operating_rates[challenger]["additional_index_entries_per_paper"] = _rate(
        challenger_retained - legacy_retained,
        paper_count,
    )
    legacy_context_tokens = operating_rates[LEGACY_POLICY_ID][
        "estimated_context_token_count"
    ]
    challenger_context_tokens = operating_rates[challenger][
        "estimated_context_token_count"
    ]
    operating_rates[challenger]["additional_context_tokens_vs_legacy"] = (
        challenger_context_tokens - legacy_context_tokens
    )
    operating_rates[challenger]["additional_context_tokens_per_paper"] = _rate(
        challenger_context_tokens - legacy_context_tokens,
        paper_count,
    )
    challenger_selected = _identity_metrics(rows, policy=challenger)
    return {
        "schema_version": EVIDENCE_V1_EVALUATION_SCHEMA_VERSION,
        "verifier_report_schema_version": EVIDENCE_V1_SCHEMA_VERSION,
        "policies": [LEGACY_POLICY_ID, challenger],
        "policy_configurations": _policy_configurations(v1_profile),
        "input_provenance": input_provenance or {},
        "input_manifest": _evaluation_manifest(papers, reviewed_pairs),
        "evaluation_coverage": {
            "requested_paper_count": len(requested_paper_ids),
            "evaluated_paper_count": len(evaluated_paper_ids),
            "skipped_paper_count": len(requested_paper_ids - evaluated_paper_ids),
            "skipped_paper_ids": sorted(requested_paper_ids - evaluated_paper_ids),
            "requested_reviewed_row_count": len(reviewed_pairs),
            "evaluated_reviewed_row_count": len(rows),
            "skipped_reviewed_row_count": len(reviewed_pairs) - len(rows),
        },
        "reviewed_row_count": len(rows),
        "review_label_counts": dict(sorted(label_counts.items())),
        "labeled_metrics": {
            LEGACY_POLICY_ID: {
                "identity": _identity_metrics(rows, policy=LEGACY_POLICY_ID),
                "selected_identity": _identity_metrics(rows, policy=LEGACY_POLICY_ID),
                "confirmed_identity": _identity_metrics(
                    rows,
                    policy=LEGACY_POLICY_ID,
                    candidate_field="confirmed_candidate_global_index",
                ),
                "index_eligible": _identity_metrics(
                    rows,
                    policy=LEGACY_POLICY_ID,
                    candidate_field="retained_candidate_global_index",
                ),
                "candidate_recall_at_k": _candidate_recall_metrics(
                    rows,
                    policy=LEGACY_POLICY_ID,
                    retained_limit=1,
                ),
                "paper_level_selected_recall": _paper_recall_summary(
                    rows,
                    policy=LEGACY_POLICY_ID,
                    candidate_field="selected_candidate_global_index",
                ),
                "harmful_wrong_identity_rate": _rate(
                    _identity_metrics(rows, policy=LEGACY_POLICY_ID)["false_positive"],
                    _identity_metrics(rows, policy=LEGACY_POLICY_ID)[
                        "reviewed_pair_count"
                    ],
                ),
                "completeness": {
                    "labeled_count": 0,
                    "precision": None,
                    "recall": None,
                    "reason": "historical_pair_labels_do_not_label_completeness",
                },
                "truncation_direction": {
                    "labeled_count": 0,
                    "accuracy": None,
                    "reason": "historical_pair_labels_do_not_label_truncation_direction",
                },
                "type_agreement": type_metrics,
            },
            challenger: {
                "identity": _identity_metrics(rows, policy=challenger),
                "selected_identity": _identity_metrics(rows, policy=challenger),
                "confirmed_identity": _identity_metrics(
                    rows,
                    policy=challenger,
                    candidate_field="confirmed_candidate_global_index",
                ),
                "index_eligible": _identity_metrics(
                    rows,
                    policy=challenger,
                    candidate_field="retained_candidate_global_index",
                ),
                "candidate_recall_at_k": _candidate_recall_metrics(
                    rows,
                    policy=challenger,
                    retained_limit=DEFAULT_DIAGNOSTIC_ALTERNATIVE_LIMIT + 1,
                ),
                "paper_level_selected_recall": _paper_recall_summary(
                    rows,
                    policy=challenger,
                    candidate_field="selected_candidate_global_index",
                ),
                "paper_comparison_against_legacy": _paper_comparison_against_legacy(
                    rows, challenger=challenger
                ),
                "harmful_wrong_identity_rate": _rate(
                    challenger_selected["false_positive"],
                    challenger_selected["reviewed_pair_count"],
                ),
                "failure_slices": _failure_slices(rows, policy=challenger),
                "completeness": {
                    "labeled_count": 0,
                    "precision": None,
                    "recall": None,
                    "reason": "historical_pair_labels_do_not_label_completeness",
                },
                "truncation_direction": {
                    "labeled_count": 0,
                    "accuracy": None,
                    "reason": "historical_pair_labels_do_not_label_truncation_direction",
                },
                "type_agreement": type_metrics,
            },
        },
        "proxy_counts": {
            policy: dict(sorted(counts.items()))
            for policy, counts in policy_counts.items()
        },
        "operating_rates": operating_rates,
        "disagreement_count": len(disagreements),
        "disagreement_slices": _disagreement_slices(
            disagreements, challenger=challenger
        ),
    }


def validate_paper_disjoint_splits(
    train_papers: list[EvaluationPaper], evaluation_papers: list[EvaluationPaper]
) -> None:
    train_ids = {paper.paper_id for paper in train_papers}
    evaluation_ids = {paper.paper_id for paper in evaluation_papers}
    overlap = sorted(train_ids & evaluation_ids)
    if overlap:
        raise ValueError(
            "train and evaluation splits must be paper-disjoint; overlap: "
            + ", ".join(overlap)
        )


def build_policy_sweep_evaluation(
    papers: list[EvaluationPaper],
    reviewed_pairs: list[ReviewedPair],
    *,
    profiles: tuple[EvidenceV1PolicyProfile, ...] | None = None,
    split_name: str,
    input_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a deterministic, bounded set of semantic policy hypotheses."""

    selected_profiles = profiles or recall_policy_profiles()
    profile_ids = [profile.profile_id for profile in selected_profiles]
    if len(profile_ids) != len(set(profile_ids)):
        raise ValueError("policy sweep profile IDs must be unique")
    semantic_hashes = [profile.semantic_hash for profile in selected_profiles]
    if len(semantic_hashes) != len(set(semantic_hashes)):
        raise ValueError("policy sweep profiles must have distinct semantics")
    runs: dict[str, Any] = {}
    legacy_metrics: dict[str, Any] | None = None
    legacy_operating: dict[str, Any] | None = None
    for profile in selected_profiles:
        report = build_side_by_side_evaluation(
            papers,
            reviewed_pairs,
            input_provenance=input_provenance,
            v1_profile=profile,
        )
        legacy_metrics = legacy_metrics or report["labeled_metrics"][LEGACY_POLICY_ID]
        legacy_operating = (
            legacy_operating or report["operating_rates"][LEGACY_POLICY_ID]
        )
        runs[profile.profile_id] = {
            "policy_configuration": report["policy_configurations"][profile.profile_id],
            "labeled_metrics": report["labeled_metrics"][profile.profile_id],
            "operating_rates": report["operating_rates"][profile.profile_id],
            "disagreement_count_vs_legacy": report["disagreement_count"],
            "bounded_disagreement_sample": report["disagreement_slices"],
        }
    payload = {
        "schema_version": "statement-verifier-policy-sweep-v1",
        "split_name": split_name,
        "optimization_objective": "recall_first_with_safety_and_resource_guardrails",
        "profile_order": profile_ids,
        "input_provenance": input_provenance or {},
        "input_manifest": _evaluation_manifest(papers, reviewed_pairs),
        "label_semantics": {
            "unlabeled_pairs_are_negatives": False,
            "scorable_labels": sorted(_SCORABLE_LABELS),
            "retention_precision": None,
            "retention_precision_reason": (
                "reviewed pair labels do not cover every retained extracted statement"
            ),
        },
        "legacy_baseline": {
            "policy_id": LEGACY_POLICY_ID,
            "labeled_metrics": legacy_metrics,
            "operating_rates": legacy_operating,
        },
        "runs": runs,
    }
    payload["semantic_sha256"] = canonical_json_sha256(payload, ensure_ascii=False)
    return payload


def build_paper_disjoint_policy_sweep(
    *,
    train_papers: list[EvaluationPaper],
    train_reviewed_pairs: list[ReviewedPair],
    evaluation_papers: list[EvaluationPaper],
    evaluation_reviewed_pairs: list[ReviewedPair],
    profiles: tuple[EvidenceV1PolicyProfile, ...] | None = None,
) -> dict[str, Any]:
    validate_paper_disjoint_splits(train_papers, evaluation_papers)
    selected_profiles = profiles or recall_policy_profiles()
    return {
        "schema_version": "statement-verifier-paper-disjoint-sweep-v1",
        "train": build_policy_sweep_evaluation(
            train_papers,
            train_reviewed_pairs,
            profiles=selected_profiles,
            split_name="train",
        ),
        "evaluation": build_policy_sweep_evaluation(
            evaluation_papers,
            evaluation_reviewed_pairs,
            profiles=selected_profiles,
            split_name="paper_disjoint_evaluation",
        ),
        "paper_overlap": [],
    }


def load_reviewed_pairs(path: Path) -> list[ReviewedPair]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            ReviewedPair(
                case_id=row["case_id"],
                paper_id=row["paper_id"],
                gold_index=int(row["gold_index"]),
                candidate_global_index=int(row["candidate_global_index"]),
                label=row["label"],
            )
            for row in csv.DictReader(handle)
            if row.get("label")
            and row.get("gold_index")
            and row.get("candidate_global_index")
        ]


def load_evaluation_papers(
    *,
    data_dir: Path,
    processed_dir: Path,
    model: str,
    paper_ids: set[str],
) -> list[EvaluationPaper]:
    papers: list[EvaluationPaper] = []
    for statements_path in find_all_statements_files(data_dir):
        paper_id = statements_path.parent.name
        if paper_id not in paper_ids:
            continue
        llm_output_dir = find_llm_output_dir(processed_dir, paper_id)
        if llm_output_dir is None:
            continue
        model_dir = llm_output_dir / sanitize_model_name(model)
        if not model_dir.is_dir():
            continue
        candidates, parse_errors, file_count, warnings = load_candidates([model_dir])
        if parse_errors:
            continue
        papers.append(
            EvaluationPaper(
                paper_id=paper_id,
                gold=load_gold_statements(statements_path),
                candidates=candidates,
                candidate_file_count=file_count,
                parse_warning_count=len(warnings),
            )
        )
    return papers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run labeled legacy-2026 versus evidence-v1 verifier evaluation."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--processed-dir", type=Path, default=DEFAULT_PROCESSED_OUTPUT_ROOT
    )
    parser.add_argument("--model", default="GLM-5")
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument(
        "--v1-profile",
        action="append",
        choices=[profile.profile_id for profile in recall_policy_profiles()],
        help=(
            "Named complete profile to evaluate; repeat for a bounded sweep. "
            "Defaults to the immutable evidence-v1 baseline."
        ),
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Evaluate every built-in hypothesis-led recall profile.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_REPORTS_ROOT
        / "statement_verifier"
        / "evidence-v1"
        / "labeled_side_by_side.json",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    reviews = load_reviewed_pairs(args.labels_csv)
    papers = load_evaluation_papers(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        model=args.model,
        paper_ids={review.paper_id for review in reviews},
    )
    provenance = {
        "data_dir": str(args.data_dir),
        "processed_dir": str(args.processed_dir),
        "model": args.model,
        "labels_csv": str(args.labels_csv),
        "labels_csv_sha256": hashlib.sha256(args.labels_csv.read_bytes()).hexdigest(),
        "paper_count": len(papers),
    }
    if args.sweep or (args.v1_profile and len(args.v1_profile) > 1):
        selected = (
            recall_policy_profiles()
            if args.sweep
            else tuple(policy_profile_by_id(item) for item in args.v1_profile)
        )
        report = build_policy_sweep_evaluation(
            papers,
            reviews,
            profiles=selected,
            split_name="caller_supplied",
            input_provenance=provenance,
        )
    else:
        profile = policy_profile_by_id(
            args.v1_profile[0]
            if args.v1_profile
            else EVIDENCE_V1_BASELINE_PROFILE.profile_id
        )
        report = build_side_by_side_evaluation(
            papers,
            reviews,
            input_provenance=provenance,
            v1_profile=profile,
        )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote V1 evaluation: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EVALUATION_CORPUS_HASH_SCHEMA_VERSION",
    "EVIDENCE_V1_EVALUATION_SCHEMA_VERSION",
    "EvaluationPaper",
    "REVIEWED_PAIRS_HASH_SCHEMA_VERSION",
    "ReviewedPair",
    "build_paper_disjoint_policy_sweep",
    "build_policy_sweep_evaluation",
    "build_side_by_side_evaluation",
    "evaluation_corpus_payload_v1",
    "evaluation_corpus_sha256_v1",
    "load_evaluation_papers",
    "load_reviewed_pairs",
    "serialize_evaluation_corpus_v1",
    "validate_paper_disjoint_splits",
]
