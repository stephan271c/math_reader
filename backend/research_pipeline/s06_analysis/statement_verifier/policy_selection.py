"""Recall-first research-policy selection and promotion guardrails."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .v1 import LEGACY_POLICY_ID


POLICY_SELECTION_SCHEMA_VERSION = "statement-verifier-policy-selection-v1"


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _compact_identity_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metrics[key]
        for key in (
            "reviewed_pair_count",
            "scorable_row_count",
            "true_positive",
            "false_positive",
            "false_negative",
            "precision",
            "recall",
        )
        if key in metrics
    }


def _compact_policy_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    paper_comparison = metrics["paper_comparison_against_legacy"]
    paper_recall = metrics["paper_level_selected_recall"]
    by_paper = paper_recall["by_paper"]
    macro_recall = (
        sum(values["recall"] for values in by_paper.values()) / len(by_paper)
        if by_paper
        else None
    )
    return {
        "selected_identity": _compact_identity_metrics(metrics["selected_identity"]),
        "confirmed_identity": _compact_identity_metrics(metrics["confirmed_identity"]),
        "index_eligible": _compact_identity_metrics(metrics["index_eligible"]),
        "candidate_recall_at_k": metrics["candidate_recall_at_k"],
        "harmful_wrong_identity_rate": metrics["harmful_wrong_identity_rate"],
        "paper_level_selected_recall": {
            "labeled_paper_count": len(by_paper),
            "micro_recall": metrics["selected_identity"]["recall"],
            "macro_recall": round(macro_recall, 6)
            if macro_recall is not None
            else None,
            "bootstrap": paper_recall["bootstrap"],
        },
        "paper_comparison_against_legacy": {
            key: paper_comparison[key]
            for key in (
                "win_count",
                "tie_count",
                "loss_count",
                "material_loss_definition",
                "material_loss_paper_ids",
            )
        },
        "failure_slices": {
            name: {
                "reviewed_row_count": values["reviewed_row_count"],
                "selected_identity": _compact_identity_metrics(
                    values["selected_identity"]
                ),
            }
            for name, values in sorted(metrics["failure_slices"].items())
        },
    }


def evaluate_promotion_gate(
    report: dict[str, Any], *, challenger: str
) -> dict[str, Any]:
    """Evaluate recall first; precision and bounded growth are guardrails."""

    legacy_metrics = report["labeled_metrics"][LEGACY_POLICY_ID]["selected_identity"]
    challenger_metrics = report["labeled_metrics"][challenger]["selected_identity"]
    challenger_details = report["labeled_metrics"][challenger]
    confirmed_metrics = challenger_details["confirmed_identity"]
    paper_comparison = challenger_details["paper_comparison_against_legacy"]
    legacy_operating = report["operating_rates"][LEGACY_POLICY_ID]
    challenger_operating = report["operating_rates"][challenger]

    recall_non_regression = (
        challenger_metrics["recall"] is not None
        and legacy_metrics["recall"] is not None
        and challenger_metrics["recall"] >= legacy_metrics["recall"]
    )
    paper_non_regression = not paper_comparison["material_loss_paper_ids"]
    recall_gate_passed = recall_non_regression and paper_non_regression

    selected_precision_guardrail = (
        challenger_metrics["precision"] is not None
        and legacy_metrics["precision"] is not None
        and challenger_metrics["precision"] >= legacy_metrics["precision"]
    )
    selected_wrong_identity_rate = challenger_details["harmful_wrong_identity_rate"]
    legacy_wrong_identity_rate = report["labeled_metrics"][LEGACY_POLICY_ID][
        "harmful_wrong_identity_rate"
    ]
    confirmed_wrong_identity_rate = (
        confirmed_metrics["false_positive"] / confirmed_metrics["reviewed_pair_count"]
    )
    confirmed_identity_guardrail = (
        confirmed_wrong_identity_rate <= legacy_wrong_identity_rate
    )
    one_retained_per_statement_guardrail = (
        challenger_operating["index_eligible_count"]
        <= challenger_operating["statement_count"]
    )
    context_growth_guardrail = (
        challenger_operating["additional_context_tokens_vs_legacy"]
        <= legacy_operating["estimated_context_token_count"]
    )
    guardrails_passed = all(
        (
            selected_precision_guardrail,
            confirmed_identity_guardrail,
            one_retained_per_statement_guardrail,
            context_growth_guardrail,
        )
    )

    if not recall_gate_passed:
        status = "recall_gate_failed"
    elif not guardrails_passed:
        status = "recall_gate_passed_but_guardrail_failed"
    else:
        status = "ready_for_separate_rollout_review"
    return {
        "status": status,
        "recall_gate": {
            "passed": recall_gate_passed,
            "aggregate_non_regression": recall_non_regression,
            "legacy_recall": legacy_metrics["recall"],
            "challenger_recall": challenger_metrics["recall"],
            "paper_non_regression": paper_non_regression,
            "paper_win_tie_loss": [
                paper_comparison["win_count"],
                paper_comparison["tie_count"],
                paper_comparison["loss_count"],
            ],
            "material_loss_paper_ids": paper_comparison["material_loss_paper_ids"],
        },
        "guardrails": {
            "passed": guardrails_passed,
            "selected_precision_not_below_legacy": {
                "passed": selected_precision_guardrail,
                "legacy": legacy_metrics["precision"],
                "challenger": challenger_metrics["precision"],
            },
            "automatic_confirmed_wrong_identity_rate_not_above_legacy": {
                "passed": confirmed_identity_guardrail,
                "legacy": legacy_wrong_identity_rate,
                "challenger_confirmed": round(confirmed_wrong_identity_rate, 6),
                "challenger_selected_reported_for_monitoring": (
                    selected_wrong_identity_rate
                ),
                "false_positive_counts": {
                    "legacy": legacy_metrics["false_positive"],
                    "challenger_selected": challenger_metrics["false_positive"],
                    "challenger_confirmed": confirmed_metrics["false_positive"],
                },
                "justification": (
                    "only confirmed identities cross the reference adapter; selected "
                    "precision separately prevents a broader attachment-error regression"
                ),
            },
            "at_most_one_retained_candidate_per_gold_statement": {
                "passed": one_retained_per_statement_guardrail,
                "retained": challenger_operating["index_eligible_count"],
                "gold_statements": challenger_operating["statement_count"],
            },
            "additional_context_not_greater_than_existing_legacy_context": {
                "passed": context_growth_guardrail,
                "additional_estimated_tokens": challenger_operating[
                    "additional_context_tokens_vs_legacy"
                ],
                "legacy_estimated_tokens": legacy_operating[
                    "estimated_context_token_count"
                ],
            },
        },
    }


def build_policy_selection_report(
    *,
    train_report: dict[str, Any],
    confirmation_report: dict[str, Any],
    challenger: str,
    original_v1_baseline: dict[str, Any],
    development_frontier: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a compact deterministic selection record from fixed-policy runs."""

    train_papers = set(
        train_report["labeled_metrics"][challenger]["paper_level_selected_recall"][
            "by_paper"
        ]
    )
    confirmation_papers = set(
        confirmation_report["labeled_metrics"][challenger][
            "paper_level_selected_recall"
        ]["by_paper"]
    )
    overlap = sorted(train_papers & confirmation_papers)
    if overlap:
        raise ValueError(
            "train and confirmation reports are not paper-disjoint: "
            + ", ".join(overlap)
        )
    if challenger not in train_report["policies"]:
        raise ValueError(f"train report does not contain challenger {challenger}")
    if challenger not in confirmation_report["policies"]:
        raise ValueError(
            f"confirmation report does not contain challenger {challenger}"
        )
    gate = evaluate_promotion_gate(confirmation_report, challenger=challenger)
    disagreement_samples = confirmation_report.get("disagreement_slices", {})
    review_queue = [
        example
        for slice_name in ("newly_accepted", "changed_candidate", "newly_rejected")
        for example in disagreement_samples.get(slice_name, {}).get(
            "representative_examples", []
        )
        if not example[challenger].get("identity_confirmed")
    ][:10]
    payload = {
        "schema_version": POLICY_SELECTION_SCHEMA_VERSION,
        "selected_research_policy_id": challenger,
        "production_default_changed": False,
        "selection_objective": "recall_first_with_safety_and_resource_guardrails",
        "selected_policy_configuration": confirmation_report["policy_configurations"][
            challenger
        ],
        "train": {
            "input_provenance": train_report["input_provenance"],
            "input_manifest": train_report["input_manifest"],
            "evaluation_coverage": train_report["evaluation_coverage"],
            "review_label_counts": train_report["review_label_counts"],
            "metrics": _compact_policy_metrics(
                train_report["labeled_metrics"][challenger]
            ),
            "diagnostic_proxy_counts": train_report["proxy_counts"][challenger],
            "operating_rates": train_report["operating_rates"][challenger],
        },
        "fresh_paper_disjoint_confirmation": {
            "input_provenance": confirmation_report["input_provenance"],
            "input_manifest": confirmation_report["input_manifest"],
            "evaluation_coverage": confirmation_report["evaluation_coverage"],
            "review_label_counts": confirmation_report["review_label_counts"],
            "metrics": _compact_policy_metrics(
                confirmation_report["labeled_metrics"][challenger]
            ),
            "diagnostic_proxy_counts": confirmation_report["proxy_counts"][challenger],
            "operating_rates": confirmation_report["operating_rates"][challenger],
            "paper_overlap_with_train": [],
        },
        "historical_original_v1_baseline": original_v1_baseline,
        "development_pareto_frontier": development_frontier,
        "promotion_gate": gate,
        "bounded_uncertain_review_queue": review_queue,
        "label_limitations": {
            "retention_precision_is_exhaustive": False,
            "completeness_labels_available": False,
            "truncation_direction_labels_available": False,
            "duplicate_slice_proxy": "ambiguous tie count",
            "note": (
                "reviewed pairs support identity scoring; unlabeled retained statements "
                "are not negatives, and selections below the confirmable evidence tiers "
                "remain unconfirmed"
            ),
        },
    }
    payload["semantic_sha256"] = _canonical_sha256(payload)
    return payload


__all__ = [
    "POLICY_SELECTION_SCHEMA_VERSION",
    "build_policy_selection_report",
    "evaluate_promotion_gate",
]
