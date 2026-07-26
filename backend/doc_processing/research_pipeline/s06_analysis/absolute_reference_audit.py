"""Caller-supplied comparison contract for absolute-reference policies.

This module does not discover or label a repository corpus. Callers must supply
observations plus stable corpus and policy identities through
``ProgrammaticAbsoluteReferenceAudit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

BaselineName = Literal[
    "legacy_score",
    "nearest_only",
    "author_first_locality",
    "staged_clustering",
    "preceding_only",
]

BASELINE_NAMES: tuple[BaselineName, ...] = (
    "legacy_score",
    "nearest_only",
    "author_first_locality",
    "staged_clustering",
    "preceding_only",
)

REVIEW_STRATA = frozenset(
    {
        "author_system_collision",
        "repeated_author_label",
        "extraction_duplicate",
        "restatement",
        "forward_reference",
        "equal_distance_tie",
        "missing_offsets",
        "self_candidate",
        "external_citation",
        "no_candidate",
    }
)
ABSOLUTE_REFERENCE_AUDIT_CONTRACT_VERSION = "absolute-reference-programmatic-audit-v1"


@dataclass(frozen=True, slots=True)
class BaselinePrediction:
    selected_index: int | None
    reason: str

    def __post_init__(self) -> None:
        if self.selected_index is not None and (
            isinstance(self.selected_index, bool)
            or not isinstance(self.selected_index, int)
            or self.selected_index < 0
        ):
            raise ValueError("prediction selected_index must be non-negative or null")
        if not self.reason:
            raise ValueError("prediction reason must be non-empty")


@dataclass(frozen=True, slots=True)
class DuplicateReferenceReviewRow:
    paper_id: str
    source_statement_index: int
    reference_raw: str
    candidate_indices: tuple[int, ...]
    semantic_clusters: tuple[tuple[int, ...], ...]
    gold_exact_index: int | None
    gold_equivalent_indices: tuple[int, ...]
    external_locator: bool
    strata: tuple[str, ...]
    predictions: Mapping[BaselineName, BaselinePrediction]
    tex_overlay_index: int | None = None
    labeled: bool = True

    def __post_init__(self) -> None:
        if not self.paper_id or not self.reference_raw:
            raise ValueError("review rows require paper_id and reference_raw")
        if (
            isinstance(self.source_statement_index, bool)
            or not isinstance(self.source_statement_index, int)
            or self.source_statement_index < 0
        ):
            raise ValueError("source_statement_index must be non-negative")
        candidates = tuple(sorted(set(self.candidate_indices)))
        if candidates != self.candidate_indices:
            raise ValueError("candidate_indices must be sorted and unique")
        flattened_clusters = tuple(
            index for cluster in self.semantic_clusters for index in cluster
        )
        if tuple(sorted(flattened_clusters)) != candidates:
            raise ValueError(
                "semantic_clusters must partition the complete candidate set"
            )
        if any(stratum not in REVIEW_STRATA for stratum in self.strata):
            raise ValueError("review row contains an unknown stratum")
        if set(self.predictions) != set(BASELINE_NAMES):
            raise ValueError("review row must contain every configured baseline")
        if not isinstance(self.labeled, bool):
            raise ValueError("review row labeled must be a boolean")
        gold_set = set(self.gold_equivalent_indices)
        if not self.labeled and (self.gold_exact_index is not None or gold_set):
            raise ValueError("unlabeled rows cannot contain gold targets")
        if self.external_locator:
            if self.gold_exact_index is not None or gold_set:
                raise ValueError("external locators cannot have internal gold targets")
        elif self.gold_exact_index is not None:
            if self.gold_exact_index not in gold_set:
                raise ValueError("gold exact index must be in the equivalence cluster")

    def to_payload(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "source_statement_index": self.source_statement_index,
            "reference_raw": self.reference_raw,
            "candidate_indices": list(self.candidate_indices),
            "semantic_clusters": [list(cluster) for cluster in self.semantic_clusters],
            "gold_exact_index": self.gold_exact_index,
            "gold_equivalent_indices": list(self.gold_equivalent_indices),
            "external_locator": self.external_locator,
            "labeled": self.labeled,
            "strata": list(self.strata),
            "tex_overlay_index": self.tex_overlay_index,
            "predictions": {
                name: {
                    "selected_index": prediction.selected_index,
                    "reason": prediction.reason,
                }
                for name, prediction in self.predictions.items()
            },
        }


def build_duplicate_candidate_review_set(
    rows: Sequence[DuplicateReferenceReviewRow],
) -> tuple[DuplicateReferenceReviewRow, ...]:
    """Retain hard duplicate/collision rows plus external/no-candidate controls."""

    selected = [
        row
        for row in rows
        if len(row.semantic_clusters) > 1
        or any(len(cluster) > 1 for cluster in row.semantic_clusters)
        or row.external_locator
        or "author_system_collision" in row.strata
        or "self_candidate" in row.strata
        or "no_candidate" in row.strata
    ]
    return tuple(
        sorted(
            selected,
            key=lambda row: (
                row.paper_id,
                row.source_statement_index,
                row.reference_raw,
            ),
        )
    )


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def evaluate_duplicate_reference_baselines(
    rows: Sequence[DuplicateReferenceReviewRow],
) -> dict[str, dict[str, Any]]:
    """Compare identity/locality baselines on exact and cluster-aware outcomes."""

    metrics: dict[str, dict[str, Any]] = {}
    for baseline in BASELINE_NAMES:
        exact_correct = 0
        exact_total = 0
        cluster_correct = 0
        cluster_total = 0
        wrong_edges = 0
        selected_total = 0
        useful_selected = 0
        useful_total = 0
        no_candidate = 0
        external_selected = 0
        external_total = 0
        candidate_recall_hits = 0
        candidate_recall_total = 0
        confirmed_correct = 0
        confirmed_total = 0
        by_reason: dict[str, list[int]] = {}

        for row in rows:
            prediction = row.predictions[baseline]
            selected = prediction.selected_index
            if not row.candidate_indices:
                no_candidate += 1
            if not row.labeled:
                continue
            if row.external_locator:
                external_total += 1
                external_selected += selected is not None
                correct = selected is None
            else:
                if row.gold_equivalent_indices:
                    candidate_recall_total += 1
                    candidate_recall_hits += bool(
                        set(row.candidate_indices) & set(row.gold_equivalent_indices)
                    )
                useful_total += bool(row.gold_equivalent_indices)
                useful_selected += (
                    bool(row.gold_equivalent_indices) and selected is not None
                )
                correct = selected in set(row.gold_equivalent_indices)
                if row.gold_equivalent_indices:
                    cluster_total += 1
                    cluster_correct += correct
                if row.gold_exact_index is not None:
                    exact_total += 1
                    exact_correct += selected == row.gold_exact_index
            if selected is not None:
                selected_total += 1
                wrong_edges += not correct
                confirmed_total += 1
                confirmed_correct += correct
            reason_counts = by_reason.setdefault(prediction.reason, [0, 0])
            reason_counts[1] += 1
            reason_counts[0] += correct

        metrics[baseline] = {
            "rows": len(rows),
            "exact_target_accuracy": _rate(exact_correct, exact_total),
            "semantic_cluster_accuracy": _rate(cluster_correct, cluster_total),
            "candidate_recall": _rate(
                candidate_recall_hits,
                candidate_recall_total,
            ),
            "confirmed_resolution_precision": _rate(
                confirmed_correct,
                confirmed_total,
            ),
            "wrong_edge_rate": _rate(wrong_edges, selected_total),
            "useful_coverage": _rate(useful_selected, useful_total),
            "no_candidate_rate": _rate(no_candidate, len(rows)),
            "external_false_link_rate": _rate(external_selected, external_total),
            "accuracy_by_decision_reason": {
                reason: {
                    "correct": counts[0],
                    "total": counts[1],
                    "accuracy": _rate(counts[0], counts[1]),
                }
                for reason, counts in sorted(by_reason.items())
            },
        }
    return metrics


@dataclass(frozen=True, slots=True)
class ProgrammaticAbsoluteReferenceAudit:
    """Reproducible identity for caller-supplied labeled observations."""

    corpus_id: str
    corpus_sha256: str
    policy_config_sha256: str
    rows: tuple[DuplicateReferenceReviewRow, ...]

    def __post_init__(self) -> None:
        if not self.corpus_id:
            raise ValueError("audit corpus_id must be non-empty")
        for field_name in ("corpus_sha256", "policy_config_sha256"):
            value = getattr(self, field_name)
            if len(value) != 64 or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise ValueError(f"audit {field_name} must be a lowercase SHA-256")

    def evaluate_payload(self) -> dict[str, Any]:
        review_rows = build_duplicate_candidate_review_set(self.rows)
        return {
            "contract_version": ABSOLUTE_REFERENCE_AUDIT_CONTRACT_VERSION,
            "input": {
                "corpus_id": self.corpus_id,
                "corpus_sha256": self.corpus_sha256,
                "policy_config_sha256": self.policy_config_sha256,
                "supplied_row_count": len(self.rows),
                "review_row_count": len(review_rows),
            },
            "metrics": evaluate_duplicate_reference_baselines(review_rows),
        }


__all__ = [
    "BASELINE_NAMES",
    "ABSOLUTE_REFERENCE_AUDIT_CONTRACT_VERSION",
    "REVIEW_STRATA",
    "BaselinePrediction",
    "DuplicateReferenceReviewRow",
    "ProgrammaticAbsoluteReferenceAudit",
    "build_duplicate_candidate_review_set",
    "evaluate_duplicate_reference_baselines",
]
