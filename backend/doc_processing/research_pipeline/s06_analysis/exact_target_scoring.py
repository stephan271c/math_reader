"""Representation-independent exact-target assignment accounting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Hashable, TypeVar


StatementIdentity = TypeVar("StatementIdentity", bound=Hashable)
CandidateIdentity = TypeVar("CandidateIdentity")


def rate(numerator: int, denominator: int) -> float | None:
    """Return one stable presentation rate without hiding an empty denominator."""

    return round(numerator / denominator, 6) if denominator else None


def wilson_interval(successes: int, total: int) -> list[float] | None:
    """Return the canonical 95% Wilson interval for one summed count pair."""

    if not total:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return [
        round(max(0.0, centre - half_width), 6),
        round(min(1.0, centre + half_width), 6),
    ]


@dataclass(frozen=True, slots=True)
class ExactTargetTruth:
    """Representation-independent reviewed truth for one statement identity."""

    exact_candidate_id: Hashable | None
    candidate_existence_exhaustive: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_existence_exhaustive, bool):
            raise TypeError("candidate-existence review flag must be boolean")

    @property
    def eligible(self) -> bool:
        return (
            self.exact_candidate_id is not None or self.candidate_existence_exhaustive
        )


@dataclass(frozen=True, slots=True)
class ExactTargetCounts:
    """Raw exact-target accounting; presentation is derived only from this value."""

    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    wrong_target: int = 0
    no_assignment: int = 0
    missing_assignment_record: int = 0
    reviewed: int = 0
    eligible: int = 0
    exact_target_truth: int = 0
    exhaustive_no_target_truth: int = 0
    assignment_record: int = 0
    reviewed_assignment: int = 0

    def __post_init__(self) -> None:
        values = tuple(getattr(self, item) for item in self.__dataclass_fields__)
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in values
        ):
            raise ValueError("exact-target counts must be non-negative integers")
        if (
            self.wrong_target > self.false_positive
            or self.wrong_target > self.false_negative
        ):
            raise ValueError("every wrong target must contribute one FP and one FN")
        if self.assignment_record + self.missing_assignment_record != self.eligible:
            raise ValueError("eligible truth must have an assignment or missing record")
        if self.exact_target_truth + self.exhaustive_no_target_truth != self.eligible:
            raise ValueError("eligible truth denominators are inconsistent")

    def __add__(self, other: ExactTargetCounts) -> ExactTargetCounts:
        if not isinstance(other, ExactTargetCounts):
            return NotImplemented
        return ExactTargetCounts(
            **{
                item: getattr(self, item) + getattr(other, item)
                for item in self.__dataclass_fields__
            }
        )

    @property
    def precision_denominator(self) -> int:
        return self.true_positive + self.false_positive

    @property
    def conditional_recall_denominator(self) -> int:
        return self.exact_target_truth

    def render(self) -> dict[str, int | float | list[float] | str | None]:
        precision = rate(self.true_positive, self.precision_denominator)
        recall = rate(self.true_positive, self.conditional_recall_denominator)
        f1 = None
        if precision is not None and recall is not None:
            f1 = (
                round(2 * precision * recall / (precision + recall), 6)
                if precision + recall
                else 0.0
            )
        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "wrong_target_count": self.wrong_target,
            "no_assignment_count": self.no_assignment,
            "missing_assignment_record_count": self.missing_assignment_record,
            "precision": precision,
            "precision_wilson_95": wilson_interval(
                self.true_positive, self.precision_denominator
            ),
            "conditional_matcher_recall": recall,
            "conditional_matcher_recall_wilson_95": wilson_interval(
                self.true_positive, self.conditional_recall_denominator
            ),
            "recall": recall,
            "f1": f1,
            "reviewed_wrong_link_rate": rate(
                self.false_positive, self.reviewed_assignment
            ),
            "wrong_target_semantics": "one_false_positive_and_one_false_negative",
            "missing_record_semantics": "one_false_negative_for_exact_target_truth",
        }


def sum_exact_target_counts(values: Iterable[ExactTargetCounts]) -> ExactTargetCounts:
    total = ExactTargetCounts()
    for value in values:
        total += value
    return total


def score_exact_targets(
    truths: Mapping[StatementIdentity, ExactTargetTruth],
    assignments: Mapping[StatementIdentity, CandidateIdentity | None],
    *,
    available_keys: Collection[StatementIdentity] | None = None,
) -> ExactTargetCounts:
    """Score exact targets once, including explicit missing-record availability."""

    available = set(assignments) if available_keys is None else set(available_keys)
    counts = Counter[str]()
    counts["reviewed"] = len(truths)
    for identity, truth in truths.items():
        if not truth.eligible:
            continue
        counts["eligible"] += 1
        if truth.exact_candidate_id is None:
            counts["exhaustive_no_target_truth"] += 1
        else:
            counts["exact_target_truth"] += 1
        if identity not in available:
            counts["missing_assignment_record"] += 1
            if truth.exact_candidate_id is not None:
                counts["false_negative"] += 1
            continue
        counts["assignment_record"] += 1
        predicted = assignments.get(identity)
        if truth.exact_candidate_id is None:
            if predicted is not None:
                counts["false_positive"] += 1
                counts["reviewed_assignment"] += 1
            continue
        if predicted == truth.exact_candidate_id:
            counts["true_positive"] += 1
            counts["reviewed_assignment"] += 1
        elif predicted is None:
            counts["false_negative"] += 1
            counts["no_assignment"] += 1
        else:
            counts["false_positive"] += 1
            counts["false_negative"] += 1
            counts["wrong_target"] += 1
            counts["reviewed_assignment"] += 1
    return ExactTargetCounts(
        **{name: counts[name] for name in ExactTargetCounts.__dataclass_fields__}
    )


@dataclass(frozen=True, slots=True)
class PairedCounts:
    """Raw paired correctness accounting for the same eligible truth universe."""

    both_correct: int = 0
    baseline_only_correct: int = 0
    challenger_only_correct: int = 0
    neither_correct: int = 0
    missing_baseline_record: int = 0
    missing_challenger_record: int = 0
    eligible: int = 0
    common_record: int = 0

    def __post_init__(self) -> None:
        values = tuple(getattr(self, item) for item in self.__dataclass_fields__)
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in values
        ):
            raise ValueError("paired counts must be non-negative integers")
        if (
            self.both_correct
            + self.baseline_only_correct
            + self.challenger_only_correct
            + self.neither_correct
            != self.common_record
        ):
            raise ValueError("paired common-record denominator is inconsistent")

    def __add__(self, other: PairedCounts) -> PairedCounts:
        if not isinstance(other, PairedCounts):
            return NotImplemented
        return PairedCounts(
            **{
                item: getattr(self, item) + getattr(other, item)
                for item in self.__dataclass_fields__
            }
        )

    @property
    def challenger_net_correct(self) -> int:
        return self.challenger_only_correct - self.baseline_only_correct

    def render(self) -> dict[str, int]:
        return {
            "exact_target_gold_count": self.eligible,
            "common_assignment_record_count": self.common_record,
            "missing_baseline_record_count": self.missing_baseline_record,
            "missing_challenger_record_count": self.missing_challenger_record,
            "both_correct": self.both_correct,
            "baseline_only_correct": self.baseline_only_correct,
            "challenger_only_correct": self.challenger_only_correct,
            "neither_correct": self.neither_correct,
            "challenger_net_correct": self.challenger_net_correct,
        }


def sum_paired_counts(values: Iterable[PairedCounts]) -> PairedCounts:
    total = PairedCounts()
    for value in values:
        total += value
    return total


def paired_exact_target_counts(
    truths: Mapping[StatementIdentity, ExactTargetTruth],
    baseline: Mapping[StatementIdentity, CandidateIdentity | None],
    challenger: Mapping[StatementIdentity, CandidateIdentity | None],
    *,
    baseline_available_keys: Collection[StatementIdentity] | None = None,
    challenger_available_keys: Collection[StatementIdentity] | None = None,
) -> PairedCounts:
    baseline_available = (
        set(baseline)
        if baseline_available_keys is None
        else set(baseline_available_keys)
    )
    challenger_available = (
        set(challenger)
        if challenger_available_keys is None
        else set(challenger_available_keys)
    )
    counts = Counter[str]()
    for identity, truth in truths.items():
        if truth.exact_candidate_id is None:
            continue
        counts["eligible"] += 1
        baseline_present = identity in baseline_available
        challenger_present = identity in challenger_available
        if not baseline_present:
            counts["missing_baseline_record"] += 1
        if not challenger_present:
            counts["missing_challenger_record"] += 1
        if not baseline_present or not challenger_present:
            continue
        counts["common_record"] += 1
        baseline_correct = baseline.get(identity) == truth.exact_candidate_id
        challenger_correct = challenger.get(identity) == truth.exact_candidate_id
        if baseline_correct and challenger_correct:
            counts["both_correct"] += 1
        elif baseline_correct:
            counts["baseline_only_correct"] += 1
        elif challenger_correct:
            counts["challenger_only_correct"] += 1
        else:
            counts["neither_correct"] += 1
    return PairedCounts(
        **{name: counts[name] for name in PairedCounts.__dataclass_fields__}
    )


__all__ = [
    "ExactTargetCounts",
    "ExactTargetTruth",
    "PairedCounts",
    "paired_exact_target_counts",
    "rate",
    "score_exact_targets",
    "sum_exact_target_counts",
    "sum_paired_counts",
    "wilson_interval",
]
