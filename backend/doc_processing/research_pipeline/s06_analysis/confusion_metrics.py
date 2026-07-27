"""Shared confusion-matrix metrics for offline reviewed research reports.

Undefined denominators remain ``None`` in persisted reports. When precision and
recall are both defined but both zero, F1 is the meaningful numeric value 0.0.
This distinguishes "no labeled evidence" from "labeled evidence with no hit."
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ConfusionMetrics:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None

    @classmethod
    def from_counts(
        cls,
        *,
        true_positive: int,
        false_positive: int,
        false_negative: int,
    ) -> ConfusionMetrics:
        counts = (true_positive, false_positive, false_negative)
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts
        ):
            raise ValueError("Confusion-matrix counts must be non-negative integers.")

        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative
        precision = (
            true_positive / precision_denominator if precision_denominator else None
        )
        recall = true_positive / recall_denominator if recall_denominator else None
        f1 = None
        if precision is not None and recall is not None:
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0
                else 0.0
            )
        return cls(
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
            precision=round(precision, 6) if precision is not None else None,
            recall=round(recall, 6) if recall is not None else None,
            f1=round(f1, 6) if f1 is not None else None,
        )

    def to_summary_fields(self) -> dict[str, int | float | None]:
        return {
            "labeled_true_positive": self.true_positive,
            "labeled_false_positive": self.false_positive,
            "labeled_false_negative": self.false_negative,
            "labeled_precision": self.precision,
            "labeled_recall": self.recall,
            "labeled_f1": self.f1,
        }
