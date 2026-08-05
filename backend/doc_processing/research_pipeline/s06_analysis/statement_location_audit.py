"""Programmatic contract for caller-supplied statement-location observations.

This module does not build or label a corpus. Callers own paper-disjoint splits,
label provenance, and persistence of review rows.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from doc_processing.extraction.location_evidence import (
    apply_statement_highlight_safety_guard,
    statement_location_is_canonical,
)
from doc_processing.extraction.statement_location import LocatedSpan
from doc_processing.statement_location_contracts import (
    is_atomic_chunk_protection_eligible,
)
from doc_processing.statement_span_validation import StatementSpanValidation


@dataclass(frozen=True, slots=True)
class StatementLocationGold:
    start: int | None
    end: int | None
    label: str
    acceptable_start_range: tuple[int, int] | None = None
    acceptable_end_range: tuple[int, int] | None = None
    usable: bool | None = None
    wrong_occurrence: bool | None = None
    proof_crossing: bool = False
    neighbor_crossing: bool = False
    overreach: bool | None = None
    underreach: bool | None = None

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("gold label must be non-empty")
        has_exact = self.start is not None or self.end is not None
        has_ranges = (
            self.acceptable_start_range is not None
            or self.acceptable_end_range is not None
        )
        if has_exact:
            if (
                self.start is None
                or self.end is None
                or self.start < 0
                or self.start >= self.end
            ):
                raise ValueError("gold statement bounds must be non-empty and ordered")
        if has_ranges:
            if self.acceptable_start_range is None or self.acceptable_end_range is None:
                raise ValueError(
                    "acceptable start/end ranges must be supplied together"
                )
            for lower, upper in (
                self.acceptable_start_range,
                self.acceptable_end_range,
            ):
                if lower < 0 or lower > upper:
                    raise ValueError("acceptable boundary ranges must be ordered")
            if self.acceptable_start_range[0] >= self.acceptable_end_range[1]:
                raise ValueError("acceptable ranges must permit a non-empty span")
        if not has_exact and not has_ranges:
            raise ValueError("gold requires exact bounds or acceptable boundary ranges")
        for field_name in (
            "usable",
            "wrong_occurrence",
            "overreach",
            "underreach",
        ):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"gold {field_name} must be boolean or unknown")
        for field_name in ("proof_crossing", "neighbor_crossing"):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"gold {field_name} must be boolean")
        if has_exact and has_ranges:
            assert self.start is not None and self.end is not None
            assert self.acceptable_start_range is not None
            assert self.acceptable_end_range is not None
            if not (
                self.acceptable_start_range[0]
                <= self.start
                <= self.acceptable_start_range[1]
                and self.acceptable_end_range[0]
                <= self.end
                <= self.acceptable_end_range[1]
            ):
                raise ValueError("exact gold bounds must lie within acceptable ranges")

    @property
    def start_range(self) -> tuple[int, int]:
        if self.acceptable_start_range is not None:
            return self.acceptable_start_range
        assert self.start is not None
        return self.start, self.start

    @property
    def end_range(self) -> tuple[int, int]:
        if self.acceptable_end_range is not None:
            return self.acceptable_end_range
        assert self.end is not None
        return self.end, self.end


@dataclass(frozen=True, slots=True)
class StatementLocationReviewRow:
    paper_id: str
    split: str
    statement_id: str
    statement_text: str
    extraction_part: str | None
    markdown_context: str
    context_start: int
    legacy_span: tuple[int, int] | None
    challenger: LocatedSpan
    content_validation: StatementSpanValidation
    gold: StatementLocationGold | None = None

    def __post_init__(self) -> None:
        if not self.paper_id or not self.split or not self.statement_id:
            raise ValueError("review row requires paper, split, and statement identity")
        if self.context_start < 0:
            raise ValueError("review row context_start must be non-negative")
        if self.extraction_part is not None and not self.extraction_part:
            raise ValueError("review row extraction_part must be non-empty or unknown")
        if self.legacy_span is not None and (
            self.legacy_span[0] < 0 or self.legacy_span[0] >= self.legacy_span[1]
        ):
            raise ValueError("legacy span must be non-empty and ordered")

    def as_dict(self) -> dict[str, object]:
        guarded = apply_statement_highlight_safety_guard(
            self.challenger,
            self.content_validation,
        )
        return {
            "challenger": guarded.as_location_dict(),
            "consumer_eligibility": {
                "atomic_chunk_protection": is_atomic_chunk_protection_eligible(
                    span_present=guarded.document_span is not None,
                    method=guarded.location_method,
                    anomalies=guarded.anomalies,
                    tie_count=guarded.tie_count,
                    candidate_truncated=guarded.candidate_truncated,
                ),
                "best_effort_highlight": guarded.best_effort_eligible,
                "canonical_offsets": statement_location_is_canonical(
                    self.challenger,
                    self.content_validation,
                ),
            },
            "content_validation": {
                "accepted": self.content_validation.accepted,
                "kind": self.content_validation.kind,
                "length_ratio": self.content_validation.len_ratio,
                "reason": self.content_validation.reason,
            },
            "context_start": self.context_start,
            "extraction_part": self.extraction_part,
            "gold": (
                {
                    "end": self.gold.end,
                    "label": self.gold.label,
                    "start": self.gold.start,
                    "acceptable_start_range": list(self.gold.start_range),
                    "acceptable_end_range": list(self.gold.end_range),
                    "neighbor_crossing": self.gold.neighbor_crossing,
                    "overreach": self.gold.overreach,
                    "proof_crossing": self.gold.proof_crossing,
                    "underreach": self.gold.underreach,
                    "usable": self.gold.usable,
                    "wrong_occurrence": self.gold.wrong_occurrence,
                }
                if self.gold is not None
                else None
            ),
            "legacy_span": (
                {"start": self.legacy_span[0], "end": self.legacy_span[1]}
                if self.legacy_span is not None
                else None
            ),
            "markdown_context": self.markdown_context,
            "paper_id": self.paper_id,
            "split": self.split,
            "statement_id": self.statement_id,
            "statement_text": self.statement_text,
        }


def _intersection_over_union(proposed: tuple[int, int], gold: tuple[int, int]) -> float:
    overlap = max(0, min(proposed[1], gold[1]) - max(proposed[0], gold[0]))
    union = max(proposed[1], gold[1]) - min(proposed[0], gold[0])
    return overlap / union if union else 0.0


def _boundary_error(proposed: int, acceptable: tuple[int, int]) -> int:
    lower, upper = acceptable
    if proposed < lower:
        return lower - proposed
    if proposed > upper:
        return proposed - upper
    return 0


def _evaluate_labeled_rows(
    rows: list[StatementLocationReviewRow],
    *,
    span_for: Callable[[StatementLocationReviewRow], tuple[int, int] | None],
    apply_review_flags: bool,
) -> dict[str, object]:
    start_errors: list[int] = []
    end_errors: list[int] = []
    ious: list[float] = []
    within = {0: 0, 3: 0, 10: 0, 20: 0}
    usable = wrong_occurrence = crossing = overreach = underreach = 0
    for row in rows:
        assert row.gold is not None
        gold = row.gold
        proposed = span_for(row)
        proposed_is_usable = (
            gold.usable
            if apply_review_flags and gold.usable is not None
            else proposed is not None
        )
        usable += int(proposed_is_usable)
        if proposed is None:
            if apply_review_flags:
                wrong_occurrence += int(gold.wrong_occurrence is True)
                crossing += int(gold.proof_crossing or gold.neighbor_crossing)
                overreach += int(gold.overreach is True)
                underreach += int(gold.underreach is True)
            continue

        start_error = _boundary_error(proposed[0], gold.start_range)
        end_error = _boundary_error(proposed[1], gold.end_range)
        start_errors.append(start_error)
        end_errors.append(end_error)
        gold_envelope = (gold.start_range[0], gold.end_range[1])
        ious.append(_intersection_over_union(proposed, gold_envelope))
        for tolerance in within:
            within[tolerance] += int(
                start_error <= tolerance and end_error <= tolerance
            )
        inferred_wrong_occurrence = (
            proposed[1] <= gold.start_range[0] or proposed[0] >= gold.end_range[1]
        )
        wrong_occurrence += int(
            gold.wrong_occurrence
            if apply_review_flags and gold.wrong_occurrence is not None
            else inferred_wrong_occurrence
        )
        if apply_review_flags:
            crossing += int(gold.proof_crossing or gold.neighbor_crossing)
        inferred_overreach = (
            proposed[0] < gold.start_range[0] or proposed[1] > gold.end_range[1]
        )
        inferred_underreach = (
            proposed[0] > gold.start_range[1] or proposed[1] < gold.end_range[0]
        )
        overreach += int(
            gold.overreach
            if apply_review_flags and gold.overreach is not None
            else inferred_overreach
        )
        underreach += int(
            gold.underreach
            if apply_review_flags and gold.underreach is not None
            else inferred_underreach
        )

    count = len(rows)
    located_count = len(start_errors)
    return {
        "boundary_within": {
            str(tolerance): hits / count for tolerance, hits in sorted(within.items())
        },
        "crossing_rate": crossing / count,
        "labeled": count,
        "mean_end_error": (sum(end_errors) / located_count if located_count else None),
        "mean_span_iou": sum(ious) / located_count if located_count else None,
        "mean_start_error": (
            sum(start_errors) / located_count if located_count else None
        ),
        "overreach_rate": overreach / count,
        "underreach_rate": underreach / count,
        "usable_offset_rate": usable / count,
        "wrong_occurrence_rate": wrong_occurrence / count,
    }


def evaluate_statement_location_rows(
    rows: list[StatementLocationReviewRow],
) -> dict[str, object]:
    """Evaluate only labeled rows; paper splits are caller-owned and retained."""
    labeled = [row for row in rows if row.gold is not None]
    if not labeled:
        return {"labeled": 0, "by_method": {}}

    by_method: defaultdict[str, list[StatementLocationReviewRow]] = defaultdict(list)
    for row in labeled:
        by_method[row.challenger.location_method].append(row)

    challenger_metrics = _evaluate_labeled_rows(
        labeled,
        span_for=lambda row: row.challenger.document_span,
        apply_review_flags=True,
    )
    legacy_metrics = _evaluate_labeled_rows(
        labeled,
        span_for=lambda row: row.legacy_span,
        apply_review_flags=False,
    )
    metrics = dict(challenger_metrics)
    metrics["challenger"] = challenger_metrics
    metrics["legacy"] = legacy_metrics
    challenger_within = cast(dict[str, float], challenger_metrics["boundary_within"])
    legacy_within = cast(dict[str, float], legacy_metrics["boundary_within"])
    metrics["challenger_minus_legacy"] = {
        "boundary_within": {
            tolerance: challenger_within[tolerance] - legacy_within[tolerance]
            for tolerance in challenger_within
        },
        "usable_offset_rate": (
            cast(float, challenger_metrics["usable_offset_rate"])
            - cast(float, legacy_metrics["usable_offset_rate"])
        ),
    }
    metrics["by_method"] = {
        method: _evaluate_labeled_rows(
            method_rows,
            span_for=lambda row: row.challenger.document_span,
            apply_review_flags=True,
        )
        for method, method_rows in sorted(by_method.items())
    }
    return metrics


__all__ = [
    "StatementLocationGold",
    "StatementLocationReviewRow",
    "evaluate_statement_location_rows",
]
