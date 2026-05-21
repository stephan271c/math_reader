from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


ANALYSIS_KINDS = ("absolute", "semantic", "relative")
AUDIT_STAT_FIELDS = (
    "programmatic_reference_total",
    "structured_comparable_reference_total",
    "exact_match_total",
    "same_type_wrong_locator_total",
    "same_locator_wrong_type_total",
    "ambiguous_total",
    "structured_only_total",
    "programmatic_only_total",
)


def _new_raw_stats() -> dict[str, Any]:
    return {
        "references_total": 0,
        "absolute_references_total": 0,
        "absolute_references_resolved": 0,
        "absolute_references_unresolved": 0,
        "equation_references_total": 0,
        "equation_references_linked_statement": 0,
        "equation_references_linked_bbox_only": 0,
        "equation_references_unresolved": 0,
        "equation_labels_total": 0,
        "equation_labels_matched_near_bbox": 0,
        "equation_labels_matched_global_bbox": 0,
        "equation_labels_matched_statement_fallback": 0,
        "equation_labels_unmatched": 0,
        "analysis_success_total": 0,
        "analysis_citation_total": 0,
        "analysis_failure_total": 0,
        "resolution_method_counts": defaultdict(int),
        "unresolved_resolution_method_counts": defaultdict(int),
        "programmatic_reference_total": 0,
        "structured_comparable_reference_total": 0,
        "exact_match_total": 0,
        "same_type_wrong_locator_total": 0,
        "same_locator_wrong_type_total": 0,
        "ambiguous_total": 0,
        "structured_only_total": 0,
        "programmatic_only_total": 0,
    }


def _new_analysis_by_kind() -> dict[str, dict[str, int]]:
    return defaultdict(lambda: {"success": 0, "citation": 0, "failure": 0})


@dataclass(slots=True)
class ResolutionStats:
    _raw: dict[str, Any] = field(default_factory=_new_raw_stats)
    _analysis_by_kind: dict[str, dict[str, int]] = field(
        default_factory=_new_analysis_by_kind
    )

    def record_reference(self) -> None:
        self._raw["references_total"] += 1

    def record_absolute_reference(self) -> None:
        self._raw["absolute_references_total"] += 1

    def record_absolute_resolved(self) -> None:
        self._raw["absolute_references_resolved"] += 1

    def record_absolute_unresolved(self) -> None:
        self._raw["absolute_references_unresolved"] += 1

    def record_resolution_method(
        self, ref_copy: dict[str, Any], *, unresolved: bool
    ) -> None:
        method = ref_copy.get("resolution_method")
        if not isinstance(method, str) or not method:
            return

        self._raw["resolution_method_counts"][method] += 1
        if unresolved:
            self._raw["unresolved_resolution_method_counts"][method] += 1

    def record_analysis_status(self, status: str, *, kind_key: str) -> None:
        self._raw[f"analysis_{status}_total"] += 1
        if kind_key in ANALYSIS_KINDS:
            self._analysis_by_kind[kind_key][status] += 1

    def fold_reference_audit(self, reference_audit: dict[str, Any]) -> None:
        for field_name in AUDIT_STAT_FIELDS:
            self._raw[field_name] += int(reference_audit.get(field_name, 0))

    def record_equation_reference(self) -> None:
        self._raw["equation_references_total"] += 1

    def record_equation_labels(self, count: int) -> None:
        self._raw["equation_labels_total"] += count

    def record_equation_label_near_bbox(self) -> None:
        self._raw["equation_labels_matched_near_bbox"] += 1

    def record_equation_label_global_bbox(self) -> None:
        self._raw["equation_labels_matched_global_bbox"] += 1

    def record_equation_label_statement_fallback(self) -> None:
        self._raw["equation_labels_matched_statement_fallback"] += 1

    def record_equation_label_unmatched(self) -> None:
        self._raw["equation_labels_unmatched"] += 1

    def record_equation_reference_linked_statement(self) -> None:
        self._raw["equation_references_linked_statement"] += 1

    def record_equation_reference_linked_bbox_only(self) -> None:
        self._raw["equation_references_linked_bbox_only"] += 1

    def record_equation_reference_unresolved(self) -> None:
        self._raw["equation_references_unresolved"] += 1

    def as_raw_dict(self) -> dict[str, Any]:
        for kind in ANALYSIS_KINDS:
            self._analysis_by_kind.setdefault(
                kind, {"success": 0, "citation": 0, "failure": 0}
            )
        raw = dict(self._raw)
        raw["analysis_by_kind"] = self._analysis_by_kind
        return raw
