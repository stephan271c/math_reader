from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


ANALYSIS_KINDS = ("absolute", "semantic", "relative")


def _new_raw_stats() -> dict[str, Any]:
    return {
        "references_total": 0,
        "absolute_references_total": 0,
        "absolute_references_resolved": 0,
        "absolute_references_unresolved": 0,
        "equation_references_total": 0,
        "equation_references_linked_statement": 0,
        "equation_references_linked_bbox_only": 0,
        "equation_references_linked_target_only": 0,
        "equation_references_unresolved": 0,
        "equation_labels_total": 0,
        "equation_labels_matched_near_bbox": 0,
        "equation_labels_matched_global_bbox": 0,
        "equation_labels_matched_statement_fallback": 0,
        "equation_labels_unmatched": 0,
        "equation_locator_parse_counts": defaultdict(int),
        "equation_semantic_method_counts": defaultdict(int),
        "equation_semantic_confirmed_total": 0,
        "equation_semantic_suggested_total": 0,
        "equation_semantic_unresolved_total": 0,
        "equation_geometry_method_counts": defaultdict(int),
        "equation_geometry_exactness_counts": defaultdict(int),
        "equation_geometry_available_total": 0,
        "equation_geometry_confirmed_total": 0,
        "equation_geometry_suggested_total": 0,
        "equation_geometry_exact_total": 0,
        "equation_geometry_approximate_total": 0,
        "equation_geometry_unavailable_total": 0,
        "equation_marker_omitted_total": 0,
        "equation_duplicate_label_total": 0,
        "equation_global_fallback_total": 0,
        "analysis_success_total": 0,
        "analysis_citation_total": 0,
        "analysis_failure_total": 0,
        "resolution_method_counts": defaultdict(int),
        "unresolved_resolution_method_counts": defaultdict(int),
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

    def record_equation_reference_linked_target_only(self) -> None:
        self._raw["equation_references_linked_target_only"] += 1

    def record_equation_reference_unresolved(self) -> None:
        self._raw["equation_references_unresolved"] += 1

    def record_equation_locator(self, surface_kind: str) -> None:
        self._raw["equation_locator_parse_counts"][surface_kind] += 1

    def record_equation_semantic(
        self,
        method: str,
        *,
        status: str,
        duplicate: bool = False,
    ) -> None:
        self._raw["equation_semantic_method_counts"][method] += 1
        if status in {"resolved_owner", "resolved_target"}:
            self._raw["equation_semantic_confirmed_total"] += 1
        elif status == "ambiguous":
            self._raw["equation_semantic_suggested_total"] += 1
        else:
            self._raw["equation_semantic_unresolved_total"] += 1
        if duplicate:
            self._raw["equation_duplicate_label_total"] += 1

    def record_equation_geometry(
        self,
        *,
        method: str,
        exactness: str,
        status: str | None,
        marker_omitted: bool = False,
        global_fallback: bool = False,
    ) -> None:
        self._raw["equation_geometry_method_counts"][method] += 1
        self._raw["equation_geometry_exactness_counts"][exactness] += 1
        if status == "resolved":
            self._raw["equation_geometry_confirmed_total"] += 1
        elif status == "suggested":
            self._raw["equation_geometry_suggested_total"] += 1
        if exactness == "exact_bbox":
            self._raw["equation_geometry_available_total"] += 1
            self._raw["equation_geometry_exact_total"] += 1
        elif exactness in {"inferred_bbox", "owner_region"}:
            self._raw["equation_geometry_available_total"] += 1
            self._raw["equation_geometry_approximate_total"] += 1
        else:
            self._raw["equation_geometry_unavailable_total"] += 1
        if marker_omitted:
            self._raw["equation_marker_omitted_total"] += 1
        if global_fallback:
            self._raw["equation_global_fallback_total"] += 1

    def as_raw_dict(self) -> dict[str, Any]:
        """Return a detached plain-data snapshot at a serialization boundary."""

        raw = {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in self._raw.items()
        }
        raw["analysis_by_kind"] = {
            kind: dict(
                self._analysis_by_kind.get(
                    kind,
                    {"success": 0, "citation": 0, "failure": 0},
                )
            )
            for kind in ANALYSIS_KINDS
        }
        return raw

    def summary_snapshot(self) -> dict[str, Any]:
        """Project owned counters and derived rates for the stable run summary."""

        summary = self.as_raw_dict()
        summary["analysis_by_kind"] = _analysis_by_kind_summary(
            summary["analysis_by_kind"]
        )
        for key in (
            "equation_locator_parse_counts",
            "equation_semantic_method_counts",
            "equation_geometry_method_counts",
            "equation_geometry_exactness_counts",
            "resolution_method_counts",
            "unresolved_resolution_method_counts",
        ):
            summary[key] = dict(sorted(summary[key].items()))

        references_total = summary["references_total"]
        absolute_total = summary["absolute_references_total"]
        equation_total = summary["equation_references_total"]
        semantic_confirmed = summary["equation_semantic_confirmed_total"]
        semantic_suggested = summary["equation_semantic_suggested_total"]
        geometry_available = summary["equation_geometry_available_total"]
        geometry_confirmed = summary["equation_geometry_confirmed_total"]
        summary.update(
            {
                "resolution_rate": _rate(
                    summary["absolute_references_resolved"], absolute_total
                ),
                "analysis_success_rate": _rate(
                    summary["analysis_success_total"], references_total
                ),
                "analysis_citation_rate": _rate(
                    summary["analysis_citation_total"], references_total
                ),
                "analysis_failure_rate": _rate(
                    summary["analysis_failure_total"], references_total
                ),
                "equation_semantic_resolution_rate": _rate(
                    semantic_confirmed, equation_total
                ),
                "equation_semantic_candidate_rate": _rate(
                    semantic_confirmed + semantic_suggested,
                    equation_total,
                ),
                "equation_geometry_availability_rate": _rate(
                    geometry_available, equation_total
                ),
                "equation_geometry_confirmation_rate": _rate(
                    geometry_confirmed, equation_total
                ),
            }
        )
        return summary


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _analysis_by_kind_summary(
    analysis_by_kind: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for kind in ANALYSIS_KINDS:
        counts = analysis_by_kind[kind]
        success = counts["success"]
        citation = counts["citation"]
        failure = counts["failure"]
        total = success + citation + failure
        summary[kind] = {
            "total": total,
            "success": success,
            "citation": citation,
            "failure": failure,
            "success_rate": _rate(success, total),
            "citation_rate": _rate(citation, total),
            "failure_rate": _rate(failure, total),
        }
    return summary
