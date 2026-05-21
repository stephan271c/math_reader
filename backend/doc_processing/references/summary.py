from __future__ import annotations

from typing import Any


_ANALYSIS_KINDS = ("absolute", "semantic", "relative")


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _build_analysis_by_kind_summary(
    stats: dict[str, Any],
) -> dict[str, dict[str, float | int]]:
    analysis_by_kind_summary: dict[str, dict[str, float | int]] = {}
    raw_analysis_by_kind = stats.get("analysis_by_kind", {})
    for kind in _ANALYSIS_KINDS:
        kind_counts = raw_analysis_by_kind.get(
            kind, {"success": 0, "citation": 0, "failure": 0}
        )
        success = kind_counts["success"]
        citation = kind_counts["citation"]
        failure = kind_counts["failure"]
        kind_total = success + citation + failure
        analysis_by_kind_summary[kind] = {
            "total": kind_total,
            "success": success,
            "citation": citation,
            "failure": failure,
            "success_rate": _rate(success, kind_total),
            "citation_rate": _rate(citation, kind_total),
            "failure_rate": _rate(failure, kind_total),
        }
    return analysis_by_kind_summary


def build_reference_resolution_summary(
    *,
    stats: dict[str, Any],
    statements_total: int,
    bbox_index_loaded: bool,
    extra_fields: dict[str, Any],
) -> dict[str, Any]:
    absolute_total = stats["absolute_references_total"]
    references_total = stats["references_total"]

    summary = dict(extra_fields)
    summary.update(
        {
            "statements_total": statements_total,
            "references_total": references_total,
            "absolute_references_total": stats["absolute_references_total"],
            "absolute_references_resolved": stats["absolute_references_resolved"],
            "absolute_references_unresolved": stats["absolute_references_unresolved"],
            "resolution_rate": _rate(
                stats["absolute_references_resolved"], absolute_total
            ),
            "analysis_success_total": stats["analysis_success_total"],
            "analysis_citation_total": stats["analysis_citation_total"],
            "analysis_failure_total": stats["analysis_failure_total"],
            "analysis_success_rate": _rate(
                stats["analysis_success_total"], references_total
            ),
            "analysis_citation_rate": _rate(
                stats["analysis_citation_total"], references_total
            ),
            "analysis_failure_rate": _rate(
                stats["analysis_failure_total"], references_total
            ),
            "analysis_by_kind": _build_analysis_by_kind_summary(stats),
            "equation_references_total": stats["equation_references_total"],
            "equation_references_linked_statement": stats[
                "equation_references_linked_statement"
            ],
            "equation_references_linked_bbox_only": stats[
                "equation_references_linked_bbox_only"
            ],
            "equation_references_unresolved": stats["equation_references_unresolved"],
            "equation_labels_total": stats["equation_labels_total"],
            "equation_labels_matched_near_bbox": stats[
                "equation_labels_matched_near_bbox"
            ],
            "equation_labels_matched_global_bbox": stats[
                "equation_labels_matched_global_bbox"
            ],
            "equation_labels_matched_statement_fallback": stats[
                "equation_labels_matched_statement_fallback"
            ],
            "equation_labels_unmatched": stats["equation_labels_unmatched"],
            "programmatic_reference_total": stats["programmatic_reference_total"],
            "structured_comparable_reference_total": stats[
                "structured_comparable_reference_total"
            ],
            "exact_match_total": stats["exact_match_total"],
            "same_type_wrong_locator_total": stats["same_type_wrong_locator_total"],
            "same_locator_wrong_type_total": stats["same_locator_wrong_type_total"],
            "ambiguous_total": stats["ambiguous_total"],
            "structured_only_total": stats["structured_only_total"],
            "programmatic_only_total": stats["programmatic_only_total"],
            "resolution_method_counts": dict(
                sorted(stats["resolution_method_counts"].items())
            ),
            "unresolved_resolution_method_counts": dict(
                sorted(stats["unresolved_resolution_method_counts"].items())
            ),
            "bbox_index_loaded": bbox_index_loaded,
        }
    )
    return summary
