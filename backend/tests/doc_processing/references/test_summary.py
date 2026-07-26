from __future__ import annotations

from collections.abc import Callable

from doc_processing.references.summary import build_reference_resolution_summary
from doc_processing.references.stats import ResolutionStats

_BASE_SUMMARY_KEYS = {
    "statements_total",
    "references_total",
    "absolute_references_total",
    "absolute_references_resolved",
    "absolute_references_unresolved",
    "resolution_rate",
    "analysis_success_total",
    "analysis_citation_total",
    "analysis_failure_total",
    "analysis_success_rate",
    "analysis_citation_rate",
    "analysis_failure_rate",
    "analysis_by_kind",
    "equation_references_total",
    "equation_references_linked_statement",
    "equation_references_linked_bbox_only",
    "equation_references_linked_target_only",
    "equation_references_unresolved",
    "equation_labels_total",
    "equation_labels_matched_near_bbox",
    "equation_labels_matched_global_bbox",
    "equation_labels_matched_statement_fallback",
    "equation_labels_unmatched",
    "equation_locator_parse_counts",
    "equation_semantic_method_counts",
    "equation_semantic_confirmed_total",
    "equation_semantic_suggested_total",
    "equation_semantic_unresolved_total",
    "equation_semantic_resolution_rate",
    "equation_semantic_candidate_rate",
    "equation_geometry_method_counts",
    "equation_geometry_exactness_counts",
    "equation_geometry_available_total",
    "equation_geometry_confirmed_total",
    "equation_geometry_suggested_total",
    "equation_geometry_exact_total",
    "equation_geometry_approximate_total",
    "equation_geometry_unavailable_total",
    "equation_geometry_availability_rate",
    "equation_geometry_confirmation_rate",
    "equation_marker_omitted_total",
    "equation_duplicate_label_total",
    "equation_global_fallback_total",
    "resolution_method_counts",
    "unresolved_resolution_method_counts",
    "bbox_index_loaded",
}


def _record_times(count: int, operation: Callable[[], None]) -> None:
    for _ in range(count):
        operation()


def test_reference_resolution_summary_defaults_zero_rates_and_kinds() -> None:
    summary = build_reference_resolution_summary(
        stats=ResolutionStats(),
        statements_total=3,
        bbox_index_loaded=False,
        extra_fields={"document_id": "doc", "parts_processed": 1, "parts_skipped": 0},
    )

    assert summary["document_id"] == "doc"
    assert summary["parts_processed"] == 1
    assert summary["parts_skipped"] == 0
    assert summary["statements_total"] == 3
    assert summary["resolution_rate"] == 0.0
    assert summary["analysis_success_rate"] == 0.0
    assert summary["analysis_citation_rate"] == 0.0
    assert summary["analysis_failure_rate"] == 0.0
    assert set(summary["analysis_by_kind"]) == {"absolute", "semantic", "relative"}
    assert summary["analysis_by_kind"]["absolute"] == {
        "total": 0,
        "success": 0,
        "citation": 0,
        "failure": 0,
        "success_rate": 0.0,
        "citation_rate": 0.0,
        "failure_rate": 0.0,
    }
    assert summary["bbox_index_loaded"] is False
    assert set(summary) == _BASE_SUMMARY_KEYS | {
        "document_id",
        "parts_processed",
        "parts_skipped",
    }


def test_reference_resolution_summary_calculates_rates_and_sorts_methods() -> None:
    stats = ResolutionStats()
    _record_times(4, stats.record_reference)
    _record_times(3, stats.record_absolute_reference)
    _record_times(2, stats.record_absolute_resolved)
    stats.record_absolute_unresolved()
    stats.record_analysis_status("success", kind_key="absolute")
    stats.record_analysis_status("citation", kind_key="absolute")
    stats.record_analysis_status("failure", kind_key="absolute")
    stats.record_analysis_status("success", kind_key="semantic")
    _record_times(4, stats.record_equation_reference)
    _record_times(
        2,
        lambda: stats.record_equation_semantic(
            "exact_registry", status="resolved_owner"
        ),
    )
    stats.record_equation_semantic("ambiguous_registry", status="ambiguous")
    stats.record_equation_semantic("not_found", status="unresolved")
    _record_times(
        2,
        lambda: stats.record_equation_geometry(
            method="exact_marker",
            exactness="exact_bbox",
            status="resolved",
        ),
    )
    stats.record_equation_geometry(
        method="inferred_marker",
        exactness="inferred_bbox",
        status="suggested",
    )
    stats.record_equation_geometry(
        method="no_geometry",
        exactness="unavailable",
        status=None,
    )
    stats.record_resolution_method(
        {"resolution_method": "semantic_match"}, unresolved=False
    )
    stats.record_resolution_method(
        {"resolution_method": "direct_label"}, unresolved=False
    )
    stats.record_resolution_method(
        {"resolution_method": "direct_label"}, unresolved=True
    )
    stats.record_resolution_method(
        {"resolution_method": "non_absolute_unresolved"}, unresolved=True
    )

    summary = build_reference_resolution_summary(
        stats=stats,
        statements_total=5,
        bbox_index_loaded=True,
        extra_fields={"input_dir": "/tmp/parts", "parts_processed": 2},
    )

    assert summary["resolution_rate"] == 0.666667
    assert summary["analysis_success_rate"] == 0.5
    assert summary["analysis_citation_rate"] == 0.25
    assert summary["analysis_failure_rate"] == 0.25
    assert summary["equation_semantic_resolution_rate"] == 0.5
    assert summary["equation_semantic_candidate_rate"] == 0.75
    assert summary["equation_geometry_availability_rate"] == 0.75
    assert summary["equation_geometry_confirmation_rate"] == 0.5
    assert summary["equation_geometry_confirmed_total"] == 2
    assert summary["equation_geometry_suggested_total"] == 1
    assert summary["analysis_by_kind"]["absolute"]["success_rate"] == 0.333333
    assert summary["analysis_by_kind"]["relative"]["total"] == 0
    assert list(summary["resolution_method_counts"]) == [
        "direct_label",
        "non_absolute_unresolved",
        "semantic_match",
    ]
    assert list(summary["unresolved_resolution_method_counts"]) == [
        "direct_label",
        "non_absolute_unresolved",
    ]
    assert summary["bbox_index_loaded"] is True


def test_reference_resolution_summary_projects_new_owned_equation_counter() -> None:
    stats = ResolutionStats()
    stats.record_equation_reference_linked_target_only()

    summary = build_reference_resolution_summary(
        stats=stats,
        statements_total=0,
        bbox_index_loaded=False,
        extra_fields={},
    )

    assert summary["equation_references_linked_target_only"] == 1
