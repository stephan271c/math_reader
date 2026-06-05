from __future__ import annotations

from doc_processing.references.stats import ResolutionStats


def test_resolution_stats_recording_starts_from_zero_and_leaves_absent_categories_zero() -> (
    None
):
    stats = ResolutionStats()

    stats.record_reference()
    stats.record_absolute_reference()
    stats.record_absolute_resolved()
    raw = stats.as_raw_dict()

    assert raw["references_total"] == 1
    assert raw["absolute_references_total"] == 1
    assert raw["absolute_references_resolved"] == 1
    assert raw["absolute_references_unresolved"] == 0
    assert raw["equation_references_total"] == 0
    assert raw["resolution_method_counts"] == {}
    assert raw["analysis_by_kind"]["absolute"] == {
        "success": 0,
        "citation": 0,
        "failure": 0,
    }


def test_resolution_stats_records_method_counts() -> None:
    stats = ResolutionStats()

    stats.record_resolution_method(
        {"resolution_method": "absolute_target_registry"}, unresolved=False
    )
    stats.record_resolution_method(
        {"resolution_method": "absolute_not_found"}, unresolved=True
    )
    stats.record_resolution_method({}, unresolved=True)
    raw = stats.as_raw_dict()

    assert raw["resolution_method_counts"] == {
        "absolute_target_registry": 1,
        "absolute_not_found": 1,
    }
    assert raw["unresolved_resolution_method_counts"] == {
        "absolute_not_found": 1,
    }


def test_resolution_stats_records_analysis_by_kind() -> None:
    stats = ResolutionStats()

    stats.record_analysis_status("success", kind_key="absolute")
    stats.record_analysis_status("citation", kind_key="semantic")
    stats.record_analysis_status("failure", kind_key="relative")
    stats.record_analysis_status("failure", kind_key="unknown")
    raw = stats.as_raw_dict()

    assert raw["analysis_success_total"] == 1
    assert raw["analysis_citation_total"] == 1
    assert raw["analysis_failure_total"] == 2
    assert raw["analysis_by_kind"] == {
        "absolute": {"success": 1, "citation": 0, "failure": 0},
        "semantic": {"success": 0, "citation": 1, "failure": 0},
        "relative": {"success": 0, "citation": 0, "failure": 1},
    }


def test_resolution_stats_records_equation_counts() -> None:
    stats = ResolutionStats()

    stats.record_equation_reference()
    stats.record_equation_labels(2)
    stats.record_equation_label_near_bbox()
    stats.record_equation_label_global_bbox()
    stats.record_equation_label_statement_fallback()
    stats.record_equation_label_unmatched()
    stats.record_equation_reference_linked_statement()
    stats.record_equation_reference_linked_bbox_only()
    stats.record_equation_reference_unresolved()
    raw = stats.as_raw_dict()

    assert raw["equation_references_total"] == 1
    assert raw["equation_labels_total"] == 2
    assert raw["equation_labels_matched_near_bbox"] == 1
    assert raw["equation_labels_matched_global_bbox"] == 1
    assert raw["equation_labels_matched_statement_fallback"] == 1
    assert raw["equation_labels_unmatched"] == 1
    assert raw["equation_references_linked_statement"] == 1
    assert raw["equation_references_linked_bbox_only"] == 1
    assert raw["equation_references_unresolved"] == 1
