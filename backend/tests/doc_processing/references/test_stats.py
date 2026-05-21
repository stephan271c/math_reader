from __future__ import annotations

from collections import defaultdict

from doc_processing.references.stats import ResolutionStats


def test_resolution_stats_defaults_include_existing_raw_keys() -> None:
    raw = ResolutionStats().as_raw_dict()

    assert raw == {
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
        "analysis_by_kind": {
            "absolute": {"success": 0, "citation": 0, "failure": 0},
            "semantic": {"success": 0, "citation": 0, "failure": 0},
            "relative": {"success": 0, "citation": 0, "failure": 0},
        },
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


def test_resolution_stats_folds_reference_audit_counts() -> None:
    stats = ResolutionStats()

    stats.fold_reference_audit(
        {
            "programmatic_reference_total": 2,
            "structured_comparable_reference_total": 1,
            "exact_match_total": 1,
            "same_type_wrong_locator_total": 3,
            "same_locator_wrong_type_total": 4,
            "ambiguous_total": 5,
            "structured_only_total": 6,
            "programmatic_only_total": 7,
        }
    )
    stats.fold_reference_audit({"programmatic_reference_total": 1})
    raw = stats.as_raw_dict()

    assert raw["programmatic_reference_total"] == 3
    assert raw["structured_comparable_reference_total"] == 1
    assert raw["exact_match_total"] == 1
    assert raw["same_type_wrong_locator_total"] == 3
    assert raw["same_locator_wrong_type_total"] == 4
    assert raw["ambiguous_total"] == 5
    assert raw["structured_only_total"] == 6
    assert raw["programmatic_only_total"] == 7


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
