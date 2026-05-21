from __future__ import annotations

from collections import defaultdict

from doc_processing.references.summary import build_reference_resolution_summary


def _base_stats() -> dict:
    return {
        "references_total": 0,
        "absolute_references_total": 0,
        "absolute_references_resolved": 0,
        "absolute_references_unresolved": 0,
        "analysis_success_total": 0,
        "analysis_citation_total": 0,
        "analysis_failure_total": 0,
        "analysis_by_kind": {},
        "equation_references_total": 0,
        "equation_references_linked_statement": 0,
        "equation_references_linked_bbox_only": 0,
        "equation_references_unresolved": 0,
        "equation_labels_total": 0,
        "equation_labels_matched_near_bbox": 0,
        "equation_labels_matched_global_bbox": 0,
        "equation_labels_matched_statement_fallback": 0,
        "equation_labels_unmatched": 0,
        "programmatic_reference_total": 0,
        "structured_comparable_reference_total": 0,
        "exact_match_total": 0,
        "same_type_wrong_locator_total": 0,
        "same_locator_wrong_type_total": 0,
        "ambiguous_total": 0,
        "structured_only_total": 0,
        "programmatic_only_total": 0,
        "resolution_method_counts": defaultdict(int),
        "unresolved_resolution_method_counts": defaultdict(int),
    }


def test_reference_resolution_summary_defaults_zero_rates_and_kinds() -> None:
    summary = build_reference_resolution_summary(
        stats=_base_stats(),
        statements_total=3,
        bbox_index_loaded=False,
        extra_fields={"document_id": "doc", "parts_processed": 1, "parts_skipped": 0},
    )

    assert list(summary)[:3] == ["document_id", "parts_processed", "parts_skipped"]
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


def test_reference_resolution_summary_calculates_rates_and_sorts_methods() -> None:
    stats = _base_stats()
    stats.update(
        {
            "references_total": 4,
            "absolute_references_total": 3,
            "absolute_references_resolved": 2,
            "absolute_references_unresolved": 1,
            "analysis_success_total": 2,
            "analysis_citation_total": 1,
            "analysis_failure_total": 1,
            "analysis_by_kind": {
                "absolute": {"success": 1, "citation": 1, "failure": 1},
                "semantic": {"success": 1, "citation": 0, "failure": 0},
            },
            "resolution_method_counts": {"semantic_match": 1, "direct_label": 2},
            "unresolved_resolution_method_counts": {
                "non_absolute_unresolved": 1,
                "direct_label": 1,
            },
        }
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
    assert summary["analysis_by_kind"]["absolute"]["success_rate"] == 0.333333
    assert summary["analysis_by_kind"]["relative"]["total"] == 0
    assert list(summary["resolution_method_counts"]) == [
        "direct_label",
        "semantic_match",
    ]
    assert list(summary["unresolved_resolution_method_counts"]) == [
        "direct_label",
        "non_absolute_unresolved",
    ]
    assert summary["bbox_index_loaded"] is True
