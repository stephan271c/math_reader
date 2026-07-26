from __future__ import annotations

from doc_processing.references.stats import ResolutionStats


_DERIVED_RATE_KEYS = {
    "resolution_rate",
    "analysis_success_rate",
    "analysis_citation_rate",
    "analysis_failure_rate",
    "equation_semantic_resolution_rate",
    "equation_semantic_candidate_rate",
    "equation_geometry_availability_rate",
    "equation_geometry_confirmation_rate",
}

_SORTED_COUNT_KEYS = {
    "equation_locator_parse_counts",
    "equation_semantic_method_counts",
    "equation_geometry_method_counts",
    "equation_geometry_exactness_counts",
    "resolution_method_counts",
    "unresolved_resolution_method_counts",
}


def test_resolution_stats_records_representative_counter_families() -> None:
    stats = ResolutionStats()

    stats.record_reference()
    stats.record_absolute_reference()
    stats.record_absolute_resolved()
    stats.record_resolution_method(
        {"resolution_method": "absolute_target_registry"}, unresolved=False
    )
    stats.record_resolution_method(
        {"resolution_method": "absolute_not_found"}, unresolved=True
    )
    stats.record_resolution_method({}, unresolved=True)
    stats.record_analysis_status("success", kind_key="absolute")
    stats.record_analysis_status("citation", kind_key="semantic")
    stats.record_analysis_status("failure", kind_key="relative")
    stats.record_analysis_status("failure", kind_key="unknown")
    stats.record_equation_reference()
    stats.record_equation_labels(2)
    stats.record_equation_label_near_bbox()
    stats.record_equation_label_unmatched()
    stats.record_equation_reference_linked_statement()
    stats.record_equation_reference_unresolved()
    stats.record_equation_locator("tex_tag")
    stats.record_equation_semantic(
        "exact_statement_equation_registry",
        status="resolved_owner",
        duplicate=True,
    )
    stats.record_equation_geometry(
        method="owner_region_marker_omitted",
        exactness="owner_region",
        status="resolved",
        marker_omitted=True,
        global_fallback=True,
    )

    raw = stats.as_raw_dict()

    assert raw["references_total"] == 1
    assert raw["absolute_references_total"] == 1
    assert raw["absolute_references_resolved"] == 1
    assert raw["absolute_references_unresolved"] == 0
    assert raw["resolution_method_counts"] == {
        "absolute_target_registry": 1,
        "absolute_not_found": 1,
    }
    assert raw["unresolved_resolution_method_counts"] == {
        "absolute_not_found": 1,
    }
    assert raw["analysis_success_total"] == 1
    assert raw["analysis_citation_total"] == 1
    assert raw["analysis_failure_total"] == 2
    assert raw["analysis_by_kind"] == {
        "absolute": {"success": 1, "citation": 0, "failure": 0},
        "semantic": {"success": 0, "citation": 1, "failure": 0},
        "relative": {"success": 0, "citation": 0, "failure": 1},
    }
    assert raw["equation_references_total"] == 1
    assert raw["equation_labels_total"] == 2
    assert raw["equation_labels_matched_near_bbox"] == 1
    assert raw["equation_labels_unmatched"] == 1
    assert raw["equation_references_linked_statement"] == 1
    assert raw["equation_references_unresolved"] == 1
    assert raw["equation_locator_parse_counts"] == {"tex_tag": 1}
    assert raw["equation_semantic_method_counts"] == {
        "exact_statement_equation_registry": 1
    }
    assert raw["equation_semantic_confirmed_total"] == 1
    assert raw["equation_semantic_suggested_total"] == 0
    assert raw["equation_semantic_unresolved_total"] == 0
    assert raw["equation_geometry_method_counts"] == {"owner_region_marker_omitted": 1}
    assert raw["equation_geometry_exactness_counts"] == {"owner_region": 1}
    assert raw["equation_geometry_available_total"] == 1
    assert raw["equation_geometry_confirmed_total"] == 1
    assert raw["equation_geometry_suggested_total"] == 0
    assert raw["equation_geometry_exact_total"] == 0
    assert raw["equation_geometry_approximate_total"] == 1
    assert raw["equation_geometry_unavailable_total"] == 0
    assert raw["equation_marker_omitted_total"] == 1
    assert raw["equation_duplicate_label_total"] == 1
    assert raw["equation_global_fallback_total"] == 1


def test_resolution_stats_raw_snapshot_is_detached() -> None:
    stats = ResolutionStats()
    stats.record_reference()
    stats.record_analysis_status("success", kind_key="absolute")
    stats.record_resolution_method(
        {"resolution_method": "absolute_target_registry"},
        unresolved=False,
    )

    snapshot = stats.as_raw_dict()
    snapshot["references_total"] = 99
    snapshot["analysis_by_kind"]["absolute"]["success"] = 99
    snapshot["resolution_method_counts"]["absolute_target_registry"] = 99

    fresh = stats.as_raw_dict()
    assert fresh["references_total"] == 1
    assert fresh["analysis_by_kind"]["absolute"]["success"] == 1
    assert fresh["resolution_method_counts"] == {"absolute_target_registry": 1}


def test_resolution_stats_summary_includes_the_complete_raw_vocabulary() -> None:
    stats = ResolutionStats()
    stats.record_reference()
    stats.record_absolute_reference()
    stats.record_absolute_resolved()
    stats.record_analysis_status("success", kind_key="absolute")
    stats.record_equation_reference()
    stats.record_equation_reference_linked_target_only()

    raw = stats.as_raw_dict()
    summary = stats.summary_snapshot()

    assert set(summary) == set(raw) | _DERIVED_RATE_KEYS
    for key, value in raw.items():
        if key not in _SORTED_COUNT_KEYS | {"analysis_by_kind"}:
            assert summary[key] == value


def test_resolution_stats_summary_sorts_plain_count_mappings_and_is_detached() -> None:
    stats = ResolutionStats()
    for name in ("z_locator", "a_locator"):
        stats.record_equation_locator(name)
    for name in ("z_semantic", "a_semantic"):
        stats.record_equation_semantic(name, status="unresolved")
    for name, exactness in (
        ("z_geometry", "z_exactness"),
        ("a_geometry", "a_exactness"),
    ):
        stats.record_equation_geometry(method=name, exactness=exactness, status=None)
    for name in ("z_resolution", "a_resolution"):
        stats.record_resolution_method(
            {"resolution_method": name},
            unresolved=True,
        )

    summary = stats.summary_snapshot()

    for key in _SORTED_COUNT_KEYS:
        assert type(summary[key]) is dict
        assert list(summary[key]) == sorted(summary[key])

    summary["references_total"] = 99
    summary["analysis_by_kind"]["absolute"]["success"] = 99
    summary["resolution_method_counts"]["a_resolution"] = 99
    fresh = stats.summary_snapshot()
    assert fresh["references_total"] == 0
    assert fresh["analysis_by_kind"]["absolute"]["success"] == 0
    assert fresh["resolution_method_counts"]["a_resolution"] == 1
