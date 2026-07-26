from __future__ import annotations

from collections.abc import Iterator, Mapping

import pytest

from doc_processing.references.equation_link import (
    EQUATION_LINK_SCHEMA_VERSION,
    EquationGeometryResolution,
    EquationLink,
    EquationLinkPayloadError,
    EquationSemanticResolution,
    equation_bbox_ref_identity_key,
    equation_link_from_payload,
    equation_link_is_bbox_only,
    equation_link_is_success,
    equation_link_labels,
    equation_link_status,
)
from doc_processing.references.equation_locator import (
    canonical_equation_label,
    parse_equation_locator,
)


class _StatusOnlyPayload(Mapping[str, object]):
    def __init__(self, status: str) -> None:
        self._status = status

    def __getitem__(self, key: str) -> object:
        if key == "status":
            return self._status
        raise AssertionError(f"unexpected payload hydration for {key}")

    def __iter__(self) -> Iterator[str]:
        return iter(("status",))

    def __len__(self) -> int:
        return 1


def test_equation_link_success_status_semantics() -> None:
    linked_statement = EquationLink.linked_statement(
        equation_labels=["2.1"],
        search_mode="near_then_global",
        semantic_resolution=EquationSemanticResolution(
            "resolved_owner",
            "registry",
            owner_statement_index=7,
        ),
        geometry_resolution=EquationGeometryResolution("none", "not_found"),
    )
    linked_bbox_only = EquationLink.linked_bbox_only(
        equation_labels=["2.1"],
        search_mode="near_then_global",
        semantic_resolution=EquationSemanticResolution("unresolved", "not_found"),
        geometry_resolution=EquationGeometryResolution(
            "exact_bbox",
            "near_bbox_tag",
            bbox_refs=({"global_block_index": 3},),
        ),
    )
    unresolved = EquationLink.unresolved(
        equation_labels=["2.1"],
        search_mode="near_then_global",
    )

    assert linked_statement.is_success
    assert linked_statement.is_bbox_only is False
    assert linked_bbox_only.is_success
    assert linked_bbox_only.is_bbox_only
    assert unresolved.is_success is False
    assert unresolved.is_bbox_only is False


def test_equation_link_separates_sparse_canonical_and_legacy_views() -> None:
    link = EquationLink.linked_statement(
        equation_labels=["2.1"],
        search_mode="near_then_global",
        semantic_resolution=EquationSemanticResolution(
            "resolved_owner",
            "registry",
            owner_statement_index=7,
        ),
        geometry_resolution=EquationGeometryResolution(
            "exact_bbox",
            "near_bbox_tag",
            bbox_refs=({"paper_id": "paper-1", "global_block_index": 3},),
            label_occurrence_count=1,
        ),
    )

    canonical = link.to_payload()
    compatibility = link.to_compatibility_payload()

    assert canonical == {
        "schema_version": EQUATION_LINK_SCHEMA_VERSION,
        "equation_labels": ["2.1"],
        "search_mode": "near_then_global",
        "semantic_resolution": {
            "status": "resolved_owner",
            "method": "registry",
            "owner_statement_index": 7,
        },
        "geometry_resolution": {
            "status": "resolved",
            "exactness": "exact_bbox",
            "method": "near_bbox_tag",
            "bbox_refs": [{"paper_id": "paper-1", "global_block_index": 3}],
            "label_occurrence_count": 1,
        },
    }
    assert compatibility["status"] == "linked_statement"
    assert compatibility["linked_statement_indices"] == [7]
    assert compatibility["linked_bbox_refs"] == []
    assert compatibility["equation_bbox_matches"][0]["bbox_refs"] == [
        {"paper_id": "paper-1", "global_block_index": 3}
    ]
    assert compatibility["equation_bbox_matches"][0]["statement_indices"] == [7]


def test_equation_link_helpers_accept_minimal_status_payloads() -> None:
    assert equation_link_is_success({"status": "linked_statement"})
    assert equation_link_is_success({"status": "linked_bbox_only"})
    assert equation_link_is_bbox_only({"status": "linked_bbox_only"})
    assert equation_link_is_success({"status": "unresolved"}) is False
    assert equation_link_is_bbox_only({"status": "linked_statement"}) is False
    assert equation_link_status({"status": "linked_statement"}) == "linked_statement"


def test_equation_link_status_helpers_do_not_hydrate_nested_payload() -> None:
    assert equation_link_is_success(
        {"status": "linked_statement", "equation_bbox_matches": "bad"}
    )
    assert equation_link_is_bbox_only(
        {"status": "linked_bbox_only", "equation_bbox_matches": "bad"}
    )
    assert equation_link_is_success(_StatusOnlyPayload("linked_statement"))
    assert equation_link_is_bbox_only(_StatusOnlyPayload("linked_bbox_only"))


def test_equation_link_from_payload_handles_malformed_payloads_conservatively() -> None:
    assert equation_link_from_payload(None) is None
    with pytest.raises(EquationLinkPayloadError, match="status"):
        equation_link_from_payload({"status": 3})
    with pytest.raises(EquationLinkPayloadError, match="status"):
        equation_link_from_payload({"status": "not_found"})
    with pytest.raises(EquationLinkPayloadError, match="unsupported"):
        equation_link_from_payload({"schema_version": 999})
    with pytest.raises(EquationLinkPayloadError, match="status is required"):
        equation_link_from_payload(
            {
                "schema_version": EQUATION_LINK_SCHEMA_VERSION,
                "semantic_resolution": {
                    "status": "unresolved",
                    "method": "not_found",
                },
                "geometry_resolution": {
                    "exactness": "none",
                    "method": "not_found",
                },
            }
        )
    assert equation_link_is_success({"status": 3}) is False
    assert equation_link_is_bbox_only({"status": 3}) is False


def test_equation_link_from_payload_rejects_malformed_legacy_members() -> None:
    with pytest.raises(EquationLinkPayloadError, match="linked_statement_indices"):
        equation_link_from_payload(
            {
                "status": "linked_statement",
                "equation_labels": [3, "2.1"],
                "search_mode": 7,
                "statement_anchor_bboxes": ["bad", {"anchor_global_block_index": 1}],
                "equation_bbox_matches": [
                    "bad",
                    {
                        "equation_label": 42,
                        "source": None,
                        "bbox_refs": ["bad", {"paper_id": "paper-1"}],
                        "statement_indices": [True, 7, "bad"],
                    },
                ],
                "linked_statement_indices": [True, 9, "bad"],
                "linked_bbox_refs": ["bad", {"global_block_index": 3}],
            }
        )


def test_equation_link_labels_normalize_dedupe_without_full_payload_validation() -> (
    None
):
    payload = {
        "status": 3,
        "equation_labels": ["(2.1)", "2.1", " Eq:Main ", ""],
    }

    assert equation_link_labels(payload) == ["2.1", "eq:main"]
    assert equation_link_labels({"equation_labels": "2.1"}) == []
    assert equation_link_labels(None) == []


def test_equation_bbox_ref_identity_key_uses_dedupe_fields() -> None:
    ref = {
        "paper_id": "paper-1",
        "page_index": 0,
        "block_index": 1,
        "global_block_index": 3,
        "matched_equation_label": "2.1",
        "bbox_2d": [0, 0, 1, 1],
        "distance_to_anchor": 2,
    }

    assert equation_bbox_ref_identity_key(ref) == (
        "paper-1",
        0,
        1,
        3,
        "2.1",
    )


def test_equation_locator_canonicalizes_simple_dotted_and_tagged_surfaces() -> None:
    for surface in ("4", "(4)", r"\tag{4}", r"\tag*{4}"):
        assert canonical_equation_label(surface) == "4"
    assert canonical_equation_label(r"x = y \tag{4}") == "4"
    assert canonical_equation_label("(A.2)") == "a.2"

    tag = parse_equation_locator(r"\tag*{4}")
    assert tag is not None
    assert tag.raw_surface == r"\tag*{4}"
    assert tag.surface_kind == "tex_tag"


def test_bare_simple_parenthetical_requires_equation_context() -> None:
    assert parse_equation_locator("(4)") is None
    typed = parse_equation_locator("(4)", equation_typed=True)
    explicit = parse_equation_locator("Equation (4)")
    assert typed is not None and typed.surface_kind == "bare_parenthetical"
    assert explicit is not None and explicit.surface_kind == "explicit_equation"


def test_explicit_semantic_and_geometry_payloads_round_trip() -> None:
    link = EquationLink.linked_equation(
        equation_labels=["4"],
        search_mode="semantic_only",
        semantic_resolution=EquationSemanticResolution(
            status="resolved_target",
            method="tex_aux_equation_target",
            target_identity={"target_id": "eq-4", "display_label": "4"},
        ),
        geometry_resolution=EquationGeometryResolution(
            exactness="none",
            method="geometry_disabled",
        ),
    )

    hydrated = equation_link_from_payload(link.to_payload())
    assert hydrated is not None
    assert hydrated.semantic_resolution == link.semantic_resolution
    assert hydrated.geometry_resolution == link.geometry_resolution


def test_legacy_payload_hydrates_separate_outcomes() -> None:
    hydrated = equation_link_from_payload(
        {
            "status": "linked_statement",
            "equation_labels": ["4"],
            "linked_statement_indices": [2],
            "linked_bbox_refs": [{"global_block_index": 7}],
        }
    )
    assert hydrated is not None
    assert hydrated.semantic_resolution is not None
    assert hydrated.semantic_resolution.owner_statement_index == 2
    assert hydrated.geometry_resolution is not None
    assert hydrated.geometry_resolution.exactness == "exact_bbox"


def test_historical_dual_payload_allows_bbox_data_only_in_match_alias() -> None:
    payload = {
        "status": "linked_statement",
        "equation_labels": ["4"],
        "linked_statement_indices": [2],
        "linked_bbox_refs": [],
        "equation_bbox_matches": [
            {
                "equation_label": "4",
                "source": "near_bbox_tag",
                "bbox_refs": [{"global_block_index": 7}],
                "statement_indices": [2],
            }
        ],
        "semantic_resolution": {
            "status": "resolved_owner",
            "method": "registry",
            "owner_statement_index": 2,
        },
        "geometry_resolution": {
            "exactness": "exact_bbox",
            "method": "near_bbox_tag",
            "bbox_refs": [{"global_block_index": 7}],
            "owner_regions": [],
            "label_occurrence_count": 1,
            "marker_omitted": False,
            "global_fallback": False,
            "excluded_source_count": 0,
        },
    }

    hydrated = equation_link_from_payload(payload)

    assert hydrated is not None
    assert hydrated.geometry_resolution.bbox_refs == ({"global_block_index": 7},)


@pytest.mark.parametrize(
    ("semantic", "geometry", "expected_status"),
    [
        (
            EquationSemanticResolution(
                "resolved_owner", "registry", owner_statement_index=2
            ),
            EquationGeometryResolution(
                "exact_bbox", "near_bbox_tag", bbox_refs=({"page_index": 0},)
            ),
            "linked_statement",
        ),
        (
            EquationSemanticResolution(
                "resolved_owner", "registry", owner_statement_index=2
            ),
            EquationGeometryResolution(
                "inferred_bbox", "owner_body", bbox_refs=({"page_index": 0},)
            ),
            "linked_statement",
        ),
        (
            EquationSemanticResolution(
                "resolved_owner", "registry", owner_statement_index=2
            ),
            EquationGeometryResolution("none", "not_found"),
            "linked_statement",
        ),
        (
            EquationSemanticResolution("unresolved", "owner_not_found"),
            EquationGeometryResolution(
                "exact_bbox", "global_unique_bbox_tag", bbox_refs=({"page_index": 0},)
            ),
            "unresolved",
        ),
        (
            EquationSemanticResolution(
                "ambiguous",
                "duplicate_registry",
                alternatives=(
                    {"owner_statement_index": 2},
                    {"owner_statement_index": 4},
                ),
            ),
            EquationGeometryResolution("none", "not_found"),
            "unresolved",
        ),
        (
            EquationSemanticResolution("unresolved", "owner_not_found"),
            EquationGeometryResolution("none", "not_found"),
            "unresolved",
        ),
    ],
)
def test_equation_link_valid_semantic_geometry_combinations(
    semantic: EquationSemanticResolution,
    geometry: EquationGeometryResolution,
    expected_status: str,
) -> None:
    link = EquationLink(semantic, geometry, ("4",))

    assert link.status == expected_status


def test_global_geometry_is_an_explicit_suggestion() -> None:
    geometry = EquationGeometryResolution(
        "exact_bbox",
        "global_unique_bbox_tag",
        bbox_refs=({"global_block_index": 7},),
    )

    assert geometry.status == "suggested"
    assert geometry.to_payload()["status"] == "suggested"


def test_suggested_geometry_retains_candidates_without_legacy_success_projection() -> (
    None
):
    link = EquationLink(
        EquationSemanticResolution("unresolved", "owner_not_found"),
        EquationGeometryResolution(
            "inferred_bbox",
            "near_bbox_paren_text_mention_preceding",
            bbox_refs=({"global_block_index": 7},),
            status="suggested",
        ),
        ("4",),
    )

    payload = link.to_compatibility_payload()

    assert payload["status"] == "unresolved"
    assert payload["linked_bbox_refs"] == []
    assert payload["equation_bbox_matches"][0]["bbox_refs"] == [
        {"global_block_index": 7}
    ]
    assert equation_link_is_success(payload) is False


def test_old_v2_suggested_bbox_success_alias_hydrates_to_safe_projection() -> None:
    link = EquationLink(
        EquationSemanticResolution("unresolved", "owner_not_found"),
        EquationGeometryResolution(
            "exact_bbox",
            "global_unique_bbox_tag",
            bbox_refs=({"global_block_index": 7},),
        ),
        ("4",),
    )
    old_payload = link.to_payload()
    old_payload.update(
        {
            "status": "linked_bbox_only",
            "statement_anchor_bboxes": [],
            "equation_bbox_matches": [
                match.to_payload() for match in link.equation_bbox_matches
            ],
            "linked_statement_indices": [],
            "linked_bbox_refs": [{"global_block_index": 7}],
        }
    )

    hydrated = equation_link_from_payload(old_payload)

    assert hydrated is not None
    safe_payload = hydrated.to_compatibility_payload()
    assert safe_payload["status"] == "unresolved"
    assert safe_payload["linked_bbox_refs"] == []
    assert safe_payload["equation_bbox_matches"] == old_payload["equation_bbox_matches"]

    old_payload["linked_bbox_refs"] = [{"global_block_index": 99}]
    with pytest.raises(EquationLinkPayloadError, match="status contradicts"):
        equation_link_from_payload(old_payload)


def test_equation_link_rejects_owner_region_without_semantic_owner() -> None:
    with pytest.raises(ValueError, match="owner-region geometry"):
        EquationLink(
            EquationSemanticResolution("unresolved", "owner_not_found"),
            EquationGeometryResolution(
                "owner_region",
                "owner_bounds",
                owner_regions=({"page_index": 0},),
            ),
        )


def test_dual_form_contradictions_reject_and_compatibility_cycle_is_stable() -> None:
    link = EquationLink(
        EquationSemanticResolution(
            "resolved_owner", "registry", owner_statement_index=2
        ),
        EquationGeometryResolution(
            "exact_bbox", "near_bbox_tag", bbox_refs=({"global_block_index": 7},)
        ),
        ("4",),
    )
    payload = link.to_compatibility_payload()
    hydrated = equation_link_from_payload(payload)

    assert hydrated is not None
    assert hydrated.to_compatibility_payload() == payload

    contradictory = dict(payload)
    contradictory["linked_statement_indices"] = [9]
    with pytest.raises(EquationLinkPayloadError, match="contradict"):
        equation_link_from_payload(contradictory)
