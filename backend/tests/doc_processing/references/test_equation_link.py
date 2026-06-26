from __future__ import annotations

from collections.abc import Iterator, Mapping

from doc_processing.references.equation_link import (
    EquationLabelMatch,
    EquationLink,
    equation_bbox_ref_identity_key,
    equation_link_from_payload,
    equation_link_is_bbox_only,
    equation_link_is_success,
    equation_link_labels,
    equation_link_status,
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
        statement_anchor_bboxes=[],
        equation_bbox_matches=[],
        linked_statement_indices=[7],
    )
    linked_bbox_only = EquationLink.linked_bbox_only(
        equation_labels=["2.1"],
        search_mode="near_then_global",
        statement_anchor_bboxes=[],
        equation_bbox_matches=[],
        linked_bbox_refs=[{"global_block_index": 3}],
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


def test_equation_link_to_payload_preserves_semantic_fields() -> None:
    match = EquationLabelMatch(
        equation_label="2.1",
        source="near_bbox_tag",
        bbox_refs=[{"paper_id": "paper-1", "global_block_index": 3}],
        statement_indices=[7],
    )

    payload = EquationLink.linked_statement(
        equation_labels=["2.1"],
        search_mode="near_then_global",
        statement_anchor_bboxes=[{"anchor_global_block_index": 1}],
        equation_bbox_matches=[match],
        linked_statement_indices=[7],
    ).to_payload()

    assert set(payload) == {
        "status",
        "equation_labels",
        "search_mode",
        "statement_anchor_bboxes",
        "equation_bbox_matches",
        "linked_statement_indices",
        "linked_bbox_refs",
    }
    assert payload == {
        "status": "linked_statement",
        "equation_labels": ["2.1"],
        "search_mode": "near_then_global",
        "statement_anchor_bboxes": [{"anchor_global_block_index": 1}],
        "equation_bbox_matches": [
            {
                "equation_label": "2.1",
                "source": "near_bbox_tag",
                "bbox_refs": [{"paper_id": "paper-1", "global_block_index": 3}],
                "statement_indices": [7],
            }
        ],
        "linked_statement_indices": [7],
        "linked_bbox_refs": [],
    }
    assert payload["equation_bbox_matches"][0]["equation_label"] == "2.1"
    assert payload["equation_bbox_matches"][0]["source"] == "near_bbox_tag"
    assert payload["equation_bbox_matches"][0]["bbox_refs"] == [
        {"paper_id": "paper-1", "global_block_index": 3}
    ]
    assert payload["equation_bbox_matches"][0]["statement_indices"] == [7]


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
    assert equation_link_from_payload({"status": 3}) is None
    assert equation_link_from_payload({"status": "not_found"}) is None
    assert equation_link_is_success({"status": 3}) is False
    assert equation_link_is_bbox_only({"status": 3}) is False


def test_equation_link_from_payload_keeps_lenient_nested_parse_behavior() -> None:
    link = equation_link_from_payload(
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

    assert link is not None
    assert link.status == "linked_statement"
    assert link.equation_labels == ["2.1"]
    assert link.search_mode == ""
    assert link.statement_anchor_bboxes == [{"anchor_global_block_index": 1}]
    assert len(link.equation_bbox_matches) == 1
    assert link.equation_bbox_matches[0].equation_label == ""
    assert link.equation_bbox_matches[0].source == ""
    assert link.equation_bbox_matches[0].bbox_refs == [{"paper_id": "paper-1"}]
    assert link.equation_bbox_matches[0].statement_indices == [7]
    assert link.linked_statement_indices == [9]
    assert link.linked_bbox_refs == [{"global_block_index": 3}]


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
