from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.chat import schemas as chat_schemas
from app.chat.context import selection_types
from app.chat.context.selection_types import (
    ChatSelectionDecodeError,
    chat_selection_from_storage_v1,
    chat_selection_to_storage_v1,
    chat_selections_from_storage_v1,
)
from app.documents.schemas import SelectionMarkdownLocation
from app.selection.contracts import (
    SelectionOffsetRange,
    SelectionStatementLabelInput,
)
from app.selection.debug_metrics import sanitize_selection_debug_metrics
from app.statement_index.types import MARKDOWN_LOCATION_KEYS
from tests.app.chat_selection_helpers import admitted_chat_selection


def _valid_pages() -> list[dict[str, object]]:
    return [
        {
            "page_index": 0,
            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
        }
    ]


def test_selection_markdown_location_contract_matches_statement_location_keys() -> None:
    expected = set(MARKDOWN_LOCATION_KEYS)

    assert set(SelectionMarkdownLocation.model_fields) == expected
    assert set(selection_types.ChatSelectionMarkdownLocation.model_fields) == expected


def test_chat_selection_uses_neutral_selection_value_contracts() -> None:
    assert selection_types.SelectionOffsetRange is SelectionOffsetRange
    assert selection_types.SelectionStatementLabelInput is SelectionStatementLabelInput


def test_active_selection_request_builds_frozen_snapshot_without_debug_metrics() -> (
    None
):
    document_id = uuid4()
    request = chat_schemas.ActiveSelectionRequest.model_validate(
        {
            "document_id": str(document_id).upper(),
            "text": "  selected text\n",
            "pages": _valid_pages(),
            "debug_metrics": {"selected_line_count": 2},
        }
    )

    snapshot = admitted_chat_selection(request)

    assert snapshot.document_id == document_id
    assert isinstance(snapshot.document_id, UUID)
    assert snapshot.text == "  selected text\n"
    assert not hasattr(snapshot, "debug_metrics")
    assert chat_selection_to_storage_v1(snapshot)["document_id"] == str(document_id)
    with pytest.raises(ValidationError, match="frozen"):
        snapshot.text = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="frozen"):
        snapshot.pages[0].page_index = 3  # type: ignore[misc]


def test_chat_selection_snapshot_metadata_round_trip_preserves_complete_shape() -> None:
    document_id = uuid4()
    request = chat_schemas.ActiveSelectionRequest.model_validate(
        {
            "document_id": str(document_id),
            "text": " exact selected text ",
            "raw_pdf_text": "raw PDF text",
            "pages": _valid_pages(),
            "source_offsets": {"start": 10, "end": 30},
            "sentence_indices": [0, 2],
            "statements": [
                {
                    "statement_index": 4,
                    "name": "Theorem 2",
                    "statement_type": "Theorem",
                    "author_label": "2",
                    "labels": [
                        {"kind": "author_label", "type": "theorem", "label": "2"}
                    ],
                    "references": [1],
                    "used_by": [7],
                    "reference_names": ["Lemma 1"],
                    "used_by_names": ["Corollary 3"],
                    "matched_parts": ["statement", "proof"],
                    "coverage": 0.75,
                    "markdown_location": {
                        "start_line": 2,
                        "end_line": 4,
                        "start_offset": 10,
                        "end_offset": 30,
                    },
                    "proof_markdown_location": {
                        "start_line": None,
                        "end_line": None,
                        "start_offset": None,
                        "end_offset": None,
                    },
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 10, "end": 20},
                "expanded_offsets": {"start": 10, "end": 30},
                "threshold": 0.5,
                "expanded_statement_indices": [4],
                "expanded_statement_names": ["Theorem 2"],
            },
            "debug_metrics": {"selected_line_count": 2},
        }
    )
    snapshot = admitted_chat_selection(request, document_title="Document title")

    metadata = chat_selection_to_storage_v1(snapshot)
    hydrated = chat_selection_from_storage_v1(metadata)

    assert chat_selection_to_storage_v1(hydrated) == metadata
    assert type(hydrated.pages[0]) is selection_types.ChatSelectionPage
    assert hydrated.statements is not None
    assert type(hydrated.statements[0]) is selection_types.ChatSelectionStatement
    assert metadata["text"] == " exact selected text "
    assert metadata["source_offsets"] == {"start": 10, "end": 30}
    assert metadata["sentence_indices"] == [0, 2]
    assert metadata["statements"][0]["proof_markdown_location"] == {
        "start_line": None,
        "end_line": None,
        "start_offset": None,
        "end_offset": None,
    }
    assert "debug_metrics" not in metadata


def test_v1_hydration_does_not_readmit_valid_application_written_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "text": "application-written selection",
            "pages": _valid_pages(),
            "source_offsets": {"start": 10, "end": 20},
            "sentence_indices": [1],
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "labels": [
                        {"kind": "author_label", "type": "theorem", "label": "1"}
                    ],
                    "coverage": 0.75,
                    "markdown_location": {
                        "start_line": 1,
                        "end_line": 2,
                        "start_offset": 10,
                        "end_offset": 20,
                    },
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 10, "end": 20},
                "expanded_offsets": {"start": 10, "end": 30},
                "threshold": 0.5,
                "expanded_statement_indices": [1],
            },
        }
    )
    stored = chat_selection_to_storage_v1(selection)

    def fail_validation(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("stored selections must not re-enter model validation")

    for model in (
        selection_types.ChatSelection,
        selection_types.ChatSelectionPage,
        selection_types.ChatSelectionRect,
        selection_types.ChatSelectionStatement,
        selection_types.ChatSelectionMarkdownLocation,
        selection_types.ChatSelectionExpansion,
        selection_types.SelectionOffsetRange,
        selection_types.SelectionStatementLabelInput,
    ):
        monkeypatch.setattr(model, "model_validate", classmethod(fail_validation))

    hydrated = chat_selection_from_storage_v1(stored)

    assert chat_selection_to_storage_v1(hydrated) == stored


def test_chat_selection_snapshot_preserves_null_only_source_offsets() -> None:
    document_id = uuid4()
    snapshot = admitted_chat_selection(
        {
            "document_id": str(document_id),
            "text": "selected",
            "pages": _valid_pages(),
            "source_offsets": {"start": None, "end": None},
        }
    )

    metadata = chat_selection_to_storage_v1(snapshot)

    assert metadata["source_offsets"] == {"start": None, "end": None}
    assert (
        chat_selection_to_storage_v1(chat_selection_from_storage_v1(metadata))
        == metadata
    )


def test_selection_v1_codec_preserves_omitted_and_explicit_empty_fields() -> None:
    omitted = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "text": "omitted",
            "pages": _valid_pages(),
        }
    )
    explicit_top_level_empty = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "text": "explicit top-level empty",
            "pages": _valid_pages(),
            "sentence_indices": [],
            "statements": [],
        }
    )
    explicit_nested_empty = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "text": "explicit nested empty",
            "pages": _valid_pages(),
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "labels": [],
                    "references": [],
                    "used_by": [],
                    "reference_names": [],
                    "used_by_names": [],
                    "matched_parts": [],
                    "markdown_location": {
                        "start_line": None,
                        "end_line": None,
                        "start_offset": None,
                        "end_offset": None,
                    },
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 1, "end": 2},
                "expanded_offsets": {"start": 1, "end": 3},
                "threshold": 0.5,
                "expanded_statement_indices": [],
                "expanded_statement_names": [],
            },
        }
    )

    omitted_storage = chat_selection_to_storage_v1(omitted)
    top_level_storage = chat_selection_to_storage_v1(explicit_top_level_empty)
    nested_storage = chat_selection_to_storage_v1(explicit_nested_empty)

    assert "sentence_indices" not in omitted_storage
    assert "statements" not in omitted_storage
    assert top_level_storage["sentence_indices"] == []
    assert top_level_storage["statements"] == []
    statement_storage = nested_storage["statements"][0]
    for field in (
        "labels",
        "references",
        "used_by",
        "reference_names",
        "used_by_names",
        "matched_parts",
    ):
        assert statement_storage[field] == []
    assert statement_storage["markdown_location"] == {
        "start_line": None,
        "end_line": None,
        "start_offset": None,
        "end_offset": None,
    }
    assert nested_storage["selection_expansion"]["expanded_statement_names"] == []
    for storage in (omitted_storage, top_level_storage, nested_storage):
        assert (
            chat_selection_to_storage_v1(chat_selection_from_storage_v1(storage))
            == storage
        )


@pytest.mark.parametrize(
    "explicit_null",
    [
        {"document_title": None},
        {"raw_pdf_text": None},
        {"source_offsets": None},
        {"sentence_indices": None},
        {"statements": None},
        {"selection_expansion": None},
        {
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "markdown_location": None,
                }
            ]
        },
        {
            "selection_expansion": {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [1],
                "expanded_statement_names": None,
            }
        },
    ],
)
def test_snapshot_hydration_rejects_undocumented_explicit_nulls(
    explicit_null: dict[str, object],
) -> None:
    metadata = {
        "document_id": str(uuid4()),
        "text": "selected",
        "pages": _valid_pages(),
        **explicit_null,
    }

    with pytest.raises(ChatSelectionDecodeError, match="undecodable"):
        chat_selection_from_storage_v1(metadata)


def test_snapshot_is_detached_from_request_and_serialized_metadata() -> None:
    request = chat_schemas.ActiveSelectionRequest.model_validate(
        {
            "document_id": str(uuid4()),
            "text": "selected",
            "pages": _valid_pages(),
            "source_offsets": {"start": 10, "end": 20},
            "statements": [
                {
                    "statement_index": 4,
                    "name": "Theorem 2",
                    "labels": [
                        {"kind": "author_label", "type": "theorem", "label": "2"}
                    ],
                    "reference_names": ["Lemma 1"],
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 10, "end": 20},
                "expanded_offsets": {"start": 10, "end": 30},
                "threshold": 0.5,
                "expanded_statement_indices": [4],
            },
        }
    )

    snapshot = admitted_chat_selection(request)

    assert request.statements is not None
    assert snapshot.statements is not None
    assert request.selection_expansion is not None
    assert snapshot.selection_expansion is not None
    assert snapshot.statements[0] is request.statements[0]
    assert snapshot.statements[0].labels[0] is request.statements[0].labels[0]
    assert snapshot.selection_expansion is request.selection_expansion

    assert request.source_offsets is not None
    assert snapshot.source_offsets is request.source_offsets
    with pytest.raises(ValidationError, match="frozen"):
        request.source_offsets.start = 11  # type: ignore[misc]
    request.statements.clear()
    request.pages.clear()

    metadata = chat_selection_to_storage_v1(snapshot)
    metadata["source_offsets"]["start"] = 12
    metadata["statements"][0]["labels"][0]["label"] = "mutated"
    metadata["statements"][0]["reference_names"].append("mutated")
    metadata["selection_expansion"]["expanded_statement_indices"].append(99)

    assert snapshot.source_offsets is not None
    assert snapshot.source_offsets.start == 10
    assert snapshot.pages[0].rects
    assert snapshot.statements[0].labels[0].label == "2"
    assert snapshot.statements[0].reference_names == ("Lemma 1",)
    assert snapshot.selection_expansion.expanded_statement_indices == (4,)


def test_old_statement_without_markdown_locations_hydrates_by_default() -> None:
    document_id = uuid4()
    metadata = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": _valid_pages(),
        "statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                "matched_parts": ["statement"],
            }
        ],
    }

    snapshot = chat_selection_from_storage_v1(metadata)

    assert snapshot.statements is not None
    assert "markdown_location" not in snapshot.statements[0].model_fields_set
    assert "proof_markdown_location" not in snapshot.statements[0].model_fields_set
    assert chat_selection_to_storage_v1(snapshot) == metadata


@pytest.mark.parametrize(
    ("stored_location", "expected_location"),
    [
        (
            {},
            {
                "start_line": None,
                "end_line": None,
                "start_offset": None,
                "end_offset": None,
            },
        ),
        (
            {"start_line": 2, "end_offset": 30},
            {
                "start_line": 2,
                "end_line": None,
                "start_offset": None,
                "end_offset": 30,
            },
        ),
    ],
)
@pytest.mark.parametrize(
    "location_key", ["markdown_location", "proof_markdown_location"]
)
def test_snapshot_hydrates_empty_and_partial_legacy_markdown_locations(
    location_key: str,
    stored_location: dict[str, int],
    expected_location: dict[str, int | None],
) -> None:
    metadata = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": _valid_pages(),
        "statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                location_key: stored_location,
            }
        ],
    }

    snapshot = chat_selection_from_storage_v1(metadata)

    assert snapshot.statements is not None
    location = getattr(snapshot.statements[0], location_key)
    assert location is not None
    assert {
        "start_line": location.start_line,
        "end_line": location.end_line,
        "start_offset": location.start_offset,
        "end_offset": location.end_offset,
    } == expected_location


@pytest.mark.parametrize("field", MARKDOWN_LOCATION_KEYS)
@pytest.mark.parametrize("invalid_value", [True, "2", 0.0])
@pytest.mark.parametrize(
    "location_key", ["markdown_location", "proof_markdown_location"]
)
def test_snapshot_hydration_rejects_coerced_markdown_location_integers(
    location_key: str,
    field: str,
    invalid_value: object,
) -> None:
    location: dict[str, object] = {
        "start_line": 1,
        "end_line": 2,
        "start_offset": 3,
        "end_offset": 4,
    }
    location[field] = invalid_value
    metadata = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": _valid_pages(),
        "statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                location_key: location,
            }
        ],
    }

    with pytest.raises(ChatSelectionDecodeError, match="undecodable"):
        chat_selection_from_storage_v1(metadata)


@pytest.mark.parametrize("invalid_coverage", [True, "0.5"])
def test_snapshot_hydration_rejects_coerced_statement_coverage(
    invalid_coverage: object,
) -> None:
    metadata = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": _valid_pages(),
        "statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                "coverage": invalid_coverage,
            }
        ],
    }

    with pytest.raises(ChatSelectionDecodeError, match="undecodable"):
        chat_selection_from_storage_v1(metadata)


@pytest.mark.parametrize(
    "stored",
    [
        {"document_id": str(uuid4()), "text": "selected", "pages": []},
        {"document_id": "not-a-uuid", "text": "selected", "pages": _valid_pages()},
        {"document_id": str(uuid4()), "text": "selected"},
    ],
)
def test_snapshot_hydration_fails_loudly_for_impossible_stored_shape(
    stored: dict[str, object],
) -> None:
    with pytest.raises(ChatSelectionDecodeError, match="undecodable"):
        chat_selection_from_storage_v1(stored)

    with pytest.raises(ChatSelectionDecodeError, match="member 0"):
        chat_selections_from_storage_v1([stored], require_non_empty=True)


def test_manual_selection_parser_family_is_deleted() -> None:
    assert "SelectionInput" not in selection_types.__dict__
    assert "SelectionInputs" not in selection_types.__dict__
    assert "selection_input_from_metadata" not in selection_types.__dict__
    assert "selection_inputs_from_metadata" not in selection_types.__dict__
    assert "selections_without_debug_metrics" not in selection_types.__dict__


def test_sanitize_selection_debug_metrics_copies_index_lists() -> None:
    selected_page_indices = [0, 1]
    expanded_statement_indices = [2, 3]

    metrics = sanitize_selection_debug_metrics(
        {
            "selected_page_indices": selected_page_indices,
            "expanded_statement_indices": expanded_statement_indices,
        }
    )

    assert metrics is not None
    assert metrics["selected_page_indices"] == [0, 1]
    assert metrics["expanded_statement_indices"] == [2, 3]
    assert metrics["selected_page_indices"] is not selected_page_indices
    assert metrics["expanded_statement_indices"] is not expanded_statement_indices


def test_sanitize_selection_debug_metrics_keeps_directional_evidence() -> None:
    metrics = sanitize_selection_debug_metrics(
        {
            "raw_coverage": 0.75,
            "candidate_excess_token_count": 3,
            "candidate_excess_ratio": 0.5,
            "candidate_extra_token_budget": 12,
            "unmatched_raw_only_at_edges": True,
            "raw_edge_outcome_reason": "raw_edges_spliced",
            "ordered_correspondence_count": 6,
            "raw_edge_policy_id": "selection-directional-evidence-v1",
            "normalization_profile_id": "rendered-alignment-tokens-v1",
            "partial_line_outcome": "smallest_mapped_fragment",
            "partial_line_ambiguous": False,
            "partial_line_genuinely_partial_width": True,
            "inpainting_gap_count": 2,
            "inpainting_accepted_gap_count": 1,
            "inpainting_rejected_gap_count": 1,
            "text_match_score_semantics": (
                "legacy_sequence_matcher_ratio_v1_not_used_for_policy"
            ),
        }
    )

    assert metrics is not None
    assert metrics["raw_coverage"] == 0.75
    assert metrics["raw_edge_outcome_reason"] == "raw_edges_spliced"
    assert metrics["partial_line_outcome"] == "smallest_mapped_fragment"
    assert metrics["partial_line_genuinely_partial_width"] is True
    assert metrics["inpainting_accepted_gap_count"] == 1


def test_sanitize_selection_debug_metrics_reconciles_gap_compatibility_fields() -> None:
    metrics = sanitize_selection_debug_metrics(
        {
            "inpainting_gap_count": 99,
            "inpainting_accepted_gap_count": 2,
            "inpainting_rejected_gap_count": 98,
            "inpainting_crossing_gap_count": 3,
            "inpainting_over_budget_gap_count": 4,
        }
    )

    assert metrics is not None
    assert metrics["inpainting_rejected_gap_count"] == 7
    assert metrics["inpainting_gap_count"] == 9
