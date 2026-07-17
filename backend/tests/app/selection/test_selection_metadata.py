from __future__ import annotations

import pytest

from app.chat.context.selection_types import (
    SelectionMarkdownLocationInput,
    selection_input_from_metadata,
)
from app.documents.schemas import SelectionMarkdownLocation
from app.selection.debug_metrics import sanitize_selection_debug_metrics
from app.statement_index.types import MARKDOWN_LOCATION_KEYS


def _valid_pages() -> list[dict[str, object]]:
    return [
        {
            "page_index": 0,
            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
        }
    ]


def _valid_selection_metadata(**overrides: object) -> dict[str, object]:
    metadata: dict[str, object] = {
        "document_id": "doc-1",
        "text": "selected",
        "pages": _valid_pages(),
    }
    metadata.update(overrides)
    return metadata


def test_selection_markdown_location_contract_matches_statement_location_keys() -> None:
    expected = set(MARKDOWN_LOCATION_KEYS)

    assert set(SelectionMarkdownLocation.model_fields) == expected
    assert set(SelectionMarkdownLocationInput.__annotations__) == expected


def test_selection_input_from_metadata_parses_minimal_selection_fresh() -> None:
    metadata = _valid_selection_metadata(
        text="selected text",
        unexpected="dropped",
    )

    parsed = selection_input_from_metadata(metadata)

    assert parsed == {
        "document_id": "doc-1",
        "pages": _valid_pages(),
        "text": "selected text",
    }
    assert parsed is not metadata
    assert parsed is not None
    assert parsed["pages"] is not metadata["pages"]
    assert parsed["pages"][0] is not metadata["pages"][0]


def test_selection_input_from_metadata_preserves_valid_debug_metrics() -> None:
    metadata = _valid_selection_metadata(
        debug_metrics={
            "selected_page_indices": [0],
            "expanded_statement_indices": [1, 2],
            "raw_text_length": "invalid",
        },
    )

    selection = selection_input_from_metadata(metadata)

    assert selection is not None
    assert selection["debug_metrics"] == {
        "selected_page_indices": [0],
        "expanded_statement_indices": [1, 2],
    }


def test_selection_input_from_metadata_preserves_statement_locations() -> None:
    metadata = _valid_selection_metadata(
        statements=[
            {
                "statement_index": 1,
                "name": "Theorem 1",
                "statement_type": "theorem",
                "author_label": None,
                "system_number": "1",
                "labels": [{"kind": "number", "value": "1"}],
                "references": [2],
                "used_by": [3],
                "reference_names": ["Lemma 1"],
                "used_by_names": ["Corollary 1"],
                "matched_parts": ["Theorem"],
                "coverage": 0.75,
                "markdown_location": {
                    "start_line": 10,
                    "end_line": 12,
                    "start_offset": 100,
                    "end_offset": 150,
                },
                "proof_markdown_location": {
                    "start_line": 13,
                    "end_line": 20,
                    "start_offset": 151,
                    "end_offset": 300,
                },
            }
        ],
    )

    selection = selection_input_from_metadata(metadata)

    assert selection is not None
    assert selection["statements"] == metadata["statements"]


def test_selection_input_from_metadata_preserves_selection_expansion() -> None:
    metadata = _valid_selection_metadata(
        selection_expansion={
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1, 2],
            "expanded_statement_names": ["Theorem 1"],
        },
    )

    selection = selection_input_from_metadata(metadata)

    assert selection is not None
    assert selection["selection_expansion"] == metadata["selection_expansion"]


def test_selection_input_from_metadata_preserves_optional_source_and_sentence_fields() -> (
    None
):
    metadata = _valid_selection_metadata(
        source_offsets={"start": 1, "end": 5},
        sentence_indices=[0, 2],
    )

    selection = selection_input_from_metadata(metadata)

    assert selection is not None
    assert selection["source_offsets"] == {"start": 1, "end": 5}
    assert selection["sentence_indices"] == [0, 2]


def test_selection_input_from_metadata_accepts_old_statements_without_locations() -> (
    None
):
    metadata = {
        "document_id": "doc-1",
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

    assert selection_input_from_metadata(metadata) == {
        "document_id": "doc-1",
        "pages": _valid_pages(),
        "text": "selected text",
        "statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                "matched_parts": ["statement"],
            }
        ],
    }


def test_selection_input_from_metadata_rejects_missing_required_fields() -> None:
    assert selection_input_from_metadata({"text": "selected", "pages": []}) is None
    assert selection_input_from_metadata({"document_id": "doc-1", "pages": []}) is None
    assert (
        selection_input_from_metadata({"document_id": "doc-1", "text": "selected"})
        is None
    )


def test_selection_input_from_metadata_rejects_invalid_pages_and_rects() -> None:
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [{"page_index": True, "rects": []}],
            }
        )
        is None
    )
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": "1", "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
            }
        )
        is None
    )
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": False, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
            }
        )
        is None
    )


def test_selection_input_from_metadata_rejects_malformed_statements() -> None:
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [],
                "statements": [{"statement_index": 1, "name": 2}],
            }
        )
        is None
    )
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [],
                "statements": [
                    {
                        "statement_index": 1,
                        "name": "Theorem 1",
                        "markdown_location": {"start_line": True},
                    }
                ],
            }
        )
        is None
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (
            "selection_expansion",
            {
                "original_offsets": {"start": None, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [1],
            },
        ),
        (
            "selection_expansion",
            {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": None, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [1],
            },
        ),
        (
            "selection_expansion",
            {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 2, "end": 1},
                "threshold": 0.5,
                "expanded_statement_indices": [1],
            },
        ),
        (
            "selection_expansion",
            {
                "original_offsets": {"start": -1, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [1],
            },
        ),
        (
            "selection_expansion",
            {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [False],
            },
        ),
        (
            "selection_expansion",
            {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [-1],
            },
        ),
        (
            "selection_expansion",
            {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": float("inf"),
                "expanded_statement_indices": [1],
            },
        ),
        (
            "selection_expansion",
            {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [1],
                "unexpected": "field",
            },
        ),
        ("sentence_indices", [-1]),
        ("sentence_indices", [0, -1]),
        ("source_offsets", {"start": -1, "end": 4}),
        ("source_offsets", {"start": 0, "end": -4}),
        ("source_offsets", {"start": 4, "end": 4}),
        ("source_offsets", {"start": 5, "end": 4}),
        ("source_offsets", {"start": None, "end": 4}),
        ("source_offsets", {"start": 0, "end": None}),
    ],
)
def test_selection_input_from_metadata_rejects_malformed_optional_fields(
    field: str,
    value: object,
) -> None:
    assert (
        selection_input_from_metadata(_valid_selection_metadata(**{field: value}))
        is None
    )


def test_selection_input_from_metadata_ignores_invalid_debug_metrics() -> None:
    assert selection_input_from_metadata(
        {
            "document_id": "doc-1",
            "text": "selected",
            "pages": _valid_pages(),
            "debug_metrics": "invalid",
        }
    ) == {
        "document_id": "doc-1",
        "pages": _valid_pages(),
        "text": "selected",
    }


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

    metrics["selected_page_indices"].append(99)
    metrics["expanded_statement_indices"].append(100)
    assert selected_page_indices == [0, 1]
    assert expanded_statement_indices == [2, 3]
