from __future__ import annotations

import ast
from pathlib import Path

import pytest

from app.chat.context.selection_types import (
    SelectionMarkdownLocationInput,
    selection_input_from_metadata,
)
from app.documents.schemas import SelectionMarkdownLocation
from app.selection_debug_metrics import sanitize_selection_debug_metrics
from app.statement_index.types import MARKDOWN_LOCATION_KEYS


def test_message_metadata_helpers_do_not_import_chat_request_schemas() -> None:
    source = Path("app/chat/runs/message_metadata.py").read_text()

    assert "app.chat.schemas" not in source
    assert "ActiveSelectionRequest" not in source
    assert "ChatEditRequest" not in source
    assert "ChatRerunRequest" not in source


def test_document_selection_schema_alias_imports_do_not_reappear() -> None:
    forbidden = {"Rect", "SelectionPageRequest"}
    offenders: list[str] = []
    for root in (Path("app"), Path("tests")):
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.module != "app.documents.schemas":
                    continue
                imported = {alias.name for alias in node.names}
                if imported & forbidden:
                    offenders.append(str(path))

    assert offenders == []


def test_selection_markdown_location_contract_matches_statement_location_keys() -> None:
    expected = set(MARKDOWN_LOCATION_KEYS)

    assert set(SelectionMarkdownLocation.model_fields) == expected
    assert set(SelectionMarkdownLocationInput.__annotations__) == expected


def test_selection_input_from_metadata_parses_minimal_selection_fresh() -> None:
    metadata = {
        "document_id": "doc-1",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": []}],
        "unexpected": "dropped",
    }

    parsed = selection_input_from_metadata(metadata)

    assert parsed == {
        "document_id": "doc-1",
        "pages": [{"page_index": 0, "rects": []}],
        "text": "selected text",
    }
    assert parsed is not metadata
    assert parsed is not None
    assert parsed["pages"] is not metadata["pages"]
    assert parsed["pages"][0] is not metadata["pages"][0]


def test_selection_input_from_metadata_copies_debug_metric_lists() -> None:
    selected_page_indices = [0]
    expanded_statement_indices = [1, 2]
    metadata = {
        "document_id": "doc-1",
        "text": "selected",
        "pages": [],
        "debug_metrics": {
            "selected_page_indices": selected_page_indices,
            "expanded_statement_indices": expanded_statement_indices,
        },
    }

    selection = selection_input_from_metadata(metadata)

    assert selection is not None
    debug_metrics = selection["debug_metrics"]
    assert debug_metrics is not None
    assert debug_metrics["selected_page_indices"] == [0]
    assert debug_metrics["expanded_statement_indices"] == [1, 2]
    assert debug_metrics["selected_page_indices"] is not selected_page_indices
    assert debug_metrics["expanded_statement_indices"] is not expanded_statement_indices

    debug_metrics["selected_page_indices"].append(99)
    debug_metrics["expanded_statement_indices"].append(100)
    assert selected_page_indices == [0]
    assert expanded_statement_indices == [1, 2]


def test_selection_input_from_metadata_parses_full_selection() -> None:
    metadata = {
        "document_id": "doc-1",
        "document_title": "Paper.pdf",
        "raw_pdf_text": None,
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2.5, "x1": 3, "y1": 4}],
            }
        ],
        "statements": [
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
        "selection_expansion": {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1, 2],
            "expanded_statement_names": ["Theorem 1"],
        },
    }

    assert selection_input_from_metadata(metadata) == {
        "document_id": "doc-1",
        "document_title": "Paper.pdf",
        "raw_pdf_text": None,
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.0}],
            }
        ],
        "text": "selected text",
        "statements": [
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
        "selection_expansion": {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1, 2],
            "expanded_statement_names": ["Theorem 1"],
        },
    }


def test_selection_input_from_metadata_accepts_old_statements_without_locations() -> (
    None
):
    metadata = {
        "document_id": "doc-1",
        "text": "selected text",
        "pages": [],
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
        "pages": [],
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
    "selection_expansion",
    [
        {
            "original_offsets": {"start": None, "end": 1},
            "expanded_offsets": {"start": 0, "end": 2},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": None, "end": 2},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 2, "end": 1},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": -1, "end": 1},
            "expanded_offsets": {"start": 0, "end": 2},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 2},
            "threshold": 0.5,
            "expanded_statement_indices": [False],
        },
        {
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 2},
            "threshold": 0.5,
            "expanded_statement_indices": [-1],
        },
        {
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 2},
            "threshold": float("inf"),
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 2},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
            "unexpected": "field",
        },
    ],
)
def test_selection_input_from_metadata_rejects_malformed_expansion(
    selection_expansion: dict[str, object],
) -> None:
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [],
                "selection_expansion": selection_expansion,
            }
        )
        is None
    )


@pytest.mark.parametrize("sentence_indices", [[-1], [0, -1]])
def test_selection_input_from_metadata_rejects_negative_sentence_indices(
    sentence_indices: list[int],
) -> None:
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [],
                "sentence_indices": sentence_indices,
            }
        )
        is None
    )


@pytest.mark.parametrize(
    "source_offsets",
    [
        {"start": -1, "end": 4},
        {"start": 0, "end": -4},
        {"start": 4, "end": 4},
        {"start": 5, "end": 4},
        {"start": None, "end": 4},
        {"start": 0, "end": None},
    ],
)
def test_selection_input_from_metadata_rejects_malformed_source_offsets(
    source_offsets: dict[str, int | None],
) -> None:
    assert (
        selection_input_from_metadata(
            {
                "document_id": "doc-1",
                "text": "selected",
                "pages": [],
                "source_offsets": source_offsets,
            }
        )
        is None
    )


def test_selection_input_from_metadata_ignores_invalid_debug_metrics() -> None:
    assert selection_input_from_metadata(
        {
            "document_id": "doc-1",
            "text": "selected",
            "pages": [],
            "debug_metrics": "invalid",
        }
    ) == {
        "document_id": "doc-1",
        "pages": [],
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
