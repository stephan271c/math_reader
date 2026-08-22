from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.chat.context.assistant_metadata import (
    AssistantMetadataDecodeError,
    AssistantMessageMetadataV4,
    AssistantRagSourcesPart,
    assistant_metadata_from_storage,
    assistant_metadata_to_storage,
)


def _location() -> dict[str, int | None]:
    return {
        "start_line": 1,
        "end_line": 2,
        "start_offset": None,
        "end_offset": None,
    }


def _retrieve_output() -> dict[str, object]:
    statement = {
        "name": "Theorem 1",
        "references": [],
        "used_by": ["Corollary 2"],
    }
    return {
        "document_id": "doc-1",
        "document_title": "Notes",
        "document_ref": "D1",
        "chunk_id": "chunk-1",
        "source_ref": "chunk-1",
        "citation_id": "doc-1:chunk:chunk-1",
        "score": 0.9,
        "text": "Retrieved text",
        "markdown_location": _location(),
        "statements": [statement],
    }


def _read_output() -> dict[str, object]:
    return {
        "document_id": "doc-1",
        "title": "Notes",
        "content_type": "ocr_markdown",
        "line_numbering": "1-indexed",
        "offset": 1,
        "limit": 10,
        "total_lines": 10,
        "start_line": 1,
        "end_line": 10,
        "has_more": False,
        "next_offset": None,
        "truncated_by": None,
        "text": "00001 | Notes",
    }


def _statement_output() -> dict[str, object]:
    return {
        "document_id": "doc-1",
        "document_title": "Notes",
        "name": "Theorem 1",
        "statement": "Statement",
        "proof": None,
        "markdown_location": _location(),
        "proof_markdown_location": _location(),
        "equations": ["(1)"],
        "references": [],
        "used_by": [],
        "name_resolution": {
            "method": "exact",
            "type_match_method": None,
            "ambiguous": False,
            "candidate_count": 1,
        },
    }


def _tool_parts() -> list[dict[str, object]]:
    definitions = [
        (
            "tool-list_project_documents",
            {},
            [{"id": "doc-1", "title": "Notes", "status": "fully_indexed"}],
            "Listing documents",
        ),
        (
            "tool-retrieve_project_context",
            {"query": "theorem"},
            [_retrieve_output()],
            "Retrieving context",
        ),
        (
            "tool-read_file",
            {"document_id": None},
            _read_output(),
            "Reading PDF markdown",
        ),
        (
            "tool-statement_search",
            {"query": "Theorem 1"},
            _statement_output(),
            "Using statement search",
        ),
        (
            "tool-external_source_search",
            {"query": "compactness"},
            {},
            "Searching references",
        ),
        (
            "tool-external_source_fetch",
            {
                "source": "nlab",
                "article": "compactness",
                "offset": 1,
            },
            {},
            "Reading reference",
        ),
        (
            "tool-arxiv_search",
            {"query": "compactness"},
            {},
            "Searching arXiv",
        ),
        (
            "tool-arxiv_read",
            {"versioned_arxiv_id": "2012.40071v1"},
            {},
            "Reading arXiv",
        ),
    ]
    parts: list[dict[str, object]] = []
    for index, (part_type, tool_input, output, title) in enumerate(definitions):
        common = {
            "type": part_type,
            "toolCallId": f"call-{index}",
            "title": title,
        }
        parts.extend(
            (
                {
                    **common,
                    "state": "input-available",
                    "input": {"summary": title},
                },
                {
                    **common,
                    "state": "output-available",
                    "input": {"summary": title},
                },
                {
                    **common,
                    "state": "output-error",
                    "input": {"summary": title},
                    "errorText": f"Tool {index} failed",
                },
            )
        )
    return parts


def _data_parts() -> list[dict[str, object]]:
    line_region = {
        "page_index": 0,
        "bbox_2d": None,
        "global_line_index": 0,
        "block_index": None,
    }
    pdf_region = {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    return [
        {
            "type": "data-statement-search-source",
            "id": "statement-1",
            "data": {
                "citationId": "doc-1:statement:1",
                "documentId": "doc-1",
                "title": "Notes",
                "statementIndex": 1,
                "name": "Theorem 1",
                "target": {"kind": "lines", "regions": [line_region]},
            },
        },
        {
            "type": "data-rag-sources",
            "id": "retrieve-1",
            "data": {
                "sources": [
                    {
                        "citationId": "doc-1:chunk:chunk-1",
                        "sourceRef": "chunk-1",
                        "documentId": "doc-1",
                        "chunkId": "chunk-1",
                        "title": "Notes",
                        "target": {
                            "kind": "pdf",
                            "pageIndices": [0],
                            "regions": [pdf_region],
                        },
                        "snippet": None,
                    }
                ],
            },
        },
    ]


def _annotation_part() -> dict[str, object]:
    return {
        "type": "data-statement-mention-annotations",
        "data": {
            "occurrences": [
                {
                    "text_part_index": 2,
                    "start_utf16": 3,
                    "end_utf16": 14,
                    "overlap_group": None,
                    "statement_index": 4,
                    "statement_name": "Theorem 4.5",
                }
            ]
        },
    }


def test_every_v4_ui_variant_and_tool_state_round_trips_exactly() -> None:
    raw_parts = [
        {"type": "step-start"},
        {"type": "reasoning", "text": " exact reasoning ", "state": "done"},
        {"type": "text", "text": " exact answer\n", "state": "done"},
        *_tool_parts(),
        *_data_parts(),
        _annotation_part(),
    ]
    turn_id = uuid4()
    producer_id = uuid4()
    raw = {
        "message_schema_version": 4,
        "ui_parts": raw_parts,
        "empty_response": True,
        "citation_context": {"current_pdf_document_id": "doc-1"},
        "canonical_checkpoint": {
            "checkpoint_id": "checkpoint-1",
            "turn_id": str(turn_id),
            "producer_assistant_run_id": str(producer_id),
        },
    }
    admitted = AssistantMessageMetadataV4.model_validate(raw)
    stored = assistant_metadata_to_storage(admitted)

    hydrated = assistant_metadata_from_storage(stored, message_id=producer_id)

    assert hydrated == admitted
    assert assistant_metadata_to_storage(hydrated) == raw
    assert [part.type for part in hydrated.ui_parts] == [
        part["type"] for part in raw_parts
    ]


@pytest.mark.parametrize("raw_field", ["input", "output"])
def test_completed_tool_storage_rejects_broad_payload_fields(raw_field: str) -> None:
    part: dict[str, object] = {
        "type": "tool-retrieve_project_context",
        "toolCallId": "retrieve-1",
        "state": "output-available",
        "title": "Retrieving context",
        "input": {"summary": "Query: theorem"},
        raw_field: {"raw": "payload"},
    }
    with pytest.raises(AssistantMetadataDecodeError):
        assistant_metadata_from_storage(
            {"message_schema_version": 4, "ui_parts": [part]},
            message_id=uuid4(),
        )


def test_current_completed_tool_storage_requires_input_summary() -> None:
    with pytest.raises(AssistantMetadataDecodeError):
        assistant_metadata_from_storage(
            {
                "message_schema_version": 4,
                "ui_parts": [
                    {
                        "type": "tool-retrieve_project_context",
                        "toolCallId": "retrieve-1",
                        "state": "output-available",
                        "title": "Retrieving context",
                    }
                ],
            },
            message_id=uuid4(),
        )


def test_hydration_preserves_nested_omission_and_required_nulls() -> None:
    raw = {
        "message_schema_version": 4,
        "ui_parts": _data_parts(),
    }

    hydrated = assistant_metadata_from_storage(raw, message_id=uuid4())

    statement_part = hydrated.ui_parts[0]
    rag_part = hydrated.ui_parts[1]
    assert isinstance(rag_part, AssistantRagSourcesPart)
    assert rag_part.data.sources[0].target is not None
    assert "id" in statement_part.model_fields_set
    assert "id" in rag_part.model_fields_set
    assert assistant_metadata_to_storage(hydrated) == raw


def test_data_part_explicit_null_id_is_rejected_at_admission() -> None:
    with pytest.raises(ValidationError):
        AssistantMessageMetadataV4.model_validate(
            {
                "message_schema_version": 4,
                "ui_parts": [{**_data_parts()[1], "id": None}],
            }
        )


def test_reference_exact_text_and_url_round_trip_without_corpus_lookup() -> None:
    raw = {
        "message_schema_version": 4,
        "ui_parts": [
            {
                "type": "data-external-source-tool-result",
                "id": "reference-1",
                "data": {
                    "result_kind": "fetch",
                    "source_statuses": [],
                    "entries": [
                        {
                            "source": "wikipedia",
                            "article_id": "wikipedia:signed-article",
                            "upstream_source_key": "A/Zeta_widget_(fixture)",
                            "title": "Zeta widget (fixture)",
                            "canonical_url": "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
                            "section_label_or_tag": "Definition",
                            "exact_model_visible_text": "Exact historical Wikipedia text.",
                            "canonical_text": "Exact historical Wikipedia text.",
                            "result_kind": "fetch",
                        }
                    ],
                },
            }
        ],
    }

    hydrated = assistant_metadata_from_storage(raw, message_id=uuid4())

    assert assistant_metadata_to_storage(hydrated) == raw


@pytest.mark.parametrize(
    ("text_part_index", "end_utf16"),
    [(1, 11), (0, 12)],
)
def test_statement_mention_annotations_reject_invalid_part_relative_intervals(
    text_part_index: int,
    end_utf16: int,
) -> None:
    annotation = _annotation_part()
    occurrence = annotation["data"]["occurrences"][0]  # type: ignore[index]
    occurrence["text_part_index"] = text_part_index  # type: ignore[index]
    occurrence["start_utf16"] = 0  # type: ignore[index]
    occurrence["end_utf16"] = end_utf16  # type: ignore[index]

    with pytest.raises(ValidationError, match="statement mention"):
        AssistantMessageMetadataV4.model_validate(
            {
                "message_schema_version": 4,
                "ui_parts": [
                    {"type": "text", "text": "Theorem 4.5", "state": "done"},
                    annotation,
                ],
                "citation_context": {"current_pdf_document_id": "doc-1"},
            }
        )


def test_statement_mention_storage_rejects_whitespace_only_statement_name() -> None:
    annotation = _annotation_part()
    occurrence = annotation["data"]["occurrences"][0]  # type: ignore[index]
    occurrence["text_part_index"] = 0  # type: ignore[index]
    occurrence["start_utf16"] = 0  # type: ignore[index]
    occurrence["end_utf16"] = 11  # type: ignore[index]
    occurrence["statement_name"] = "   "  # type: ignore[index]

    with pytest.raises(AssistantMetadataDecodeError):
        assistant_metadata_from_storage(
            {
                "message_schema_version": 4,
                "ui_parts": [
                    {"type": "text", "text": "Theorem 4.5", "state": "done"},
                    annotation,
                ],
                "citation_context": {"current_pdf_document_id": "doc-1"},
            },
            message_id=uuid4(),
        )


def test_statement_mention_storage_rejects_removed_resolution_diagnostics() -> None:
    annotation = _annotation_part()
    occurrence = annotation["data"]["occurrences"][0]  # type: ignore[index]
    occurrence["text_part_index"] = 0  # type: ignore[index]
    occurrence["start_utf16"] = 0  # type: ignore[index]
    occurrence["end_utf16"] = 11  # type: ignore[index]
    occurrence["resolution"] = {"method": "exact"}  # type: ignore[index]

    with pytest.raises(AssistantMetadataDecodeError):
        assistant_metadata_from_storage(
            {
                "message_schema_version": 4,
                "ui_parts": [
                    {"type": "text", "text": "Theorem 4.5", "state": "done"},
                    annotation,
                ],
                "citation_context": {"current_pdf_document_id": "doc-1"},
            },
            message_id=uuid4(),
        )


def test_current_pdf_metadata_requires_finalized_statement_annotations() -> None:
    with pytest.raises(
        ValidationError,
        match="current PDF assistant metadata requires statement mention annotations",
    ):
        AssistantMessageMetadataV4.model_validate(
            {
                "message_schema_version": 4,
                "ui_parts": [{"type": "text", "text": "Theorem 4.5", "state": "done"}],
                "citation_context": {"current_pdf_document_id": "doc-1"},
            }
        )


def test_statement_annotations_require_current_pdf_metadata() -> None:
    annotation = _annotation_part()
    occurrence = annotation["data"]["occurrences"][0]  # type: ignore[index]
    occurrence["text_part_index"] = 0  # type: ignore[index]
    occurrence["start_utf16"] = 0  # type: ignore[index]
    occurrence["end_utf16"] = 11  # type: ignore[index]

    with pytest.raises(
        ValidationError,
        match="statement mention annotations require a current PDF document",
    ):
        AssistantMessageMetadataV4.model_validate(
            {
                "message_schema_version": 4,
                "ui_parts": [
                    {"type": "text", "text": "Theorem 4.5", "state": "done"},
                    annotation,
                ],
            }
        )


def test_required_line_region_null_is_not_invented_when_omitted() -> None:
    rag_part = _data_parts()[0]
    rag_part["data"]["target"]["regions"][0].pop("bbox_2d")  # type: ignore[index,union-attr]

    with pytest.raises(ValidationError, match="bbox_2d"):
        AssistantMessageMetadataV4.model_validate(
            {"message_schema_version": 4, "ui_parts": [rag_part]}
        )


def test_explicit_empty_ui_parts_are_rejected_at_admission() -> None:
    with pytest.raises(ValidationError, match="at least 1 item"):
        AssistantMessageMetadataV4.model_validate(
            {"message_schema_version": 4, "ui_parts": []}
        )


def test_unknown_top_level_internal_metadata_is_rejected() -> None:
    message_id = uuid4()
    raw = {
        "message_schema_version": 4,
        "ui_parts": [{"type": "step-start"}],
        "private_assistant_data": {
            "retained": True,
            "nested": [1, {"secret": "value"}],
        },
    }

    with pytest.raises(
        AssistantMetadataDecodeError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        assistant_metadata_from_storage(raw, message_id=message_id)


def test_malformed_supported_version_fails_with_message_context() -> None:
    message_id = uuid4()
    with pytest.raises(
        AssistantMetadataDecodeError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        assistant_metadata_from_storage(
            {"message_schema_version": 4, "ui_parts": [{}]},
            message_id=message_id,
        )


@pytest.mark.parametrize("version", [1, 2, 3, 4.0, 5, True])
def test_unsupported_version_fails_with_message_context(version: object) -> None:
    message_id = uuid4()
    with pytest.raises(
        AssistantMetadataDecodeError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        assistant_metadata_from_storage(
            {"message_schema_version": version},
            message_id=message_id,
        )


@pytest.mark.parametrize("empty_response", [False, 1, 1.0, "true"])
def test_hydration_rejects_non_boolean_true_empty_response(
    empty_response: object,
) -> None:
    message_id = uuid4()
    with pytest.raises(
        AssistantMetadataDecodeError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        assistant_metadata_from_storage(
            {
                "message_schema_version": 4,
                "ui_parts": [{"type": "step-start"}],
                "empty_response": empty_response,
            },
            message_id=message_id,
        )
