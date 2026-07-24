from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from app.chat.context.message_metadata_types import (
    CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY,
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
)
from app.chat.enums import ChatMessageRole
from app.chat.public_metadata import (
    CurrentChatMessageMetadataInvalidError,
    PublicChatMessageMetadata,
    PublicUiPart,
    project_public_chat_message_metadata,
)


def _current_metadata(metadata: dict[str, object]) -> dict[str, object]:
    return {
        CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY: (
            CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION
        ),
        **metadata,
    }


def _public_dump(metadata: object) -> dict[str, object]:
    if isinstance(metadata, dict) and (
        CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY not in metadata
    ):
        metadata = _current_metadata(metadata)
    projected = project_public_chat_message_metadata(
        role=ChatMessageRole.ai,
        metadata=metadata,
    )
    assert projected is not None
    return projected.model_dump(mode="json", by_alias=True)


def _location() -> dict[str, int | None]:
    return {
        "start_line": 1,
        "end_line": 2,
        "start_offset": None,
        "end_offset": None,
    }


def _rag_source() -> dict[str, object]:
    return {
        "sourceId": "doc-1:chunk:chunk-1",
        "sourceRef": "chunk-1",
        "documentId": "doc-1",
        "documentRef": "D1",
        "documentTitle": "Notes",
        "chunkId": "chunk-1",
        "citationId": "doc-1:chunk:chunk-1",
        "title": "Notes",
        "pageIndices": [0],
        "markdownStartLine": None,
        "markdownEndLine": None,
        "line_regions": [],
        "pdf_regions": [],
        "snippet": None,
    }


def test_public_human_selections_project_only_card_and_navigation_fields() -> None:
    selection = {
        "document_id": "doc-1",
        "document_title": "Notes",
        "pages": [
            {
                "page_index": 1,
                "rects": [
                    {
                        "x0": 1,
                        "y0": 2,
                        "x1": 3,
                        "y1": 4,
                        "source_offset": 99,
                    }
                ],
                "alignment": {"checkpoint_id": "private"},
            }
        ],
        "text": "Selected theorem",
        "raw_pdf_text": "private raw PDF text",
        "source_offsets": {"start": 4, "end": 20},
        "sentence_indices": [3],
        "statements": [{"statement_index": 3, "name": "Theorem 3"}],
        "selection_expansion": {
            "original_offsets": {"start": 4, "end": 20},
            "expanded_offsets": {"start": 0, "end": 30},
            "threshold": 0.8,
            "expanded_statement_indices": [3],
        },
    }
    stored = _current_metadata(
        {"selections": [selection], "canonical_checkpoint": {"private": True}}
    )
    original = deepcopy(stored)

    projected = project_public_chat_message_metadata(
        role=ChatMessageRole.human,
        metadata=stored,
    )

    assert projected is not None
    assert projected.model_dump(mode="json") == {
        "selections": [
            {
                "document_id": "doc-1",
                "document_title": "Notes",
                "pages": [
                    {
                        "page_index": 1,
                        "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                    }
                ],
                "text": "Selected theorem",
            }
        ]
    }
    assert stored == original


def test_all_supported_public_ui_parts_keep_exact_renderer_payloads() -> None:
    retrieve_output = {
        "document_id": "doc-1",
        "document_title": "Notes",
        "document_ref": "D1",
        "chunk_id": "chunk-1",
        "source_ref": "chunk-1",
        "citation_id": "doc-1:chunk:chunk-1",
        "score": 0.9,
        "text": "Retrieved text",
        "markdown_location": _location(),
        "statements": [
            {
                "name": "Theorem 1",
                "statement_type": "theorem",
                "author_label": None,
                "system_number": "1",
                "statement": "Statement",
                "proof": None,
                "reference_names": [],
                "used_by_names": [],
                "markdown_location": {"start_line": 1, "end_line": 1},
                "proof_markdown_location": {
                    "start_line": None,
                    "end_line": None,
                    "start_offset": None,
                    "end_offset": None,
                },
            }
        ],
    }
    statement_output = {
        "document_id": "doc-1",
        "document_title": "Notes",
        "name": "Theorem 1",
        "statement": "Statement",
        "proof": None,
        "markdown_location": _location(),
        "proof_markdown_location": {
            "start_line": None,
            "end_line": None,
            "start_offset": None,
            "end_offset": None,
        },
        "equations": ["(1)"],
        "references": [],
        "used_by": [],
    }
    parts = [
        {"type": "step-start"},
        {"type": "text", "text": "Persisted text", "state": "done"},
        {"type": "reasoning", "text": "Reasoning", "state": "done"},
        {
            "type": "tool-list_project_documents",
            "toolCallId": "list-1",
            "state": "output-available",
            "input": {},
            "output": [{"id": "doc-1", "title": "Notes", "status": "fully_indexed"}],
            "title": "Listing documents",
        },
        {
            "type": "tool-retrieve_project_context",
            "toolCallId": "retrieve-1",
            "state": "output-available",
            "input": {"query": "theorem", "scope": None, "limit": 5},
            "output": [retrieve_output],
            "title": "Retrieving context",
        },
        {
            "type": "tool-read_file",
            "toolCallId": "read-1",
            "state": "output-available",
            "input": {"document_id": "doc-1", "offset": 1, "limit": 10},
            "output": {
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
            },
            "title": "Reading PDF markdown",
        },
        {
            "type": "tool-statement_search",
            "toolCallId": "statement-1",
            "state": "output-available",
            "input": {"query": "Theorem 1", "document_id": None},
            "output": statement_output,
            "title": "Using statement search",
        },
        {
            "type": "data-statement-search-source",
            "id": "statement-1",
            "data": {
                "toolCallId": "statement-1",
                "document_id": "doc-1",
                "document_title": "Notes",
                "statement_index": 1,
                "name": "Theorem 1",
                "targets": [
                    {
                        "kind": "statement",
                        "label": "Highlight statement",
                        "page_indices": [0],
                        "line_regions": [],
                        "pdf_regions": [],
                    }
                ],
            },
        },
        {
            "type": "data-rag-sources",
            "id": "retrieve-1",
            "data": {"toolCallId": "retrieve-1", "sources": [_rag_source()]},
        },
    ]
    for index, tool_part in enumerate(list(parts[3:7])):
        input_part = {
            key: deepcopy(value) for key, value in tool_part.items() if key != "output"
        }
        input_part["toolCallId"] = f"{tool_part['toolCallId']}-input"
        input_part["state"] = "input-available"
        error_part = deepcopy(input_part)
        error_part["toolCallId"] = f"{tool_part['toolCallId']}-error"
        error_part["state"] = "output-error"
        error_part["errorText"] = f"Tool {index} failed"
        parts.extend((input_part, error_part))

    dumped = _public_dump({"ui_parts": parts})

    assert dumped == {"ui_parts": parts}


def test_public_ui_part_schema_dispatches_by_type() -> None:
    schema = TypeAdapter(PublicUiPart).json_schema()

    assert schema["discriminator"]["propertyName"] == "type"


def test_public_ui_parts_omit_private_fields_at_nested_boundaries() -> None:
    parts = [
        {
            "type": "tool-list_project_documents",
            "toolCallId": "list-known",
            "state": "output-available",
            "input": {"prompt": "must not leak"},
            "output": [
                {
                    "id": "doc-1",
                    "title": "Notes",
                    "status": "fully_indexed",
                    "provider_token": "must not leak",
                }
            ],
            "title": "Listing documents",
            "checkpoint_id": "must not leak",
        },
        {
            "type": "data-rag-sources",
            "data": {
                "toolCallId": "malformed-data",
                "sources": [{**_rag_source(), "checkpoint_id": "must not leak"}],
                "internal_trace": "must not leak",
            },
        },
        {
            "type": "text",
            "text": "Safe history",
            "state": "done",
            "provider_payload": "must not leak",
        },
    ]

    dumped = _public_dump({"ui_parts": parts})

    assert dumped == {
        "ui_parts": [
            {
                "type": "tool-list_project_documents",
                "toolCallId": "list-known",
                "state": "output-available",
                "input": {},
                "output": [
                    {"id": "doc-1", "title": "Notes", "status": "fully_indexed"}
                ],
                "title": "Listing documents",
            },
            {
                "type": "data-rag-sources",
                "data": {
                    "toolCallId": "malformed-data",
                    "sources": [_rag_source()],
                },
            },
            {"type": "text", "text": "Safe history", "state": "done"},
        ]
    }
    assert "must not leak" not in repr(dumped)


def test_required_nullable_fields_remain_explicit_and_optional_fields_omit() -> None:
    dumped = _public_dump(
        {
            "ui_parts": [
                {
                    "type": "tool-statement_search",
                    "toolCallId": "statement-null",
                    "state": "output-available",
                    "input": {"query": "missing theorem"},
                    "output": None,
                    "title": "Using statement search",
                }
            ],
            "citation_context": {"current_pdf_document_id": None},
        }
    )

    assert dumped == {
        "ui_parts": [
            {
                "type": "tool-statement_search",
                "toolCallId": "statement-null",
                "state": "output-available",
                "title": "Using statement search",
                "input": {"query": "missing theorem"},
                "output": None,
            }
        ],
        "citation_context": {"current_pdf_document_id": None},
    }


@pytest.mark.parametrize("field", ["selections", "ui_parts", "citation_context"])
def test_public_metadata_absent_fields_are_omitted_and_reject_null(field: str) -> None:
    assert PublicChatMessageMetadata().model_dump(mode="json") == {}

    with pytest.raises(ValidationError):
        PublicChatMessageMetadata.model_validate({field: None})


def test_public_defaults_serialize_when_persisted_fields_are_missing() -> None:
    rag_source = _rag_source()
    del rag_source["snippet"]

    dumped = _public_dump(
        {
            "ui_parts": [
                {"type": "text", "text": "Persisted text"},
                {"type": "reasoning", "text": "Persisted reasoning"},
                {
                    "type": "data-rag-sources",
                    "data": {"toolCallId": "retrieve-1", "sources": [rag_source]},
                },
            ]
        }
    )

    ui_parts = dumped["ui_parts"]
    assert isinstance(ui_parts, list)
    assert ui_parts[0] == {
        "type": "text",
        "text": "Persisted text",
        "state": "done",
    }
    assert ui_parts[1] == {
        "type": "reasoning",
        "text": "Persisted reasoning",
        "state": "done",
    }
    rag_part = ui_parts[2]
    assert isinstance(rag_part, dict)
    rag_data = rag_part["data"]
    assert isinstance(rag_data, dict)
    rag_sources = rag_data["sources"]
    assert isinstance(rag_sources, list)
    assert isinstance(rag_sources[0], dict)
    assert rag_sources[0]["snippet"] is None


def test_current_metadata_projects_mechanically_without_legacy_validation(
    monkeypatch,
) -> None:
    calls: list[type[BaseModel]] = []
    construct = BaseModel.model_construct.__func__

    def spy_construct(
        cls: type[BaseModel],
        _fields_set: set[str] | None = None,
        **values: object,
    ) -> BaseModel:
        calls.append(cls)
        return construct(cls, _fields_set=_fields_set, **values)

    monkeypatch.setattr(BaseModel, "model_construct", classmethod(spy_construct))
    rag_part = {
        "type": "data-rag-sources",
        "id": "retrieve-current",
        "data": {
            "toolCallId": "retrieve-current",
            "sources": [_rag_source()],
        },
    }

    dumped = _public_dump(
        _current_metadata(
            {
                "ui_parts": [rag_part],
                "citation_context": {"current_pdf_document_id": "doc-1"},
                "canonical_checkpoint": {"private": "checkpoint"},
            }
        )
    )

    assert dumped == {
        "ui_parts": [rag_part],
        "citation_context": {"current_pdf_document_id": "doc-1"},
    }
    assert CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY not in repr(dumped)
    assert "checkpoint" not in repr(dumped)
    assert calls == [PublicChatMessageMetadata]


def test_current_human_selection_uses_closed_mechanical_allowlist() -> None:
    stored = _current_metadata(
        {
            "selections": [
                {
                    "document_id": "1689de38-b1a8-4a53-9d0f-26ff4ab3c25c",
                    "document_title": "Notes",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                        }
                    ],
                    "text": "Selected theorem",
                    "raw_pdf_text": "private source",
                    "source_offsets": {"start": 0, "end": 16},
                }
            ]
        }
    )

    projected = project_public_chat_message_metadata(
        role=ChatMessageRole.human,
        metadata=stored,
    )

    assert projected is not None
    assert projected.model_dump(mode="json") == {
        "selections": [
            {
                "document_id": "1689de38-b1a8-4a53-9d0f-26ff4ab3c25c",
                "document_title": "Notes",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                    }
                ],
                "text": "Selected theorem",
            }
        ]
    }


def test_unknown_current_fields_are_omitted_instead_of_rejected() -> None:
    rag_source = {**_rag_source(), "private_checkpoint": "must not leak"}

    dumped = _public_dump(
        _current_metadata(
            {
                "ui_parts": [
                    {
                        "type": "data-rag-sources",
                        "data": {
                            "toolCallId": "retrieve-current",
                            "sources": [rag_source],
                        },
                    }
                ]
            }
        )
    )

    assert "private_checkpoint" not in repr(dumped)
    assert dumped["ui_parts"][0]["data"]["sources"] == [_rag_source()]


def test_malformed_current_top_level_structure_fails_loudly() -> None:
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError, match="must be an array"
    ):
        _public_dump(_current_metadata({"ui_parts": {"type": "text"}}))


def test_unversioned_current_payload_fails_directly() -> None:
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match="Unsupported chat message metadata schema version None",
    ):
        project_public_chat_message_metadata(
            role=ChatMessageRole.ai,
            metadata={"ui_parts": [{"type": "text", "text": "legacy"}]},
        )


def test_empty_or_internal_only_metadata_has_no_public_payload() -> None:
    for metadata in (None, {}, {"canonical_checkpoint": {"private": True}}):
        assert (
            project_public_chat_message_metadata(
                role=ChatMessageRole.ai,
                metadata=metadata,
            )
            is None
        )


def test_unknown_current_metadata_version_fails_directly() -> None:
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match="Unsupported chat message metadata schema version",
    ):
        project_public_chat_message_metadata(
            role=ChatMessageRole.ai,
            metadata={
                CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY: 2,
                "ui_parts": [{"type": "text", "text": "unsupported"}],
            },
        )
