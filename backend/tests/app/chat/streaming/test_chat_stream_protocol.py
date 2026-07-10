from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementSearchSourceChunk,
    RagCitationSource,
    StatementSearchSourceTarget,
    StartChunk,
    TextDeltaChunk,
    ToolInputAvailableChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)


def _payload(frame: str) -> dict:
    assert frame.startswith("data: ")
    return json.loads(frame.removeprefix("data: ").strip())


def test_stream_chunk_serializes_public_aliases() -> None:
    frame = encode_ui_sse_chunk(
        StartChunk(
            messageId="message-1",
            messageMetadata={
                "backend_message_id": "message-1",
                "citation_context": {"current_pdf_document_id": "doc-active"},
            },
        )
    )

    assert _payload(frame) == {
        "type": "start",
        "messageId": "message-1",
        "messageMetadata": {
            "backend_message_id": "message-1",
            "citation_context": {"current_pdf_document_id": "doc-active"},
        },
    }


def test_tool_input_chunk_serializes_public_aliases() -> None:
    frame = encode_ui_sse_chunk(
        ToolInputAvailableChunk(
            toolCallId="call-1",
            toolName="retrieve_project_context",
            input={"query": "compactness"},
            title="Retrieving context",
        )
    )

    assert _payload(frame) == {
        "type": "tool-input-available",
        "toolCallId": "call-1",
        "toolName": "retrieve_project_context",
        "input": {"query": "compactness"},
        "title": "Retrieving context",
    }


def test_rag_sources_chunk_serializes_artifact_metadata() -> None:
    frame = encode_ui_sse_chunk(
        DataRagSourcesChunk(
            id="call-rag",
            data={
                "toolCallId": "call-rag",
                "sources": [
                    {
                        "sourceId": "doc-1:chunk:chunk_001",
                        "sourceRef": "chunk_001",
                        "documentId": "doc-1",
                        "documentRef": "D1",
                        "documentTitle": "Paper",
                        "chunkId": "chunk_001",
                        "citationId": "doc-1:chunk:chunk_001",
                        "title": "Paper",
                        "pageIndices": [3],
                        "markdownStartLine": 20,
                        "markdownEndLine": 30,
                        "line_regions": [{"page_index": 3, "bbox_2d": [1, 2, 3, 4]}],
                        "pdf_regions": [],
                        "snippet": "Sanitized excerpt",
                    }
                ],
            },
        )
    )

    assert _payload(frame) == {
        "type": "data-rag-sources",
        "id": "call-rag",
        "data": {
            "toolCallId": "call-rag",
            "sources": [
                {
                    "sourceId": "doc-1:chunk:chunk_001",
                    "sourceRef": "chunk_001",
                    "documentId": "doc-1",
                    "documentRef": "D1",
                    "documentTitle": "Paper",
                    "chunkId": "chunk_001",
                    "citationId": "doc-1:chunk:chunk_001",
                    "title": "Paper",
                    "pageIndices": [3],
                    "markdownStartLine": 20,
                    "markdownEndLine": 30,
                    "line_regions": [{"page_index": 3, "bbox_2d": [1, 2, 3, 4]}],
                    "pdf_regions": [],
                    "snippet": "Sanitized excerpt",
                }
            ],
        },
    }


def _rag_source_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "sourceId": "doc-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "doc-1",
        "documentRef": "D1",
        "documentTitle": "Paper",
        "chunkId": "chunk_001",
        "citationId": "doc-1:chunk:chunk_001",
        "title": "Paper",
        "pageIndices": [3, -1],
        "markdownStartLine": 20,
        "markdownEndLine": 30,
        "line_regions": [
            {"page_index": 3, "bbox_2d": (1, 2, 3, 4)},
            {"page_index": 4, "bbox_2d": None, "global_line_index": 7},
        ],
        "pdf_regions": [{"page_index": 3, "bbox_2d": (5, 6, 7, 8)}],
        "snippet": "Sanitized excerpt",
    }
    payload.update(overrides)
    return payload


def _statement_target_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "kind": "statement",
        "label": "Highlight statement",
        "page_indices": [3, -1],
        "line_regions": [
            {"page_index": 3, "bbox_2d": (1, 2, 3, 4)},
            {"page_index": 4, "bbox_2d": None, "global_line_index": 7},
        ],
        "pdf_regions": [{"page_index": 3, "bbox_2d": (5, 6, 7, 8)}],
    }
    payload.update(overrides)
    return payload


def test_start_chunk_rejects_python_field_name_for_message_id() -> None:
    with pytest.raises(ValidationError):
        encode_ui_sse_chunk({"type": "start", "message_id": "message-1"})


def test_start_chunk_accepts_wire_alias_for_message_id() -> None:
    frame = encode_ui_sse_chunk({"type": "start", "messageId": "message-1"})

    assert _payload(frame) == {"type": "start", "messageId": "message-1"}


@pytest.mark.parametrize("field", ["tool_call_id", "tool_name"])
def test_tool_input_chunk_rejects_python_field_names(field: str) -> None:
    chunk = {
        "type": "tool-input-available",
        "toolCallId": "call-1",
        "toolName": "retrieve_project_context",
        "input": {"query": "compactness"},
    }
    alias = {"tool_call_id": "toolCallId", "tool_name": "toolName"}[field]
    chunk[field] = chunk.pop(alias)

    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(chunk)


def test_tool_input_chunk_accepts_wire_aliases() -> None:
    frame = encode_ui_sse_chunk(
        {
            "type": "tool-input-available",
            "toolCallId": "call-1",
            "toolName": "retrieve_project_context",
            "input": {"query": "compactness"},
        }
    )

    assert _payload(frame) == {
        "type": "tool-input-available",
        "toolCallId": "call-1",
        "toolName": "retrieve_project_context",
        "input": {"query": "compactness"},
    }


@pytest.mark.parametrize(
    ("model_cls", "payload", "page_key"),
    [
        (RagCitationSource, _rag_source_payload(), "pageIndices"),
        (StatementSearchSourceTarget, _statement_target_payload(), "page_indices"),
    ],
)
def test_source_models_share_canonical_geometry_serialization(
    model_cls: type[RagCitationSource] | type[StatementSearchSourceTarget],
    payload: dict[str, object],
    page_key: str,
) -> None:
    dumped = model_cls.model_validate(payload).model_dump(by_alias=True)

    assert dumped[page_key] == [3, -1]
    assert dumped["line_regions"] == [
        {"page_index": 3, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
        {"page_index": 4, "bbox_2d": None, "global_line_index": 7},
    ]
    assert dumped["pdf_regions"] == [{"page_index": 3, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}]


def test_rag_source_geometry_rejects_page_indices_field_name() -> None:
    payload = _rag_source_payload()
    payload["page_indices"] = payload.pop("pageIndices")

    with pytest.raises(ValidationError):
        RagCitationSource.model_validate(payload)


@pytest.mark.parametrize(
    ("python_name", "wire_alias"),
    [
        ("source_id", "sourceId"),
        ("source_ref", "sourceRef"),
        ("document_id", "documentId"),
        ("document_ref", "documentRef"),
        ("document_title", "documentTitle"),
        ("chunk_id", "chunkId"),
        ("citation_id", "citationId"),
        ("markdown_start_line", "markdownStartLine"),
        ("markdown_end_line", "markdownEndLine"),
    ],
)
def test_rag_source_rejects_python_field_names_for_aliased_fields(
    python_name: str,
    wire_alias: str,
) -> None:
    payload = _rag_source_payload()
    payload[python_name] = payload.pop(wire_alias)

    with pytest.raises(ValidationError):
        RagCitationSource.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (RagCitationSource, _rag_source_payload(pageIndices=[True])),
        (RagCitationSource, _rag_source_payload(pageIndices=["3"])),
        (StatementSearchSourceTarget, _statement_target_payload(page_indices=[True])),
        (StatementSearchSourceTarget, _statement_target_payload(page_indices=["3"])),
    ],
)
def test_source_models_reject_non_strict_page_indices(
    model_cls: type[RagCitationSource] | type[StatementSearchSourceTarget],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (
            RagCitationSource,
            _rag_source_payload(
                line_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
        (
            RagCitationSource,
            _rag_source_payload(
                pdf_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
        (
            StatementSearchSourceTarget,
            _statement_target_payload(
                line_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
        (
            StatementSearchSourceTarget,
            _statement_target_payload(
                pdf_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
    ],
)
def test_source_models_reject_malformed_region_geometry(
    model_cls: type[RagCitationSource] | type[StatementSearchSourceTarget],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


def test_rag_sources_chunk_rejects_malformed_region_geometry() -> None:
    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(
            {
                "type": "data-rag-sources",
                "id": "call-rag",
                "data": {
                    "toolCallId": "call-rag",
                    "sources": [
                        {
                            "sourceId": "doc-1:chunk:chunk_001",
                            "sourceRef": "chunk_001",
                            "documentId": "doc-1",
                            "documentRef": "D1",
                            "documentTitle": "Paper",
                            "chunkId": "chunk_001",
                            "citationId": "doc-1:chunk:chunk_001",
                            "title": "Paper",
                            "pageIndices": [3],
                            "markdownStartLine": 20,
                            "markdownEndLine": 30,
                            "line_regions": [
                                {"page_index": True, "bbox_2d": [1, 2, 3, 4]}
                            ],
                            "pdf_regions": [],
                            "snippet": "Sanitized excerpt",
                        }
                    ],
                },
            }
        )


def test_rag_sources_chunk_rejects_page_indices_field_name() -> None:
    source = _rag_source_payload()
    source["page_indices"] = source.pop("pageIndices")

    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(
            {
                "type": "data-rag-sources",
                "id": "call-rag",
                "data": {
                    "toolCallId": "call-rag",
                    "sources": [source],
                },
            }
        )


def test_rag_sources_chunk_rejects_data_tool_call_id_field_name() -> None:
    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(
            {
                "type": "data-rag-sources",
                "id": "call-rag",
                "data": {"tool_call_id": "call-rag", "sources": []},
            }
        )


def test_statement_search_source_chunk_rejects_data_tool_call_id_field_name() -> None:
    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(
            {
                "type": "data-statement-search-source",
                "id": "call-statement",
                "data": {
                    "tool_call_id": "call-statement",
                    "document_id": "doc-1",
                    "document_title": "Paper",
                    "statement_index": 4,
                    "name": "Lemma 4.4",
                    "targets": [],
                },
            }
        )


def test_statement_search_source_chunk_accepts_target_page_indices_contract() -> None:
    frame = encode_ui_sse_chunk(
        {
            "type": "data-statement-search-source",
            "id": "call-statement",
            "data": {
                "toolCallId": "call-statement",
                "document_id": "doc-1",
                "document_title": "Paper",
                "statement_index": 4,
                "name": "Lemma 4.4",
                "targets": [
                    {
                        "kind": "statement",
                        "label": "Highlight statement",
                        "page_indices": [2],
                        "line_regions": [],
                        "pdf_regions": [],
                    }
                ],
            },
        }
    )

    assert _payload(frame)["data"]["targets"][0]["page_indices"] == [2]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pageIndices", [True]),
        ("markdownStartLine", False),
        ("markdownEndLine", "30"),
    ],
)
def test_rag_sources_chunk_rejects_numeric_coercion(field: str, value: object) -> None:
    source = {
        "sourceId": "doc-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "doc-1",
        "documentRef": "D1",
        "documentTitle": "Paper",
        "chunkId": "chunk_001",
        "citationId": "doc-1:chunk:chunk_001",
        "title": "Paper",
        "pageIndices": [3],
        "markdownStartLine": 20,
        "markdownEndLine": 30,
        "line_regions": [],
        "pdf_regions": [],
        "snippet": "Sanitized excerpt",
    }
    source[field] = value

    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(
            DataRagSourcesChunk(
                id="call-rag",
                data={"toolCallId": "call-rag", "sources": [source]},
            )
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("statement_index", True),
        ("page_indices", ["2"]),
    ],
)
def test_statement_search_source_chunk_rejects_numeric_coercion(
    field: str,
    value: object,
) -> None:
    data = {
        "toolCallId": "call-statement",
        "document_id": "doc-1",
        "document_title": "Paper",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [
            {
                "kind": "statement",
                "label": "Highlight statement",
                "page_indices": [2],
                "line_regions": [],
                "pdf_regions": [],
            }
        ],
    }
    if field == "statement_index":
        data[field] = value
    else:
        data["targets"][0][field] = value

    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(
            DataStatementSearchSourceChunk(
                id="call-statement",
                data=data,
            )
        )


@pytest.mark.parametrize(
    "chunk",
    [
        {
            "type": "source-url",
            "sourceId": "src-1",
            "url": "https://example.test/source",
        },
        {
            "type": "source-document",
            "sourceId": "src-1",
            "mediaType": "application/pdf",
            "title": "Paper",
        },
        {
            "type": "data-sources",
            "id": "sources-1",
            "data": [
                {
                    "sourceId": "src-1",
                    "documentId": "doc-1",
                    "chunkId": "chunk-1",
                    "title": "Paper",
                }
            ],
        },
    ],
)
def test_stream_chunk_rejects_legacy_source_chunks(chunk: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(chunk)


def test_stream_chunk_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        encode_ui_sse_chunk(
            {
                "type": "text-delta",
                "id": "text-1",
                "delta": "hello",
                "unexpected": True,
            }
        )


def test_stream_chunk_rejects_malformed_chunks() -> None:
    with pytest.raises(ValidationError):
        encode_ui_sse_chunk({"type": "text-delta", "id": "text-1"})


def test_done_sentinel_is_not_json() -> None:
    assert encode_ui_done() == "data: [DONE]\n\n"


def test_constructed_chunks_are_validated_before_encoding() -> None:
    assert _payload(encode_ui_sse_chunk(TextDeltaChunk(id="text-1", delta="hi"))) == {
        "type": "text-delta",
        "id": "text-1",
        "delta": "hi",
    }
