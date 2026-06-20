from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataSourcesChunk,
    DataStatementSearchSourceChunk,
    PublicCitationSource,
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
            message_id="message-1",
            message_metadata={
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


def test_tool_input_chunk_serializes_existing_field_names() -> None:
    frame = encode_ui_sse_chunk(
        ToolInputAvailableChunk(
            tool_call_id="call-1",
            tool_name="retrieve_project_context",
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


def test_protocol_ready_sources_chunk_serializes_camel_case_metadata() -> None:
    frame = encode_ui_sse_chunk(
        DataSourcesChunk(
            id="sources-1",
            data=[
                PublicCitationSource(
                    source_id="src-1",
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    title="Paper",
                    page=4,
                    page_indices=[3],
                    markdown_start_line=20,
                    markdown_end_line=30,
                    snippet="Sanitized excerpt",
                )
            ],
        )
    )

    assert _payload(frame) == {
        "type": "data-sources",
        "id": "sources-1",
        "data": [
            {
                "sourceId": "src-1",
                "documentId": "doc-1",
                "chunkId": "chunk-1",
                "title": "Paper",
                "page": 4,
                "pageIndices": [3],
                "markdownStartLine": 20,
                "markdownEndLine": 30,
                "snippet": "Sanitized excerpt",
            }
        ],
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
