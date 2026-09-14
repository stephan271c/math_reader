from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.chat.routes import RESUMABLE_STREAM_ID_HEADER
from app.chat.streaming.protocol import (
    DataProjectDocumentsResultChunk,
    DataRagSourcesChunk,
    DataStatementMentionAnnotationsChunk,
    ErrorChunk,
    FinishChunk,
    MessageMetadataChunk,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningStartChunk,
    StartChunk,
    StreamChunk,
    TextDeltaChunk,
    TextEndChunk,
    TextStartChunk,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.streaming.response import ui_message_stream_headers


_CONTRACT_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "chat_ui_stream"


def _success_contract_chunks() -> list[StreamChunk]:
    return [
        StartChunk(messageId="assistant-stable"),
        TextStartChunk(id="text-assistant-stable"),
        TextDeltaChunk(id="text-assistant-stable", delta="Answer"),
        TextEndChunk(id="text-assistant-stable"),
        ReasoningStartChunk(id="reasoning-assistant-stable"),
        ReasoningDeltaChunk(id="reasoning-assistant-stable", delta="Checking"),
        ReasoningEndChunk(
            id="reasoning-assistant-stable",
            providerMetadata={"mathReader": {"durationMs": 17}},
        ),
        ToolInputAvailableChunk(
            toolCallId="tool-1",
            toolName="search_statements",
            input={"summary": "Search statements"},
            title="Search statements",
        ),
        ToolOutputAvailableChunk(
            toolCallId="tool-1",
            output=None,
        ),
        DataRagSourcesChunk(
            id="tool-1",
            data={
                "sources": [
                    {
                        "citationId": "doc-1:chunk:chunk-1",
                        "sourceRef": "chunk-1",
                        "documentId": "doc-1",
                        "title": "Notes",
                        "chunkId": "chunk-1",
                        "rank": 1,
                        "score": 0.9,
                        "markdownLocation": {
                            "start_line": None,
                            "end_line": None,
                            "start_offset": None,
                            "end_offset": None,
                        },
                        "target": {
                            "kind": "lines",
                            "regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                        },
                        "snippet": "Lemma source",
                    }
                ],
            },
        ),
        MessageMetadataChunk(messageMetadata={"activity_segment_durations_ms": [31]}),
        FinishChunk(finishReason="stop"),
    ]


def _contract_stream_bytes(chunks: list[StreamChunk]) -> bytes:
    return (
        "".join(encode_ui_sse_chunk(chunk) for chunk in chunks) + encode_ui_done()
    ).encode()


def test_typed_chunk_encoder_preserves_wire_shape_and_rejects_raw_mappings() -> None:
    assert (
        encode_ui_sse_chunk(
            StartChunk(messageId="assistant-stable", messageMetadata=None)
        )
        == 'data: {"type":"start","messageId":"assistant-stable"}\n\n'
    )

    raw_chunk: Any = {"type": "finish", "finishReason": "stop"}
    with pytest.raises(AttributeError, match="model_dump_json"):
        encode_ui_sse_chunk(raw_chunk)


def _replayed_contract_chunks() -> list[StreamChunk]:
    return [
        StartChunk(messageId="assistant-replayed"),
        TextStartChunk(id="text-assistant-replayed"),
        TextDeltaChunk(id="text-assistant-replayed", delta="Replay π"),
        TextEndChunk(id="text-assistant-replayed"),
        FinishChunk(finishReason="stop"),
    ]


def _statement_annotation_contract_chunks() -> list[StreamChunk]:
    message_metadata = {
        "citation_context": {"current_pdf_document_id": "doc-1"},
    }
    return [
        StartChunk(
            messageId="assistant-statement-annotations",
            messageMetadata=message_metadata,
        ),
        TextStartChunk(id="text-assistant-statement-annotations"),
        TextDeltaChunk(
            id="text-assistant-statement-annotations",
            delta="😀 See Theorem 4.5.",
        ),
        TextEndChunk(id="text-assistant-statement-annotations"),
        DataStatementMentionAnnotationsChunk(
            data={
                "occurrences": [
                    {
                        "text_part_index": 0,
                        "start_utf16": 7,
                        "end_utf16": 18,
                        "overlap_group": None,
                        "statement_index": 4,
                        "statement_name": "Theorem 4.5",
                    }
                ]
            }
        ),
        FinishChunk(finishReason="stop"),
    ]


def _tool_statement_annotation_contract_chunks() -> list[StreamChunk]:
    message_metadata = {
        "citation_context": {"current_pdf_document_id": "doc-1"},
    }
    return [
        StartChunk(
            messageId="00000000-0000-4000-8000-000000000005",
            messageMetadata=message_metadata,
        ),
        ReasoningStartChunk(
            id="reasoning-assistant-statement-annotations",
            providerMetadata={"mathReader": {"partId": "reasoning-0"}},
        ),
        ReasoningDeltaChunk(
            id="reasoning-assistant-statement-annotations",
            delta="Checking sources",
        ),
        ReasoningEndChunk(
            id="reasoning-assistant-statement-annotations",
            providerMetadata={
                "mathReader": {"durationMs": 17, "partId": "reasoning-0"}
            },
        ),
        TextStartChunk(
            id="text-assistant-statement-annotations-preface",
            providerMetadata={"mathReader": {"partId": "text-1"}},
        ),
        TextDeltaChunk(
            id="text-assistant-statement-annotations-preface",
            delta="I will check.",
        ),
        TextEndChunk(id="text-assistant-statement-annotations-preface"),
        ToolInputAvailableChunk(
            toolCallId="tool-rag",
            toolName="search_project",
            input={"summary": "Retrieve context"},
            title="Retrieve context",
            providerMetadata={"mathReader": {"partId": "tool-part-2"}},
        ),
        ToolInputAvailableChunk(
            toolCallId="tool-list",
            toolName="list_project_documents",
            input={"summary": "List documents"},
            title="List documents",
            providerMetadata={"mathReader": {"partId": "tool-part-3"}},
        ),
        ToolOutputAvailableChunk(toolCallId="tool-list", output=None),
        DataProjectDocumentsResultChunk(
            id="tool-list",
            data={
                "document_count": 0,
                "documents": [],
                "omitted_count": 0,
                "truncated": False,
            },
        ),
        ToolOutputAvailableChunk(toolCallId="tool-rag", output=None),
        DataRagSourcesChunk(
            id="tool-rag",
            data={
                "sources": [
                    {
                        "citationId": "doc-1:chunk:chunk-1",
                        "sourceRef": "chunk-1",
                        "documentId": "doc-1",
                        "title": "Notes",
                        "chunkId": "chunk-1",
                        "rank": 1,
                        "score": 0.9,
                        "markdownLocation": {
                            "start_line": None,
                            "end_line": None,
                            "start_offset": None,
                            "end_offset": None,
                        },
                        "target": {
                            "kind": "lines",
                            "regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                        },
                        "snippet": "Theorem 4.5 source",
                    }
                ],
            },
        ),
        TextStartChunk(
            id="text-assistant-statement-annotations",
            providerMetadata={"mathReader": {"partId": "text-6"}},
        ),
        TextDeltaChunk(
            id="text-assistant-statement-annotations",
            delta="😀 See Theorem 4.5.",
        ),
        TextEndChunk(id="text-assistant-statement-annotations"),
        DataStatementMentionAnnotationsChunk(
            id="annotations-7",
            data={
                "occurrences": [
                    {
                        "text_part_index": 6,
                        "start_utf16": 7,
                        "end_utf16": 18,
                        "overlap_group": None,
                        "statement_index": 4,
                        "statement_name": "Theorem 4.5",
                    }
                ]
            },
        ),
        FinishChunk(finishReason="stop"),
    ]


def test_cross_language_ui_stream_fixtures_are_python_serializer_output() -> None:
    success = _contract_stream_bytes(_success_contract_chunks())
    replayed = _contract_stream_bytes(_replayed_contract_chunks())
    statement_annotations = _contract_stream_bytes(
        _statement_annotation_contract_chunks()
    )
    tool_statement_annotations = _contract_stream_bytes(
        _tool_statement_annotation_contract_chunks()
    )
    error = _contract_stream_bytes(
        [
            StartChunk(messageId="assistant-failed"),
            ErrorChunk(errorText="The assistant response failed."),
        ]
    )

    success_fixture = (_CONTRACT_FIXTURES / "success.sse").read_bytes()
    assert success_fixture.rstrip(b"\n") == success.rstrip(b"\n")
    assert success.endswith(b"\n\n")
    assert (_CONTRACT_FIXTURES / "replayed-success.sse").read_bytes() == replayed
    assert (_CONTRACT_FIXTURES / "statement-annotations.sse").read_bytes().rstrip(
        b"\n"
    ) == statement_annotations.rstrip(b"\n")
    assert (_CONTRACT_FIXTURES / "tool-statement-annotations.sse").read_bytes().rstrip(
        b"\n"
    ) == tool_statement_annotations.rstrip(b"\n")
    assert (_CONTRACT_FIXTURES / "error.sse").read_bytes() == error

    contract = json.loads((_CONTRACT_FIXTURES / "contract.json").read_text())
    tool_split = success.index(b"tool-output-available") + len(b"tool-output")
    finalization_split = success.index(b'"finishReason":"stop"') + len(
        b'"finishReason":"'
    )
    utf8_split = replayed.index("π".encode()) + 1
    finish_split = replayed.index(b"[DONE]") + len(b"[DO")
    annotation_utf8_split = statement_annotations.index("😀".encode()) + 1
    annotation_payload_split = statement_annotations.index(
        b"data-statement-mention-annotations"
    ) + len(b"data-statement")
    annotation_finish_split = statement_annotations.index(b"[DONE]") + len(b"[DO")
    tool_annotation_utf8_split = tool_statement_annotations.index("😀".encode()) + 1
    tool_annotation_payload_split = tool_statement_annotations.index(
        b"data-statement-mention-annotations"
    ) + len(b"data-statement")
    tool_annotation_finish_split = tool_statement_annotations.index(b"[DONE]") + len(
        b"[DO"
    )
    assert contract == {
        "resume": {
            "method": "GET",
            "path": "/api/v1/chat/threads/thread-contract/streams/stream-contract",
        },
        "headers": {
            "stream_id": RESUMABLE_STREAM_ID_HEADER,
            "ui_message_stream": "x-vercel-ai-ui-message-stream",
            "ui_message_stream_version": ui_message_stream_headers()[
                "X-Vercel-AI-UI-Message-Stream"
            ],
        },
        "success_split_offsets": [tool_split, finalization_split],
        "replayed_success_split_offsets": [utf8_split, finish_split],
        "statement_annotation_split_offsets": [
            annotation_utf8_split,
            annotation_payload_split,
            annotation_finish_split,
        ],
        "tool_statement_annotation_split_offsets": [
            tool_annotation_utf8_split,
            tool_annotation_payload_split,
            tool_annotation_finish_split,
        ],
    }
