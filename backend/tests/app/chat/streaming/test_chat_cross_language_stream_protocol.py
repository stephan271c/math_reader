from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.chat.routes import RESUMABLE_STREAM_ID_HEADER
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementMentionAnnotationsChunk,
    ErrorChunk,
    FinishChunk,
    FinishStepChunk,
    MessageMetadataChunk,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningStartChunk,
    StartChunk,
    StartStepChunk,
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
        StartChunk(
            messageId="assistant-stable",
            messageMetadata={"backend_message_id": "assistant-stable"},
        ),
        TextStartChunk(id="text-assistant-stable"),
        TextDeltaChunk(id="text-assistant-stable", delta="Answer"),
        TextEndChunk(id="text-assistant-stable"),
        ReasoningStartChunk(id="reasoning-assistant-stable"),
        ReasoningDeltaChunk(id="reasoning-assistant-stable", delta="Checking"),
        ReasoningEndChunk(id="reasoning-assistant-stable"),
        StartStepChunk(),
        ToolInputAvailableChunk(
            toolCallId="tool-1",
            toolName="statement_search",
            input={"query": "lemma"},
            title="Search statements",
        ),
        ToolOutputAvailableChunk(
            toolCallId="tool-1",
            output={"name": "Lemma 1"},
        ),
        DataRagSourcesChunk(
            id="sources-1",
            data={
                "toolCallId": "tool-1",
                "sources": [
                    {
                        "sourceId": "doc-1:chunk:chunk-1",
                        "sourceRef": "chunk-1",
                        "documentId": "doc-1",
                        "documentRef": "D1",
                        "documentTitle": "Notes",
                        "chunkId": "chunk-1",
                        "citationId": "doc-1:chunk:chunk-1",
                        "title": "Notes",
                        "pageIndices": [0],
                        "markdownStartLine": 10,
                        "markdownEndLine": 12,
                        "line_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                        "pdf_regions": [{"page_index": 0, "bbox_2d": [5, 6, 7, 8]}],
                        "snippet": "Lemma source",
                    }
                ],
            },
        ),
        FinishStepChunk(),
        MessageMetadataChunk(
            messageMetadata={"backend_message_id": "assistant-stable"}
        ),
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
        StartChunk(
            messageId="assistant-replayed",
            messageMetadata={"backend_message_id": "assistant-replayed"},
        ),
        TextStartChunk(id="text-assistant-replayed"),
        TextDeltaChunk(id="text-assistant-replayed", delta="Replay π"),
        TextEndChunk(id="text-assistant-replayed"),
        MessageMetadataChunk(
            messageMetadata={"backend_message_id": "assistant-replayed"}
        ),
        FinishChunk(finishReason="stop"),
    ]


def _statement_annotation_contract_chunks() -> list[StreamChunk]:
    message_metadata = {
        "backend_message_id": "assistant-statement-annotations",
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
                        "resolution": {
                            "method": "exact",
                            "matched_label_kind": "author_label",
                            "label_normalization_tier": "exact",
                            "canonical_type": "theorem",
                            "matched_alias": None,
                            "type_edit_distance": None,
                            "type_match_method": "exact",
                            "candidate_count": 1,
                            "tied_candidate_count": 1,
                            "ambiguous": False,
                            "tie_breaker": "none",
                            "alternatives": [],
                        },
                    }
                ]
            }
        ),
        MessageMetadataChunk(messageMetadata=message_metadata),
        FinishChunk(finishReason="stop"),
    ]


def test_cross_language_ui_stream_fixtures_are_python_serializer_output() -> None:
    success = _contract_stream_bytes(_success_contract_chunks())
    replayed = _contract_stream_bytes(_replayed_contract_chunks())
    statement_annotations = _contract_stream_bytes(
        _statement_annotation_contract_chunks()
    )
    error = _contract_stream_bytes(
        [
            StartChunk(messageId="assistant-failed"),
            ErrorChunk(errorText="The assistant response failed."),
        ]
    )

    assert (_CONTRACT_FIXTURES / "success.sse").read_bytes() == success
    assert (_CONTRACT_FIXTURES / "replayed-success.sse").read_bytes() == replayed
    assert (
        _CONTRACT_FIXTURES / "statement-annotations.sse"
    ).read_bytes() == statement_annotations
    assert (_CONTRACT_FIXTURES / "error.sse").read_bytes() == error

    contract = json.loads((_CONTRACT_FIXTURES / "contract.json").read_text())
    utf8_split = replayed.index("π".encode()) + 1
    finish_split = replayed.index(b"[DONE]") + len(b"[DO")
    annotation_utf8_split = statement_annotations.index("😀".encode()) + 1
    annotation_payload_split = statement_annotations.index(
        b"data-statement-mention-annotations"
    ) + len(b"data-statement")
    annotation_finish_split = statement_annotations.index(b"[DONE]") + len(b"[DO")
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
        "replayed_success_split_offsets": [utf8_split, finish_split],
        "statement_annotation_split_offsets": [
            annotation_utf8_split,
            annotation_payload_split,
            annotation_finish_split,
        ],
    }
