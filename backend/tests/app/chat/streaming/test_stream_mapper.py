from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.chat.context.message_metadata_types import PersistedUiPart
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from app.chat.streaming.mapper import AssistantStreamState, StreamEventMapper
from app.chat.streaming.protocol import encode_ui_sse_chunk
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    ToolOutputResult,
    ToolStepLedger,
    tool_step_title,
)

from tests.app.chat_streaming_helpers import _ui_chunks


async def _step_events_from_updates(
    stream_data: Any,
    *,
    state: AssistantStreamState | None = None,
) -> AsyncIterator[str]:
    if state is None:
        state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    for chunk in mapper.events_from_agent_chunk(
        {"type": "updates", "data": stream_data}
    ):
        yield encode_ui_sse_chunk(chunk)


def _state_with_started_tool_call(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, object],
) -> AssistantStreamState:
    state = AssistantStreamState()
    state.tool_steps.start_tool_call(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_input=tool_input,
        title=tool_step_title(tool_name),
    )
    return state


def _state_with_corrupt_ledger(
    *,
    parts: list[PersistedUiPart],
    part_indexes_by_call_id: dict[str, int],
    completed_call_ids: set[str] | None = None,
) -> AssistantStreamState:
    ledger = ToolStepLedger()
    ledger._parts.extend(parts)
    ledger._part_indexes_by_call_id.update(part_indexes_by_call_id)
    for tool_call_id in part_indexes_by_call_id:
        ledger._steps[tool_call_id] = object()
    if completed_call_ids is not None:
        ledger._completed_call_ids.update(completed_call_ids)
    return AssistantStreamState(tool_steps=ledger)


def _message_events_from_content(content: object) -> list[dict | str]:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    events = mapper.events_from_agent_chunk(
        {
            "type": "messages",
            "data": (
                AIMessageChunk(content=content),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            ),
        }
    )
    return _ui_chunks("".join(encode_ui_sse_chunk(event) for event in events))


def test_assistant_stream_state_streams_text_parts_and_emitted_text() -> None:
    state = AssistantStreamState()

    first_events = state.append_text_delta("Hello ")
    second_events = state.append_text_delta("world")
    finish_events = state.finish_active_content_parts()
    restarted_events = state.append_text_delta("Again")

    assert [event.type for event in first_events + second_events + finish_events] == [
        "text-start",
        "text-delta",
        "text-delta",
        "text-end",
    ]
    assert state.emitted_text == "Hello worldAgain"
    assert first_events[0].id == first_events[1].id
    assert first_events[0].id == second_events[0].id
    assert restarted_events[0].id.endswith("-2")


def test_assistant_stream_state_streams_reasoning_without_emitted_text() -> None:
    state = AssistantStreamState()

    first_events = state.append_reasoning_delta("plan ")
    second_events = state.append_reasoning_delta("more")
    finish_events = state.finish_active_content_parts()
    restarted_events = state.append_reasoning_delta("again")

    assert [event.type for event in first_events + second_events + finish_events] == [
        "reasoning-start",
        "reasoning-delta",
        "reasoning-delta",
        "reasoning-end",
    ]
    assert state.emitted_text == ""
    assert first_events[0].id == first_events[1].id
    assert first_events[0].id == second_events[0].id
    assert restarted_events[0].id.endswith("-2")


def test_stream_event_mapper_maps_text_and_reasoning_message_parts() -> None:
    chunks = _message_events_from_content(
        [
            {"type": "reasoning", "text": "private thought"},
            {"type": "text", "text": "Public answer"},
        ]
    )

    assert [chunk["type"] for chunk in chunks if isinstance(chunk, dict)] == [
        "reasoning-start",
        "reasoning-delta",
        "text-start",
        "text-delta",
    ]
    assert chunks[1]["delta"] == "private thought"
    assert chunks[3]["delta"] == "Public answer"


def test_stream_event_mapper_restarts_reasoning_after_tool_step_finish() -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    chunks = []

    for raw_chunk in [
        {
            "type": "messages",
            "data": (
                AIMessageChunk(content=[{"type": "reasoning", "text": "plan"}]),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            ),
        },
        {
            "type": "updates",
            "data": {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "list_project_documents",
                                    "args": {},
                                    "id": "call-list",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                }
            },
        },
        {
            "type": "updates",
            "data": {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="[]",
                            name="list_project_documents",
                            tool_call_id="call-list",
                        )
                    ]
                }
            },
        },
        {
            "type": "messages",
            "data": (
                AIMessageChunk(content=[{"type": "reasoning", "text": "after tool"}]),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            ),
        },
    ]:
        chunks.extend(mapper.events_from_agent_chunk(raw_chunk))

    encoded_chunks = _ui_chunks("".join(encode_ui_sse_chunk(chunk) for chunk in chunks))
    assert [chunk["type"] for chunk in encoded_chunks if isinstance(chunk, dict)] == [
        "reasoning-start",
        "reasoning-delta",
        "start-step",
        "tool-input-available",
        "tool-output-available",
        "reasoning-end",
        "finish-step",
        "reasoning-start",
        "reasoning-delta",
    ]
    reasoning_starts = [
        chunk
        for chunk in encoded_chunks
        if isinstance(chunk, dict) and chunk["type"] == "reasoning-start"
    ]
    assert reasoning_starts[1]["id"].endswith("-2")


def test_stream_event_mapper_ignores_duplicate_completed_tool_outputs() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
    )
    mapper = StreamEventMapper(state)
    tool_update = {
        "type": "updates",
        "data": {
            "tools": {
                "messages": [
                    ToolMessage(
                        content="[]",
                        name="list_project_documents",
                        tool_call_id="call-list",
                    )
                ]
            }
        },
    }

    first_events = mapper.events_from_agent_chunk(tool_update)
    second_events = mapper.events_from_agent_chunk(tool_update)

    assert [event.type for event in first_events] == [
        "tool-output-available",
        "finish-step",
    ]
    assert second_events == []


def test_stream_event_mapper_validates_duplicate_tool_input_before_skip() -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)

    mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "list_project_documents",
                                    "args": {},
                                    "id": "call-list",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                }
            },
        }
    )
    duplicate_with_bad_args = AIMessage.model_construct(
        content="",
        tool_calls=[
            {
                "name": "list_project_documents",
                "args": "{}",
                "id": "call-list",
                "type": "tool_call",
            }
        ],
    )

    with pytest.raises(ChatStreamArtifactContractError, match="args"):
        mapper.events_from_agent_chunk(
            {
                "type": "updates",
                "data": {
                    "agent": {"messages": [duplicate_with_bad_args]},
                },
            }
        )


@pytest.mark.parametrize(
    ("tool_call", "message"),
    [
        (
            {"name": "read_file", "args": {}, "type": "tool_call"},
            "id must be a non-empty string",
        ),
        (
            {"name": "read_file", "args": {}, "id": "", "type": "tool_call"},
            "id must be a non-empty string",
        ),
        (
            {"name": "read_file", "args": "{}", "id": "call-read", "type": "tool_call"},
            "args must be a mapping",
        ),
    ],
)
def test_stream_event_mapper_rejects_malformed_tool_input_contract(
    tool_call: dict[str, object],
    message: str,
) -> None:
    mapper = StreamEventMapper(AssistantStreamState())
    ai_message = AIMessage.model_construct(content="", tool_calls=[tool_call])

    with pytest.raises(ChatStreamArtifactContractError, match=message):
        mapper.events_from_agent_chunk(
            {
                "type": "updates",
                "data": {"agent": {"messages": [ai_message]}},
            }
        )


def test_stream_event_mapper_ignores_duplicate_before_strict_validation() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-rag",
        tool_name="retrieve_project_context",
        tool_input={"query": "compactness"},
    )
    state.tool_steps.complete_tool_call(
        "call-rag",
        ToolOutputResult(
            status="success",
            output=[],
            tool_name="retrieve_project_context",
        ),
    )
    mapper = StreamEventMapper(state)

    events = mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content='[{"chunk_id":"chunk_001","statements":[]}]',
                            name="retrieve_project_context",
                            tool_call_id="call-rag",
                            artifact={"toolCallId": None, "sources": "bad"},
                        )
                    ]
                }
            },
        }
    )

    assert events == []


def test_stream_event_mapper_finishes_uncompleted_tool_steps_on_failure() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-open",
        tool_name="read_file",
        tool_input={"document_id": "doc-1"},
    )
    state.tool_steps.start_tool_call(
        tool_call_id="call-done",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )
    state.tool_steps.complete_tool_call(
        "call-done",
        ToolOutputResult(
            status="success",
            output=[],
            tool_name="list_project_documents",
        ),
    )
    mapper = StreamEventMapper(state)

    events = mapper.finish_uncompleted_tool_steps()

    assert [event.type for event in events] == ["finish-step"]
    assert state.tool_steps.finish_uncompleted() == 0


def test_stream_event_mapper_keeps_step_uncompleted_after_contract_error() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-rag",
        tool_name="retrieve_project_context",
        tool_input={"query": "compactness"},
    )
    mapper = StreamEventMapper(state)

    with pytest.raises(ChatStreamArtifactContractError):
        mapper.events_from_agent_chunk(
            {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content='[{"chunk_id":"chunk_001","statements":[]}]',
                                name="retrieve_project_context",
                                tool_call_id="call-rag",
                                artifact={
                                    "toolCallId": None,
                                    "sources": [
                                        {
                                            "sourceId": "doc-1:chunk:chunk_001",
                                            "sourceRef": "chunk_001",
                                            "documentId": "doc-1",
                                            "documentRef": "D1",
                                            "documentTitle": "Doc One",
                                            "chunkId": "chunk_001",
                                            "citationId": "doc-1:chunk:chunk_001",
                                            "title": "Doc One",
                                            "pageIndices": [True],
                                            "markdownStartLine": 20,
                                            "markdownEndLine": 30,
                                            "line_regions": [],
                                            "pdf_regions": [],
                                            "snippet": "Chunk preview",
                                        }
                                    ],
                                },
                            )
                        ]
                    }
                },
            }
        )

    finish_events = mapper.finish_uncompleted_tool_steps()
    assert [event.type for event in finish_events] == ["finish-step"]
    assert state.tool_steps.finish_uncompleted() == 0


def test_stream_event_mapper_rejects_mismatched_artifact_before_completion() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-rag",
        tool_name="retrieve_project_context",
        tool_input={"query": "compactness"},
    )
    mapper = StreamEventMapper(state)

    with pytest.raises(ChatStreamArtifactContractError, match="does not match"):
        mapper.events_from_agent_chunk(
            {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content='[{"chunk_id":"chunk_001","statements":[]}]',
                                name="retrieve_project_context",
                                tool_call_id="call-rag",
                                artifact={"toolCallId": "other-call", "sources": []},
                            )
                        ]
                    }
                },
            }
        )

    assert state.tool_steps.persisted_parts() == [
        {"type": "step-start"},
        {
            "type": "tool-retrieve_project_context",
            "toolCallId": "call-rag",
            "state": "input-available",
            "input": {"query": "compactness"},
            "title": "Retrieving context",
        },
    ]
    assert state.tool_steps.is_completed("call-rag") is False


def test_stream_event_mapper_rejects_mismatched_statement_search_artifact_before_completion() -> (
    None
):
    state = _state_with_started_tool_call(
        tool_call_id="call-statement",
        tool_name="statement_search",
        tool_input={"query": "Lemma 4.4"},
    )
    mapper = StreamEventMapper(state)

    with pytest.raises(ChatStreamArtifactContractError, match="does not match"):
        mapper.events_from_agent_chunk(
            {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                                name="statement_search",
                                tool_call_id="call-statement",
                                artifact={
                                    "toolCallId": "other-call",
                                    "document_id": "doc-1",
                                    "document_title": "Doc One",
                                    "statement_index": 4,
                                    "name": "Lemma 4.4",
                                    "targets": [],
                                },
                            )
                        ]
                    }
                },
            }
        )

    assert state.tool_steps.persisted_parts() == [
        {"type": "step-start"},
        {
            "type": "tool-statement_search",
            "toolCallId": "call-statement",
            "state": "input-available",
            "input": {"query": "Lemma 4.4"},
            "title": "Using statement search",
        },
    ]
    assert state.tool_steps.is_completed("call-statement") is False


async def test_step_events_raise_on_stale_tool_part_index() -> None:
    state = _state_with_corrupt_ledger(
        parts=[{"type": "step-start"}],
        part_indexes_by_call_id={"call-list": 99},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        [
            event
            async for event in _step_events_from_updates(
                {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="[]",
                                name="list_project_documents",
                                tool_call_id="call-list",
                            )
                        ]
                    }
                },
                state=state,
            )
        ]


async def test_step_events_mixed_artifact_raises_for_known_source_tool() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-mixed",
        tool_name="statement_search",
        tool_input={"query": "Lemma 4.4"},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        [
            event
            async for event in _step_events_from_updates(
                {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content='{"ok":true}',
                                name="statement_search",
                                tool_call_id="call-mixed",
                                artifact={"targets": [], "sources": []},
                            )
                        ]
                    }
                },
                state=state,
            )
        ]


async def test_step_events_title_read_file_tool() -> None:
    events = [
        event
        async for event in _step_events_from_updates(
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "read_file",
                                    "args": {
                                        "document_id": "doc-1",
                                        "offset": 2,
                                        "limit": 5,
                                    },
                                    "id": "call-read",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                }
            },
        )
    ]

    chunks = _ui_chunks("".join(events))
    tool_input = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-input-available"
    )
    assert tool_input["toolName"] == "read_file"
    assert tool_input["title"] == "Reading PDF markdown"


async def test_step_events_reject_empty_tool_input_name() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool input for 'call-missing-name' tool name must be a non-empty string",
    ):
        [
            event
            async for event in _step_events_from_updates(
                {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "",
                                        "args": {},
                                        "id": "call-missing-name",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                }
            )
        ]


@pytest.mark.parametrize(
    "artifact_tool_call_id",
    [None, "call-statement"],
    ids=["null-tool-call-id", "matching-tool-call-id"],
)
async def test_step_events_stream_and_persist_statement_search_artifact(
    artifact_tool_call_id: str | None,
) -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-statement",
        tool_name="statement_search",
        tool_input={"query": "Lemma 4.4"},
    )
    artifact = {
        "toolCallId": artifact_tool_call_id,
        "document_id": "doc-1",
        "document_title": "Doc One",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [
            {
                "kind": "statement",
                "label": "Highlight statement",
                "page_indices": [2],
                "line_regions": [
                    {"page_index": 2, "bbox_2d": [1, 2, 3, 4]},
                ],
                "pdf_regions": [],
            }
        ],
    }
    events = [
        event
        async for event in _step_events_from_updates(
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
                            name="statement_search",
                            tool_call_id="call-statement",
                            artifact=artifact,
                        )
                    ]
                }
            },
            state=state,
        )
    ]

    chunks = _ui_chunks("".join(events))
    assert [chunk["type"] for chunk in chunks if isinstance(chunk, dict)] == [
        "tool-output-available",
        "data-statement-search-source",
        "finish-step",
    ]
    data_part = chunks[1]
    assert isinstance(data_part, dict)
    assert data_part["id"] == "call-statement"
    assert data_part["data"]["toolCallId"] == "call-statement"
    assert data_part["data"]["targets"][0]["line_regions"] == [
        {"page_index": 2, "bbox_2d": [1, 2, 3, 4]}
    ]
    persisted_parts = state.tool_steps.persisted_parts()
    assert persisted_parts[1]["state"] == "output-available"
    assert persisted_parts[1]["output"] == {
        "name": "Lemma 4.4",
        "references": [],
        "used_by": [],
    }
    assert persisted_parts[2] == {
        "type": "data-statement-search-source",
        "id": "call-statement",
        "data": {
            **artifact,
            "toolCallId": "call-statement",
        },
    }


async def test_step_events_stream_and_persist_rag_sources_artifact() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-rag",
        tool_name="retrieve_project_context",
        tool_input={"query": "compactness"},
    )
    artifact = {
        "toolCallId": None,
        "sources": [
            {
                "sourceId": "doc-1:chunk:chunk_001",
                "sourceRef": "chunk_001",
                "documentId": "doc-1",
                "documentRef": "D1",
                "documentTitle": "Doc One",
                "chunkId": "chunk_001",
                "citationId": "doc-1:chunk:chunk_001",
                "title": "Doc One",
                "pageIndices": [2],
                "markdownStartLine": 20,
                "markdownEndLine": 30,
                "line_regions": [
                    {"page_index": 2, "bbox_2d": [1, 2, 3, 4]},
                ],
                "pdf_regions": [],
                "snippet": "Chunk preview",
            }
        ],
    }
    events = [
        event
        async for event in _step_events_from_updates(
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content='[{"chunk_id":"chunk_001","statements":[]}]',
                            name="retrieve_project_context",
                            tool_call_id="call-rag",
                            artifact=artifact,
                        )
                    ]
                }
            },
            state=state,
        )
    ]

    chunks = _ui_chunks("".join(events))
    assert [chunk["type"] for chunk in chunks if isinstance(chunk, dict)] == [
        "tool-output-available",
        "data-rag-sources",
        "finish-step",
    ]
    data_part = chunks[1]
    assert isinstance(data_part, dict)
    assert data_part["id"] == "call-rag"
    assert data_part["data"]["toolCallId"] == "call-rag"
    assert data_part["data"]["sources"][0]["line_regions"] == [
        {"page_index": 2, "bbox_2d": [1, 2, 3, 4]}
    ]
    persisted_parts = state.tool_steps.persisted_parts()
    assert persisted_parts[1]["state"] == "output-available"
    assert persisted_parts[1]["output"] == [{"chunk_id": "chunk_001", "statements": []}]
    assert persisted_parts[2] == {
        "type": "data-rag-sources",
        "id": "call-rag",
        "data": {
            **artifact,
            "toolCallId": "call-rag",
        },
    }


async def test_step_events_title_invalid_tool() -> None:
    events = [
        event
        async for event in _step_events_from_updates(
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "invalid_tool",
                                    "args": {
                                        "tool": "bad_tool",
                                        "error": "Unknown tool",
                                    },
                                    "id": "call-invalid",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                }
            },
        )
    ]

    chunks = _ui_chunks("".join(events))
    tool_input = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-input-available"
    )
    assert tool_input["toolName"] == "invalid_tool"
    assert tool_input["title"] == "Tool error"
