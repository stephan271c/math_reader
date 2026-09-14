from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.chat.agent.tool.artifacts import (
    retrieval_citation_refs,
    retrieval_model_result,
    retrieval_source_artifact,
)
from app.chat.agent.tool.registration import canonicalize_pdf_chat_tool_input
from app.chat.assistant_payloads import AssistantProjectDocumentsResult
from app.chat.context.assistant_metadata import AssistantUiPart as AssistantUiPartV4
from app.chat.streaming import mapper as stream_mapper_module
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from app.chat.streaming.mapper import (
    AssistantStreamState,
    StreamEventMapper,
)
from app.chat.streaming.protocol import ToolInputAvailableChunk, encode_ui_sse_chunk
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    RagSourcesArtifact,
    ToolOutputResult,
)
from app.rag.retrieval_results import RetrievalResult
from app.statement_index.context import statement_metadata_for_retrieval_results
from app.statement_index.schemas import StatementRetrievalGraphRecord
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
    state.start_tool_call(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_input=canonicalize_pdf_chat_tool_input(
            tool_name=tool_name, tool_input=tool_input
        ),
        title=f"Using {tool_name}",
    )
    return state


def _dump_parts(
    parts: tuple[AssistantUiPartV4, ...],
) -> tuple[dict[str, object], ...]:
    return tuple(
        part.model_dump(mode="json", by_alias=True, exclude_unset=True)
        for part in parts
    )


def _without_durations(
    parts: tuple[dict[str, object], ...],
) -> tuple[dict[str, object], ...]:
    return tuple(
        {key: value for key, value in part.items() if key not in {"duration_ms", "id"}}
        for part in parts
    )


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


def _completed_content_parts_from_live_events(
    events: list[Any],
) -> tuple[dict[str, str], ...]:
    ordered_parts: list[tuple[str, str]] = []
    fragments_by_id: dict[str, list[str]] = {}
    for event in events:
        if event.type in {"text-start", "reasoning-start"}:
            ordered_parts.append((event.type.removesuffix("-start"), event.id))
            fragments_by_id[event.id] = []
        elif event.type in {"text-delta", "reasoning-delta"}:
            fragments_by_id[event.id].append(event.delta)
    return tuple(
        {"type": part_type, "text": text, "state": "done"}
        for part_type, part_id in ordered_parts
        if (text := "".join(fragments_by_id[part_id]))
    )


def test_assistant_stream_state_streams_text_parts() -> None:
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
    assert first_events[0].id == first_events[1].id
    assert first_events[0].id == second_events[0].id
    assert restarted_events[0].id.endswith("-1")


def test_assistant_stream_state_persists_ordered_reasoning_segments() -> None:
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
    assert first_events[0].id == first_events[1].id
    assert first_events[0].id == second_events[0].id
    assert restarted_events[0].id.endswith("-1")
    state.finish_active_content_parts()
    completed = state.completed()
    assert completed.emitted_text == ""
    dumped = _dump_parts(completed.persisted_ui_parts)
    assert _without_durations(dumped) == (
        {"type": "reasoning", "text": "plan more", "state": "done"},
        {"type": "reasoning", "text": "again", "state": "done"},
    )
    assert all(isinstance(part["duration_ms"], int) for part in dumped)
    assert len(completed.activity_segment_durations_ms) == 1


def test_three_reasoning_blocks_have_independent_monotonic_durations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1.0
    monkeypatch.setattr(stream_mapper_module, "perf_counter", lambda: now)
    state = AssistantStreamState(execution_started_at=0.0)
    no_input = canonicalize_pdf_chat_tool_input(
        tool_name="list_project_documents",
        tool_input={},
    )
    empty_output = ToolOutputResult(
        status="success",
        output=AssistantProjectDocumentsResult(documents=(), truncated=False),
        tool_name="list_project_documents",
    )

    state.append_reasoning_delta("first")
    now = 3.0
    first_end = state.finish_active_reasoning_part()
    state.start_tool_call(
        tool_call_id="call-1",
        tool_name="list_project_documents",
        tool_input=no_input,
        title="Listing documents",
    )
    state.complete_tool_call(
        tool_call_id="call-1",
        output_result=empty_output,
        data_chunks=(),
    )
    now = 5.0
    state.append_reasoning_delta("second")
    now = 7.0
    second_end = state.finish_active_reasoning_part()
    state.start_tool_call(
        tool_call_id="call-2",
        tool_name="list_project_documents",
        tool_input=no_input,
        title="Listing documents",
    )
    state.complete_tool_call(
        tool_call_id="call-2",
        output_result=empty_output,
        data_chunks=(),
    )
    now = 9.0
    state.append_reasoning_delta("third")
    now = 12.0
    answer_events = state.append_text_delta("answer")
    now = 14.0
    state.finish_active_content_parts()

    completed = state.completed()
    reasoning_parts = [
        part for part in completed.persisted_ui_parts if part.type == "reasoning"
    ]
    assert [part.text for part in reasoning_parts] == ["first", "second", "third"]
    assert [part.duration_ms for part in reasoning_parts] == [2_000, 2_000, 3_000]
    assert completed.activity_segment_durations_ms == (12_000,)
    assert first_end[0].provider_metadata.math_reader.duration_ms == 2_000
    assert second_end[0].provider_metadata.math_reader.duration_ms == 2_000
    assert answer_events[0].provider_metadata.math_reader.duration_ms == 3_000


def test_activity_segment_durations_follow_visible_text_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1.0
    monkeypatch.setattr(stream_mapper_module, "perf_counter", lambda: now)
    state = AssistantStreamState(execution_started_at=0.0)

    state.append_reasoning_delta("first thought")
    now = 3.0
    state.append_text_delta("intermediate response")
    now = 7.0
    state.append_reasoning_delta("second thought")
    now = 12.0
    state.append_text_delta("final response")
    now = 20.0
    state.finish_active_content_parts()

    completed = state.completed()
    assert completed.activity_segment_durations_ms == (3_000, 5_000)


def test_activity_after_initial_visible_text_starts_at_the_activity_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1.0
    monkeypatch.setattr(stream_mapper_module, "perf_counter", lambda: now)
    state = AssistantStreamState(execution_started_at=0.0)

    state.append_text_delta("preface")
    now = 5.0
    state.append_reasoning_delta("thought")
    now = 9.0
    state.append_text_delta("answer")
    now = 13.0
    state.finish_active_content_parts()

    completed = state.completed()
    assert completed.activity_segment_durations_ms == (4_000,)


def test_assistant_stream_state_completed_assembles_streamed_text_once() -> None:
    state = AssistantStreamState()

    events = [
        *state.append_text_delta("Hello "),
        *state.append_text_delta("world"),
        *state.finish_active_content_parts(),
    ]

    completed = state.completed()
    assert completed.emitted_text == "Hello world"
    assert _dump_parts(completed.persisted_ui_parts) == (
        {
            "id": events[0].id,
            "type": "text",
            "text": "Hello world",
            "state": "done",
        },
    )
    assert _without_durations(_dump_parts(completed.persisted_ui_parts)) == (
        _completed_content_parts_from_live_events(events)
    )
    assert state.completed() is completed


def test_assistant_stream_state_rejects_half_open_content_part() -> None:
    state = AssistantStreamState()
    state.append_reasoning_delta("unfinished")

    with pytest.raises(RuntimeError, match="finalized before completion"):
        state.completed()

    state.finish_active_content_parts()
    dumped = _dump_parts(state.completed().persisted_ui_parts)
    assert _without_durations(dumped) == (
        {"type": "reasoning", "text": "unfinished", "state": "done"},
    )
    assert isinstance(dumped[0]["duration_ms"], int)


def test_assistant_stream_state_omits_empty_content_parts() -> None:
    state = AssistantStreamState()
    events = [
        *state.append_reasoning_delta(""),
        *state.append_text_delta("kept"),
        *state.append_reasoning_delta(""),
        *state.append_text_delta(""),
        *state.finish_active_content_parts(),
    ]

    completed = state.completed()

    assert completed.emitted_text == "kept"
    assert _without_durations(_dump_parts(completed.persisted_ui_parts)) == (
        {"type": "text", "text": "kept", "state": "done"},
    )
    assert _without_durations(_dump_parts(completed.persisted_ui_parts)) == (
        _completed_content_parts_from_live_events(events)
    )


def test_assistant_stream_state_allows_interleaved_text_and_reasoning() -> None:
    state = AssistantStreamState()

    events = [
        *state.append_text_delta("before"),
        *state.append_reasoning_delta("trace"),
        *state.append_text_delta("after"),
        *state.finish_active_content_parts(),
    ]

    assert [event.type for event in events] == [
        "text-start",
        "text-delta",
        "text-end",
        "reasoning-start",
        "reasoning-delta",
        "reasoning-end",
        "text-start",
        "text-delta",
        "text-end",
    ]
    completed = state.completed()
    assert completed.emitted_text == "beforeafter"
    assert _without_durations(_dump_parts(completed.persisted_ui_parts)) == (
        {"type": "text", "text": "before", "state": "done"},
        {"type": "reasoning", "text": "trace", "state": "done"},
        {"type": "text", "text": "after", "state": "done"},
    )
    assert len(completed.activity_segment_durations_ms) == 1


def test_reasoning_to_text_settles_reasoning_before_final_answer() -> None:
    state = AssistantStreamState()

    events = [
        *state.append_reasoning_delta("first"),
        *state.append_text_delta("answer"),
        *state.finish_active_content_parts(),
    ]

    assert [event.type for event in events] == [
        "reasoning-start",
        "reasoning-delta",
        "reasoning-end",
        "text-start",
        "text-delta",
        "text-end",
    ]
    completed = state.completed()
    assert completed.emitted_text == "answer"
    assert _without_durations(_dump_parts(completed.persisted_ui_parts)) == (
        {"type": "reasoning", "text": "first", "state": "done"},
        {"type": "text", "text": "answer", "state": "done"},
    )


def test_completed_assistant_owns_detached_provider_input_and_seals_state() -> None:
    tool_input: dict[str, Any] = {
        "query": "theorem",
        "scope": "document",
        "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
    }
    state = AssistantStreamState()
    admitted_input = canonicalize_pdf_chat_tool_input(
        tool_name="search_project", tool_input=tool_input
    )

    assert state.start_tool_call(
        tool_call_id="call-1",
        tool_name="search_project",
        tool_input=admitted_input,
        title="Retrieving context",
    )
    tool_input["document_id"] = "mutated"
    assert state.complete_tool_call(
        tool_call_id="call-1",
        output_result=ToolOutputResult(
            status="success",
            output=(),
            tool_name="search_project",
            artifact=RagSourcesArtifact.from_artifact(
                {"sources": []},
                tool_name="search_project",
            ),
        ),
        data_chunks=(),
    )

    completed = state.completed()

    assert _dump_parts(completed.persisted_ui_parts)[0] == {
        "type": "tool-search_project",
        "toolCallId": "call-1",
        "state": "output-available",
        "input": {"summary": "Query: theorem"},
        "title": "Retrieving context",
    }
    with pytest.raises(RuntimeError, match="immutable"):
        state.append_text_delta("too late")


def test_stream_event_mapper_maps_interleaved_text_and_reasoning_parts() -> None:
    chunks = _message_events_from_content(
        [
            {"type": "reasoning", "text": "private thought"},
            {"type": "text", "text": "Public preface"},
            {"type": "reasoning", "text": "more thought"},
            {"type": "text", "text": "Public answer"},
        ]
    )

    assert [chunk["type"] for chunk in chunks if isinstance(chunk, dict)] == [
        "reasoning-start",
        "reasoning-delta",
        "reasoning-end",
        "text-start",
        "text-delta",
        "text-end",
        "reasoning-start",
        "reasoning-delta",
        "reasoning-end",
        "text-start",
        "text-delta",
    ]
    assert chunks[1]["delta"] == "private thought"
    assert chunks[4]["delta"] == "Public preface"
    assert chunks[7]["delta"] == "more thought"
    assert chunks[10]["delta"] == "Public answer"


def test_stream_event_mapper_restarts_reasoning_after_tool_result() -> None:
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
            "type": "messages",
            "data": (
                AIMessageChunk(content=[{"type": "text", "text": "Checking"}]),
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
                            content='{"documents": [], "truncated": false}',
                            name="list_project_documents",
                            tool_call_id="call-list",
                            artifact={"documents": [], "truncated": False},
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
        "reasoning-end",
        "text-start",
        "text-delta",
        "text-end",
        "tool-input-available",
        "tool-output-available",
        "data-project-documents-result",
        "reasoning-start",
        "reasoning-delta",
    ]
    reasoning_starts = [
        chunk
        for chunk in encoded_chunks
        if isinstance(chunk, dict) and chunk["type"] == "reasoning-start"
    ]
    assert reasoning_starts[1]["id"].endswith("-4")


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
                        content='{"documents": [], "truncated": false}',
                        name="list_project_documents",
                        tool_call_id="call-list",
                        artifact={"documents": [], "truncated": False},
                    )
                ]
            }
        },
    }

    first_events = mapper.events_from_agent_chunk(tool_update)
    second_events = mapper.events_from_agent_chunk(tool_update)

    assert [event.type for event in first_events] == [
        "tool-output-available",
        "data-project-documents-result",
    ]
    assert second_events == []


async def test_real_retrieval_projection_completes_statement_tool_update() -> None:
    document_id = uuid4()
    ocr_text = r"Theorem 7. Let $x^{\prime}$ be fixed."
    reconciled_text = r"Theorem 7. Let $x^\prime$ be fixed."
    result = RetrievalResult(
        document_id=document_id,
        chunk_id="chunk-statement",
        score=0.9,
        text=ocr_text,
        markdown_start_offset=0,
        markdown_end_offset=len(ocr_text),
        markdown_start_line=1,
        markdown_end_line=1,
        page_indices=[],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[7],
        math_spans=[],
    )

    class FocusedQueries:
        async def get_retrieval_graph_by_indices(self, **kwargs):
            assert kwargs == {
                "document_id": document_id,
                "statement_indices": [7],
            }
            return [
                StatementRetrievalGraphRecord(
                    document_id=document_id,
                    statement_index=7,
                    name="Theorem 7",
                    statement_text=reconciled_text,
                    references=(),
                    used_by=(),
                )
            ]

        async def get_display_names_by_indices(self, **kwargs):
            assert kwargs == {
                "document_id": document_id,
                "statement_indices": [],
            }
            return []

    statement_contexts = await statement_metadata_for_retrieval_results(
        queries=FocusedQueries(),  # type: ignore[arg-type]
        results=[result],
    )
    citation_refs = retrieval_citation_refs([result])
    model_result = retrieval_model_result(
        result,
        document_title="Paper",
        document_reference="paper.pdf",
        citation_ref=citation_refs[(document_id, result.chunk_id)],
        statements=statement_contexts[(document_id, result.chunk_id)],
        companions=[],
    )
    artifact = retrieval_source_artifact(
        [result],
        document_titles={document_id: "Paper"},
        citation_refs=citation_refs,
    )
    message = ToolMessage(
        content=json.dumps([model_result]),
        name="search_project",
        tool_call_id="call-retrieve",
        artifact=artifact,
    )
    state = _state_with_started_tool_call(
        tool_call_id="call-retrieve",
        tool_name="search_project",
        tool_input={"query": "theorem 7", "scope": "project"},
    )

    events = StreamEventMapper(state).events_from_agent_chunk(
        {"type": "updates", "data": {"tools": {"messages": [message]}}}
    )

    assert model_result["text"] == ocr_text
    assert model_result["statements"] == [
        {"name": "Theorem 7", "references": [], "used_by": []}
    ]
    assert reconciled_text not in message.content
    assert [event.type for event in events] == [
        "tool-output-available",
        "data-rag-sources",
    ]
    assert state.tool_steps.is_completed("call-retrieve") is True
    assert [part.type for part in state.completed().persisted_ui_parts] == [
        "tool-search_project",
        "data-rag-sources",
    ]


def test_stream_event_mapper_settles_parallel_calls_by_id_without_step_events() -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    input_events = mapper.events_from_agent_chunk(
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
                                    "id": "call-first",
                                    "type": "tool_call",
                                },
                                {
                                    "name": "list_project_documents",
                                    "args": {},
                                    "id": "call-second",
                                    "type": "tool_call",
                                },
                            ],
                        )
                    ]
                }
            },
        }
    )

    assert [event.type for event in input_events] == [
        "tool-input-available",
        "tool-input-available",
    ]
    assert [event.tool_call_id for event in input_events] == [
        "call-first",
        "call-second",
    ]

    output_events = []
    for tool_call_id in ("call-second", "call-first"):
        output_events.extend(
            mapper.events_from_agent_chunk(
                {
                    "type": "updates",
                    "data": {
                        "tools": {
                            "messages": [
                                ToolMessage(
                                    content=('{"documents": [], "truncated": false}'),
                                    name="list_project_documents",
                                    tool_call_id=tool_call_id,
                                    artifact={"documents": [], "truncated": False},
                                )
                            ]
                        }
                    },
                }
            )
        )

    output_chunks = [
        event for event in output_events if event.type == "tool-output-available"
    ]
    assert [event.tool_call_id for event in output_chunks] == [
        "call-second",
        "call-first",
    ]
    completed_parts = state.completed().persisted_ui_parts
    assert [part.tool_call_id for part in completed_parts[:2]] == [
        "call-first",
        "call-second",
    ]
    assert all(part.state == "output-available" for part in completed_parts[:2])
    assert all(
        event.type not in {"start-step", "finish-step"}
        for event in [*input_events, *output_events]
    )


@pytest.mark.parametrize("complete_first", [False, True])
def test_stream_event_mapper_ignores_owned_tool_input_before_unused_validation(
    complete_first: bool,
) -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)

    first_events = mapper.events_from_agent_chunk(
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
    if complete_first:
        completion_events = mapper.events_from_agent_chunk(
            {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content='{"documents": [], "truncated": false}',
                                name="list_project_documents",
                                tool_call_id="call-list",
                                artifact={"documents": [], "truncated": False},
                            )
                        ]
                    }
                },
            }
        )
        assert [event.type for event in completion_events] == [
            "tool-output-available",
            "data-project-documents-result",
        ]
    duplicate_with_bad_args = AIMessage.model_construct(
        content="",
        tool_calls=[
            {
                "name": None,
                "args": "{}",
                "id": "call-list",
                "type": "tool_call",
            }
        ],
    )

    duplicate_events = mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {
                "agent": {"messages": [duplicate_with_bad_args]},
            },
        }
    )

    assert [event.type for event in first_events] == ["tool-input-available"]
    assert duplicate_events == []
    assert state.completed().persisted_ui_parts[0].input.model_dump(
        mode="json", exclude_unset=True
    ) == {"summary": "All project documents"}


def test_stream_event_mapper_canonicalizes_each_owned_tool_call_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonicalization_calls: list[tuple[str, dict[str, object]]] = []
    title_calls: list[str] = []
    canonicalize = stream_mapper_module.canonicalize_pdf_chat_tool_input
    title = stream_mapper_module.tool_step_title

    def count_canonicalization(*, tool_name: str, tool_input: dict[str, object]):
        canonicalization_calls.append((tool_name, tool_input))
        return canonicalize(tool_name=tool_name, tool_input=tool_input)

    def count_title(tool_name: str) -> str:
        title_calls.append(tool_name)
        return title(tool_name)

    monkeypatch.setattr(
        stream_mapper_module,
        "canonicalize_pdf_chat_tool_input",
        count_canonicalization,
    )
    monkeypatch.setattr(stream_mapper_module, "tool_step_title", count_title)
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    repeated_call = {
        "name": "list_project_documents",
        "args": {},
        "id": "call-list",
        "type": "tool_call",
    }
    message = AIMessage(
        content="",
        tool_calls=[repeated_call, repeated_call, repeated_call],
    )

    events = mapper.events_from_agent_chunk(
        {"type": "updates", "data": {"agent": {"messages": [message]}}}
    )

    assert [event.type for event in events] == ["tool-input-available"]
    assert canonicalization_calls == [("list_project_documents", {})]
    assert title_calls == ["list_project_documents"]
    assert len(state.completed().persisted_ui_parts) == 1


def test_stream_event_mapper_keeps_guard_for_owned_call_after_completion() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
    )
    state.completed()
    mapper = StreamEventMapper(state)
    duplicate = AIMessage(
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

    with pytest.raises(RuntimeError, match="immutable"):
        mapper.events_from_agent_chunk(
            {
                "type": "updates",
                "data": {"agent": {"messages": [duplicate]}},
            }
        )


@pytest.mark.parametrize(
    ("tool_name", "provider_input", "display_input"),
    [
        (
            "list_project_documents",
            {},
            {"summary": "All project documents"},
        ),
        (
            "search_project",
            {
                "query": "compactness theorem",
                "scope": "document",
                "document_id": "E0A5A4A8-6F71-48C8-B91D-33AC8D004733",
            },
            {"summary": "Query: compactness theorem"},
        ),
        (
            "search_statements",
            {
                "query": "Theorem 4.5",
                "document_id": "{e0a5a4a8-6f71-48c8-b91d-33ac8d004733}",
            },
            {"summary": "Query: Theorem 4.5"},
        ),
        (
            "read_source",
            {
                "source": "project",
                "reference": "notes.pdf",
                "offset": 4,
                "limit": 20,
            },
            {"summary": "notes.pdf (project), starting at line 4, up to 20 lines"},
        ),
    ],
)
def test_stream_event_mapper_admits_canonical_tool_inputs(
    tool_name: str,
    provider_input: dict[str, object],
    display_input: dict[str, object],
) -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    ai_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": provider_input,
                "id": "call-valid",
                "type": "tool_call",
            }
        ],
    )
    events = mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {"agent": {"messages": [ai_message]}},
        }
    )

    tool_input_event = events[0]
    assert isinstance(tool_input_event, ToolInputAvailableChunk)
    assert tool_input_event.input.model_dump(mode="json") == display_input
    ai_message.tool_calls[0]["args"].clear()
    completed = state.completed()
    assert (
        completed.persisted_ui_parts[0].input.model_dump(
            mode="json", exclude_unset=True
        )
        == display_input
    )


@pytest.mark.parametrize(
    ("tool_call", "tool_message"),
    [
        (
            {
                "name": "search_statements",
                "args": {
                    "query": "Lemma 1",
                    "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
                },
                "id": "call-statement-binding",
                "type": "tool_call",
            },
            ToolMessage(
                content=json.dumps(
                    {
                        "matches": [
                            {
                                "name": "Lemma 1",
                                "source": "project",
                                "reference": "other.pdf",
                                "statement": "A lemma.",
                                "proof": None,
                                "references": [],
                                "used_by": [],
                                "source_ref": "doc-other:statement:1",
                            }
                        ]
                    }
                ),
                name="search_statements",
                tool_call_id="call-statement-binding",
                artifact={
                    "sources": [
                        {
                            "citationId": "doc-other:statement:1",
                            "sourceRef": "doc-other:statement:1",
                            "documentId": "doc-other",
                            "title": "Other",
                            "statementIndex": 1,
                            "name": "Lemma 1",
                            "rank": 1,
                            "markdownLocation": {
                                "start_line": None,
                                "end_line": None,
                                "start_offset": 0,
                                "end_offset": 8,
                            },
                            "proofMarkdownLocation": {
                                "start_line": None,
                                "end_line": None,
                                "start_offset": None,
                                "end_offset": None,
                            },
                            "nameResolution": {
                                "method": "exact",
                                "type_match_method": None,
                                "ambiguous": False,
                                "candidate_count": 1,
                            },
                            "target": None,
                        }
                    ]
                },
            ),
        ),
        (
            {
                "name": "read_source",
                "args": {
                    "source": "project",
                    "reference": "notes.pdf",
                    "offset": 20,
                    "limit": 10,
                },
                "id": "call-read-binding",
                "type": "tool_call",
            },
            ToolMessage(
                content=json.dumps(
                    {
                        "source": "project",
                        "title": "Other",
                        "text": "\n".join(
                            "Other text" for line_number in range(20, 30)
                        ),
                        "next_offset": 30,
                    }
                ),
                name="read_source",
                tool_call_id="call-read-binding",
                artifact={
                    "kind": "project",
                    "documentId": "doc-other",
                    "title": "Other",
                    "requestedOffset": 20,
                    "effectiveLimit": 10,
                    "totalLines": 30,
                    "startLine": 20,
                    "endLine": 29,
                    "truncatedBy": "line_limit",
                    "source": None,
                },
            ),
        ),
        # Distinct non-resolving, valid-shape arXiv fixtures exercise binding.
        (
            {
                "name": "read_source",
                "args": {
                    "source": "arxiv",
                    "reference": "2012.40071v1",
                    "offset": 2,
                    "limit": 1,
                },
                "id": "call-arxiv-binding",
                "type": "tool_call",
            },
            ToolMessage(
                content=json.dumps(
                    {
                        "source": "arxiv",
                        "title": "Other paper",
                        "text": "Other paper text.",
                        "next_offset": None,
                    }
                ),
                name="read_source",
                tool_call_id="call-arxiv-binding",
                artifact={
                    "kind": "external",
                    "entries": [
                        {
                            "source": "arxiv",
                            "article_id": "2012.40072v1",
                            "upstream_source_key": "2012.40072v1",
                            "title": "Other paper",
                            "canonical_url": "https://arxiv.org/abs/2012.40072v1",
                            "section_label_or_tag": None,
                            "exact_model_visible_text": "Other paper text.",
                            "canonical_text": "Other paper text.",
                            "display_markdown": "Other paper text.",
                            "result_kind": "fetch",
                            "renderer": "official",
                        }
                    ],
                },
            ),
        ),
    ],
)
def test_stream_event_mapper_trusts_app_owned_sibling_projections(
    tool_call: dict[str, object],
    tool_message: ToolMessage,
) -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {
                "agent": {"messages": [AIMessage(content="", tool_calls=[tool_call])]}
            },
        }
    )

    mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {"tools": {"messages": [tool_message]}},
        }
    )

    persisted = state.completed().persisted_ui_parts
    assert persisted[0].state == "output-available"


@pytest.mark.parametrize(
    ("tool_name", "tool_input"),
    [
        ("list_project_documents", {"query": "wrong tool"}),
        ("search_project", {}),
        ("search_statements", {"query": 7}),
        ("search_project", {"query": "theorem", "scope": "workspace"}),
        ("read_source", {"source": "project", "reference": 7}),
        ("read_source", {"offset": 0}),
        ("read_source", {"limit": 0}),
    ],
)
def test_stream_event_mapper_safely_summarizes_recoverable_invalid_tool_inputs(
    tool_name: str,
    tool_input: dict[str, object],
) -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    ai_message = AIMessage.model_construct(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": tool_input,
                "id": "call-invalid",
                "type": "tool_call",
            }
        ],
    )

    input_events = mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {"agent": {"messages": [ai_message]}},
        }
    )
    output_events = mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="Correct the invalid arguments and retry.",
                            name=tool_name,
                            tool_call_id="call-invalid",
                            status="error",
                        )
                    ]
                }
            },
        }
    )

    assert [event.type for event in input_events] == ["tool-input-available"]
    assert input_events[0].input.model_dump(mode="json") == {
        "summary": f"Invalid arguments for {tool_name.replace('_', ' ')}"
    }
    assert [event.type for event in output_events] == ["tool-output-error"]
    persisted = state.completed().persisted_ui_parts
    assert len(persisted) == 1
    assert persisted[0].state == "output-error"
    assert persisted[0].input == input_events[0].input


def test_stream_event_mapper_bounds_unknown_tool_input_and_error_persistence() -> None:
    state = AssistantStreamState()
    mapper = StreamEventMapper(state)
    unknown_name = "invented_" + "x" * 500
    private_input = "private-token-" + "y" * 500
    ai_message = AIMessage.model_construct(
        content="",
        tool_calls=[
            {
                "name": unknown_name,
                "args": {"query": private_input},
                "id": "call-unknown",
                "type": "tool_call",
            }
        ],
    )

    input_events = mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {"agent": {"messages": [ai_message]}},
        }
    )
    output_events = mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="Unknown tool. Use: read_source, search_statements.",
                            name=unknown_name,
                            tool_call_id="call-unknown",
                            status="error",
                        )
                    ]
                }
            },
        }
    )

    assert [event.type for event in input_events] == ["tool-input-available"]
    assert input_events[0].input.model_dump(mode="json") == {
        "summary": "Unavailable tool"
    }
    assert input_events[0].title == "Unavailable tool"
    assert unknown_name not in str(input_events[0].model_dump(mode="json"))
    assert private_input not in str(input_events[0].model_dump(mode="json"))
    assert [event.type for event in output_events] == ["tool-output-error"]
    persisted = state.completed().persisted_ui_parts
    assert len(persisted) == 1
    assert persisted[0].state == "output-error"
    assert persisted[0].title == "Unavailable tool"
    assert persisted[0].input.model_dump(mode="json") == {"summary": "Unavailable tool"}
    assert unknown_name not in str(persisted[0].model_dump(mode="json"))
    assert private_input not in str(persisted[0].model_dump(mode="json"))


@pytest.mark.parametrize(
    ("tool_call", "message"),
    [
        (
            {"name": "read_source", "args": {}, "type": "tool_call"},
            "id must be a non-empty string",
        ),
        (
            {"name": "read_source", "args": {}, "id": "", "type": "tool_call"},
            "id must be a non-empty string",
        ),
        (
            {
                "name": "read_source",
                "args": "{}",
                "id": "call-read",
                "type": "tool_call",
            },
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
        tool_name="search_project",
        tool_input={"query": "compactness", "scope": "project"},
    )
    state.tool_steps.complete_tool_call(
        "call-rag",
        ToolOutputResult(
            status="success",
            output=(),
            tool_name="search_project",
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
                            name="search_project",
                            tool_call_id="call-rag",
                            artifact={"toolCallId": None, "sources": "bad"},
                        )
                    ]
                }
            },
        }
    )

    assert events == []


async def test_step_events_mixed_artifact_raises_for_known_source_tool() -> None:
    state = _state_with_started_tool_call(
        tool_call_id="call-mixed",
        tool_name="search_statements",
        tool_input={
            "query": "Lemma 4.4",
            "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        },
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
                                name="search_statements",
                                tool_call_id="call-mixed",
                                artifact={"targets": [], "sources": []},
                            )
                        ]
                    }
                },
                state=state,
            )
        ]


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


async def test_step_events_stream_and_persist_search_statements_artifact() -> None:
    provider_tool_call_id = "  tool-part-namespace-" + ("x" * 600) + "  "
    state = _state_with_started_tool_call(
        tool_call_id=provider_tool_call_id,
        tool_name="search_statements",
        tool_input={
            "query": "Lemma 4.4",
            "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        },
    )
    artifact = {
        "sources": [
            {
                "citationId": "doc-1:statement:4",
                "sourceRef": "doc-1:statement:4",
                "documentId": "doc-1",
                "title": "Doc One",
                "statementIndex": 4,
                "name": "Lemma 4.4",
                "rank": 1,
                "markdownLocation": {
                    "start_line": 1,
                    "end_line": 2,
                    "start_offset": None,
                    "end_offset": None,
                },
                "proofMarkdownLocation": {
                    "start_line": None,
                    "end_line": None,
                    "start_offset": None,
                    "end_offset": None,
                },
                "nameResolution": {
                    "method": "exact",
                    "type_match_method": None,
                    "ambiguous": False,
                    "candidate_count": 1,
                },
                "target": {
                    "kind": "pdf",
                    "pageIndices": [2],
                    "regions": [{"page_index": 2, "bbox_2d": [1, 2, 3, 4]}],
                },
            }
        ]
    }
    events = [
        event
        async for event in _step_events_from_updates(
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=(
                                '{"matches":[{"name":"Lemma 4.4",'
                                '"source":"project","reference":"doc-one.pdf",'
                                '"statement":"A lemma.","proof":null,'
                                '"references":[],"used_by":[],'
                                '"source_ref":"doc-1:statement:4"}]}'
                            ),
                            name="search_statements",
                            tool_call_id=provider_tool_call_id,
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
    ]
    data_part = chunks[1]
    assert isinstance(data_part, dict)
    assert data_part["id"].startswith(f"part-{state.assistant_message_id}-")
    assert len(data_part["id"]) <= 255
    assert data_part["data"]["toolCallId"] == provider_tool_call_id
    assert data_part["data"] == {
        "citationId": "doc-1:statement:4",
        "documentId": "doc-1",
        "toolCallId": provider_tool_call_id,
        "title": "Doc One",
        "statementIndex": 4,
        "name": "Lemma 4.4",
        "sourceRef": "doc-1:statement:4",
        "regions": [
            {
                "page_index": 2,
                "rect": {"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0},
            }
        ],
        "snippet": "A lemma.",
    }
