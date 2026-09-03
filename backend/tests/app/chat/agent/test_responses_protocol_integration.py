from __future__ import annotations

from collections.abc import Iterable
import json
from typing import Any
from uuid import UUID

import httpx
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from app.chat.agent.chat_model import ProviderRetryChatOpenAI
from app.chat.message_parts import assistant_message_parts, message_parts_to_storage
from app.chat.observability import ChatObservabilityRecorder
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from app.chat.streaming.mapper import AssistantStreamState, StreamEventMapper
from app.observability.contracts import CorrelationSnapshot


ASSISTANT_MESSAGE_ID = UUID("80000000-0000-0000-0000-000000002034")


def _response_envelope(
    *, response_id: str, output: list[dict[str, object]], total_tokens: int
) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "test-model",
        "output": output,
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": None,
        "store": False,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": total_tokens - 1,
            "output_tokens": 1,
            "total_tokens": total_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "user": None,
        "metadata": {"provider_trace": "must-not-persist"},
    }


def _responses_tool_events() -> list[dict[str, object]]:
    completed_item = {
        "id": "fc_provider_response_id",
        "type": "function_call",
        "call_id": "call-list",
        "name": "list_project_documents",
        "arguments": "{}",
        "status": "completed",
    }
    return [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": completed_item | {"arguments": "", "status": "in_progress"},
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_provider_response_id",
            "output_index": 0,
            "delta": "{}",
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_provider_response_id",
            "output_index": 0,
            "arguments": "{}",
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": completed_item,
        },
        {
            "type": "response.completed",
            "response": _response_envelope(
                response_id="resp_provider_response_id",
                output=[completed_item],
                total_tokens=2,
            ),
        },
    ]


def _responses_text_events() -> list[dict[str, object]]:
    item = {
        "id": "msg_provider_response_id",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [
            {
                "type": "output_text",
                "text": "done",
                "annotations": [],
                "logprobs": [],
            }
        ],
    }
    return [
        {
            "type": "response.output_text.delta",
            "item_id": "msg_provider_response_id",
            "output_index": 0,
            "content_index": 0,
            "delta": "done",
            "logprobs": [],
        },
        {
            "type": "response.completed",
            "response": _response_envelope(
                response_id="resp_second_response_id",
                output=[item],
                total_tokens=3,
            ),
        },
    ]


def _responses_sse(events: Iterable[dict[str, object]]) -> str:
    return (
        "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        )
        + "data: [DONE]\n\n"
    )


def _chat_completions_tool_sse() -> str:
    chunks = [
        {
            "id": "chatcmpl-provider-response-id",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-list",
                                "type": "function",
                                "function": {
                                    "name": "list_project_documents",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-provider-response-id",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    ]
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + (
        "data: [DONE]\n\n"
    )


def _model_with_responses(
    handler: Any,
) -> ProviderRetryChatOpenAI:
    return ProviderRetryChatOpenAI(
        model="test-model",
        api_key="test-key",
        base_url="https://provider.example/v1",
        use_responses_api=True,
        output_version="responses/v1",
        streaming=True,
        stream_usage=True,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _aggregate(chunks: list[AIMessageChunk]) -> AIMessageChunk:
    combined = chunks[0]
    for chunk in chunks[1:]:
        combined += chunk
    return combined


def _ordered_product_storage(tool_chunks: list[AIMessageChunk]) -> dict[str, object]:
    state = AssistantStreamState(assistant_message_id=ASSISTANT_MESSAGE_ID)
    mapper = StreamEventMapper(state)
    for chunk in tool_chunks:
        mapper.events_from_agent_chunk(
            {
                "type": "messages",
                "data": (
                    chunk,
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }
        )
    mapper.events_from_agent_chunk(
        {
            "type": "updates",
            "data": {"agent": {"messages": [_aggregate(tool_chunks)]}},
        }
    )
    mapper.events_from_agent_chunk(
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
    mapper.events_from_agent_chunk(
        {
            "type": "messages",
            "data": (
                AIMessageChunk(content=[{"type": "text", "text": "done"}]),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            ),
        }
    )
    state.finish_active_content_parts()
    document = assistant_message_parts(
        message_id=ASSISTANT_MESSAGE_ID,
        ui_parts=state.completed().persisted_ui_parts,
    )
    return message_parts_to_storage(document)


def test_responses_tool_stream_becomes_langchain_tool_chunks_and_ordered_parts() -> (
    None
):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_responses_sse(_responses_tool_events()),
        )

    chunks = list(_model_with_responses(handler).stream([HumanMessage(content="list")]))
    combined = _aggregate(chunks)
    storage = _ordered_product_storage(chunks)

    assert combined.tool_calls == [
        {
            "name": "list_project_documents",
            "args": {},
            "id": "call-list",
            "type": "tool_call",
        }
    ]
    assert [part["type"] for part in storage["parts"]] == [
        "tool-list_project_documents",
        "data-project-documents-result",
        "text",
    ]
    assert storage["parts"][-1]["text"] == "done"


def test_responses_and_chat_completions_yield_equivalent_product_parts() -> None:
    def responses_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_responses_sse(_responses_tool_events()),
        )

    def chat_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_chat_completions_tool_sse(),
        )

    responses_chunks = list(
        _model_with_responses(responses_handler).stream([HumanMessage(content="list")])
    )
    chat_model = ChatOpenAI(
        model="test-model",
        api_key="test-key",
        base_url="https://provider.example/v1",
        use_responses_api=False,
        streaming=True,
        stream_usage=True,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(chat_handler)),
    )
    chat_chunks = list(chat_model.stream([HumanMessage(content="list")]))

    assert _ordered_product_storage(responses_chunks) == _ordered_product_storage(
        chat_chunks
    )


def test_provider_response_identity_and_metadata_do_not_enter_parts_json() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_responses_sse(_responses_tool_events()),
        )

    chunks = list(_model_with_responses(handler).stream([HumanMessage(content="list")]))
    combined = _aggregate(chunks)
    serialized = repr(_ordered_product_storage(chunks))

    assert combined.response_metadata["model_provider"] == "openai"
    for provider_value in (
        "resp_provider_response_id",
        "fc_provider_response_id",
        "provider_trace",
        "model_provider",
        "response_metadata",
    ):
        assert provider_value not in serialized


async def test_responses_usage_reaches_chat_observability() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_responses_sse(_responses_tool_events()),
        )

    chunks = list(_model_with_responses(handler).stream([HumanMessage(content="list")]))
    records: list[Any] = []

    class Recorder:
        async def record(self, record: Any) -> None:
            records.append(record)

    observability = ChatObservabilityRecorder(correlation=CorrelationSnapshot())
    observability._usage_recorder = Recorder()  # type: ignore[assignment]

    await observability.record_model_success(
        response=ModelResponse(result=[_aggregate(chunks)]),
        llm_call_id="llm_responses_usage",
        duration_ms=7,
    )

    assert len(records) == 1
    assert records[0].metrics.input_tokens == 1
    assert records[0].metrics.output_tokens == 1
    assert records[0].metrics.total_tokens == 2


def test_checkpointed_tool_call_and_result_are_converted_on_next_request() -> None:
    requests: list[dict[str, object]] = []
    bodies = iter(
        (
            _responses_sse(_responses_tool_events()),
            _responses_sse(_responses_text_events()),
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=next(bodies),
        )

    model = _model_with_responses(handler)
    first_chunks = list(model.stream([HumanMessage(content="list")]))
    checkpointed_ai_message = _aggregate(first_chunks)
    tool_result = ToolMessage(
        content='{"documents": [], "truncated": false}',
        name="list_project_documents",
        tool_call_id="call-list",
        artifact={"private_provenance": "must-not-reach-provider"},
    )

    second_chunks = list(
        model.stream(
            [HumanMessage(content="list"), checkpointed_ai_message, tool_result]
        )
    )

    assert "done" == "".join(chunk.text for chunk in second_chunks)
    assert requests[1]["input"] == [
        {"content": "list", "role": "user", "type": "message"},
        {
            "type": "function_call",
            "name": "list_project_documents",
            "arguments": "{}",
            "call_id": "call-list",
            "id": "fc_provider_response_id",
        },
        {
            "type": "function_call_output",
            "output": '{"documents": [], "truncated": false}',
            "call_id": "call-list",
        },
    ]
    assert "private_provenance" not in repr(requests[1])
