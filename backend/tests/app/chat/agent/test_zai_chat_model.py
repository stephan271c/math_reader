from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from litellm.exceptions import Timeout

import app.chat.agent.provider_retry as provider_retry_module
import app.chat.agent.zai_chat_model as zai_chat_model_module
from app.chat.agent.zai_chat_model import ZaiChatModel, messages_to_zai_payload

RETRIES_AFTER_INITIAL = 2


def _timeout() -> Timeout:
    return Timeout("transient", model="test-model", llm_provider="test-provider")


def test_zai_message_serialization_falls_back_to_content_reasoning() -> None:
    messages = [
        SystemMessage(content="system"),
        HumanMessage(content="question"),
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "think-1"},
                {"type": "reasoning", "reasoning": "think-2"},
                {"type": "text", "text": "visible"},
            ],
            tool_calls=[
                {
                    "name": "read_source",
                    "args": {
                        "source": "project",
                        "reference": "paper.pdf",
                        "offset": 35,
                        "limit": 29,
                    },
                    "id": "call-read",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content='{"ok": true}', tool_call_id="call-read"),
    ]
    before = deepcopy([message.model_dump(mode="python") for message in messages])

    assert messages_to_zai_payload(messages) == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "visible",
            "reasoning_content": "think-1think-2",
            "tool_calls": [
                {
                    "id": "call-read",
                    "type": "function",
                    "function": {
                        "name": "read_source",
                        "arguments": (
                            '{"source":"project","reference":"paper.pdf","offset":35,"limit":29}'
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-read", "content": '{"ok": true}'},
    ]
    assert [message.model_dump(mode="python") for message in messages] == before


def test_zai_message_serialization_prefers_native_reasoning_value() -> None:
    message = AIMessage(
        content=[
            {"type": "reasoning", "reasoning": "content representation"},
            {"type": "text", "text": "visible"},
        ],
        additional_kwargs={"reasoning_content": "native representation"},
    )
    before = deepcopy(message.model_dump(mode="python"))

    assert messages_to_zai_payload([message]) == [
        {
            "role": "assistant",
            "content": "visible",
            "reasoning_content": "native representation",
        }
    ]
    assert message.model_dump(mode="python") == before


def test_zai_request_payload_uses_raw_litellm_fields() -> None:
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        retries_after_initial=5,
        extra_body={"thinking": {"type": "enabled", "clear_thinking": False}},
    )

    payload = model._request_payload(
        [HumanMessage(content="question")],
        stop=None,
        stream=True,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read_source",
                    "description": "Read file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice="auto",
    )

    assert payload == {
        "model": "glm-5.1",
        "messages": [{"role": "user", "content": "question"}],
        "custom_llm_provider": "zai",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api_key": "key",
        "timeout": 1200.0,
        "max_retries": 0,
        "num_retries": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_source",
                    "description": "Read file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "tool_choice": "auto",
        "extra_body": {
            "thinking": {"type": "enabled", "clear_thinking": False},
            "tool_stream": True,
        },
    }


def test_zai_generate_calls_raw_litellm_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_payload: dict[str, Any] = {}

    def fake_completion(**payload: Any) -> SimpleNamespace:
        recorded_payload.update(payload)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="visible",
                        reasoning_content="private",
                    )
                )
            ],
            usage={
                "prompt_tokens": 9,
                "completion_tokens": 4,
                "total_tokens": 13,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
            model="glm-5.1",
            _hidden_params={"response_cost": "0.0025"},
        )

    monkeypatch.setattr(zai_chat_model_module, "completion", fake_completion)
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        retries_after_initial=5,
        extra_body={"thinking": {"type": "enabled", "clear_thinking": False}},
    )

    result = model._generate([HumanMessage(content="question")], stop=["END"])

    assert recorded_payload == {
        "model": "glm-5.1",
        "messages": [{"role": "user", "content": "question"}],
        "custom_llm_provider": "zai",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api_key": "key",
        "timeout": 1200.0,
        "max_retries": 5,
        "stop": ["END"],
        "extra_body": {"thinking": {"type": "enabled", "clear_thinking": False}},
    }
    assert result.generations[0].message.content == [
        {"type": "reasoning", "reasoning": "private"},
        {"type": "text", "text": "visible"},
    ]
    assert result.generations[0].message.usage_metadata == {
        "input_tokens": 9,
        "output_tokens": 4,
        "total_tokens": 13,
        "input_token_details": {"cache_read": 3},
        "output_token_details": {"reasoning": 2},
    }
    assert result.generations[0].message.response_metadata == {
        "hidden_params": {"response_cost": "0.0025"},
    }


async def test_zai_agenerate_calls_raw_litellm_acompletion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_payload: dict[str, Any] = {}

    async def fake_acompletion(**payload: Any) -> SimpleNamespace:
        recorded_payload.update(payload)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="async visible",
                        reasoning_content=None,
                    )
                )
            ],
            usage=None,
            model="glm-5.1",
            _hidden_params={},
        )

    monkeypatch.setattr(zai_chat_model_module, "acompletion", fake_acompletion)
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        retries_after_initial=5,
    )

    result = await model._agenerate(
        [HumanMessage(content="question")],
        stop=["END"],
        max_tokens=64,
    )

    assert recorded_payload == {
        "model": "glm-5.1",
        "messages": [{"role": "user", "content": "question"}],
        "custom_llm_provider": "zai",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api_key": "key",
        "timeout": 1200.0,
        "max_retries": 5,
        "stop": ["END"],
        "max_tokens": 64,
    }
    assert result.generations[0].message.content == [
        {"type": "text", "text": "async visible"}
    ]


async def test_zai_astream_calls_raw_litellm_acompletion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_payload: dict[str, Any] = {}

    async def fake_stream():
        yield {
            "choices": [
                {
                    "delta": {
                        "reasoning_content": "private",
                        "content": "visible",
                    }
                }
            ]
        }
        yield {
            "choices": [],
            "usage": {
                "prompt_tokens": 7,
                "completion_tokens": 5,
                "total_tokens": 12,
            },
        }

    async def fake_acompletion(**payload: Any):
        recorded_payload.update(payload)
        return fake_stream()

    monkeypatch.setattr(zai_chat_model_module, "acompletion", fake_acompletion)
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        retries_after_initial=5,
        extra_body={"thinking": {"type": "enabled", "clear_thinking": False}},
    )

    chunks = [
        chunk async for chunk in model._astream([HumanMessage(content="question")])
    ]

    assert recorded_payload == {
        "model": "glm-5.1",
        "messages": [{"role": "user", "content": "question"}],
        "custom_llm_provider": "zai",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "api_key": "key",
        "timeout": 1200.0,
        "max_retries": 0,
        "num_retries": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": {"thinking": {"type": "enabled", "clear_thinking": False}},
    }
    assert chunks[0].message.content_blocks == [
        {"type": "reasoning", "reasoning": "private"}
    ]
    assert chunks[1].text == "visible"
    assert chunks[2].message.usage_metadata == {
        "input_tokens": 7,
        "output_tokens": 5,
        "total_tokens": 12,
    }
    assert chunks[2].message.response_metadata == {}


async def test_zai_adapter_exhausts_exact_attempt_count_without_hidden_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    request_retry_counts: list[int] = []

    async def failing_acompletion(**payload: Any):
        request_retry_counts.append(payload["max_retries"])
        raise _timeout()

    monkeypatch.setattr(zai_chat_model_module, "acompletion", failing_acompletion)
    model = ZaiChatModel(
        model="glm-5.1",
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=1200,
        retries_after_initial=RETRIES_AFTER_INITIAL,
    )

    with pytest.raises(Timeout):
        async for _ in model._astream([HumanMessage(content="question")]):
            pass

    assert request_retry_counts == [0] * (RETRIES_AFTER_INITIAL + 1)


def test_zai_non_streaming_response_parses_reasoning_and_tool_calls() -> None:
    message = SimpleNamespace(
        content="visible",
        reasoning_content="private",
        tool_calls=[
            SimpleNamespace(
                id="call-read",
                function=SimpleNamespace(
                    name="read_source",
                    arguments='{"source": "project", "reference": "paper.pdf"}',
                ),
            )
        ],
    )

    parsed = zai_chat_model_module._message_from_zai_response(message)
    before = deepcopy(parsed.model_dump(mode="python"))

    assert parsed.content == [
        {"type": "reasoning", "reasoning": "private"},
        {"type": "text", "text": "visible"},
    ]
    assert parsed.additional_kwargs == {"reasoning_content": "private"}
    assert parsed.tool_calls == [
        {
            "name": "read_source",
            "args": {"source": "project", "reference": "paper.pdf"},
            "id": "call-read",
            "type": "tool_call",
        }
    ]
    assert messages_to_zai_payload([parsed]) == [
        {
            "role": "assistant",
            "content": "visible",
            "reasoning_content": "private",
            "tool_calls": [
                {
                    "id": "call-read",
                    "type": "function",
                    "function": {
                        "name": "read_source",
                        "arguments": '{"source":"project","reference":"paper.pdf"}',
                    },
                }
            ],
        }
    ]
    assert parsed.model_dump(mode="python") == before


def test_zai_streaming_chunk_parses_reasoning_text_and_tool_call_chunks() -> None:
    chunk = SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    reasoning_content="private",
                    content="visible",
                    tool_calls=[
                        SimpleNamespace(
                            id="call-read",
                            index=0,
                            function=SimpleNamespace(
                                name="read_source",
                                arguments='{"reference"',
                            ),
                        )
                    ],
                )
            )
        ]
    )

    chunks = zai_chat_model_module._generation_chunks_from_zai_chunk(chunk)

    assert len(chunks) == 3
    assert chunks[0].message.content_blocks == [
        {"type": "reasoning", "reasoning": "private"}
    ]
    assert chunks[1].text == "visible"
    assert chunks[1].message.content_blocks == [{"type": "text", "text": "visible"}]
    assert chunks[2].message.tool_call_chunks == [
        {
            "name": "read_source",
            "args": '{"reference"',
            "id": "call-read",
            "index": 0,
            "type": "tool_call_chunk",
        }
    ]
