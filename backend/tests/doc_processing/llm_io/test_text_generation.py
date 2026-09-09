from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
from langchain_core.messages import AIMessage
import litellm
from openai import APITimeoutError, BadRequestError, RateLimitError
import pytest

from doc_processing.llm_io.telemetry import LlmUsageTelemetry
from doc_processing.llm_io.client_config import build_client_config
from doc_processing.llm_io.text_generation import (
    TextGenerationResponseError,
    TextGenerationResult,
    _chat_completion_result,
    _responses_message_result,
    generate_text,
)
from doc_processing.llm_io.protocol_correction import (
    ProtocolMismatch,
    ProviderProtocolMismatchError,
)


def _statement_json() -> str:
    return json.dumps(
        [
            {
                "type": "Theorem",
                "author_label": None,
                "system_number": None,
                "inferred": False,
                "statement": "A protocol-neutral result.",
                "proof": None,
                "equations": [],
                "references": [],
            }
        ]
    )


def _responses_envelope(text: str) -> dict[str, object]:
    reasoning = {
        "id": "rs_test",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "brief summary"}],
    }
    tool = {
        "id": "fc_test",
        "type": "function_call",
        "call_id": "call_test",
        "name": "ignored_extraction_tool",
        "arguments": "{}",
        "status": "completed",
    }
    message = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [
            {
                "type": "output_text",
                "text": text,
                "annotations": [],
                "logprobs": [],
            }
        ],
    }
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "muse-spark-1.2-contributor-free",
        "output": [reasoning, tool, message],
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
            "input_tokens": 8,
            "output_tokens": 5,
            "total_tokens": 13,
            "input_tokens_details": {"cached_tokens": 2},
            "output_tokens_details": {"reasoning_tokens": 1},
        },
        "user": None,
        "metadata": {},
    }


class _UsageObserver:
    operation = "statement_extraction"

    def __init__(self) -> None:
        self.records: list[LlmUsageTelemetry] = []

    async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
        self.records.append(telemetry)


def _responses_required_error() -> BadRequestError:
    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    return BadRequestError(
        "wrong endpoint",
        response=httpx.Response(400, request=request),
        body={
            "type": "invalid_request_error",
            "param": "model",
            "message": (
                "This model is only supported in /v1/responses, not "
                "/v1/chat/completions."
            ),
        },
    )


async def test_chat_protocol_mismatch_runs_one_independent_alternate_leg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_error = _responses_required_error()
    mismatch = ProtocolMismatch("chat_completions", "responses")
    response_calls = 0

    async def fake_chat(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise ProviderProtocolMismatchError(
            mismatch,
            provider_error=provider_error,
        )

    async def fake_responses(*_args: Any, **_kwargs: Any) -> TextGenerationResult:
        nonlocal response_calls
        response_calls += 1
        return TextGenerationResult(
            text=_statement_json(),
            model="test-model",
            usage={},
            finish_reason="completed",
            reasoning=[],
            api_protocol="responses",
        )

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation.send_llm_request", fake_chat
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._send_responses_request",
        fake_responses,
    )

    client = build_client_config(api_key="key", api_protocol="chat_completions")
    result = await generate_text(
        client,
        "content",
        "system",
        "test-model",
    )

    assert result.api_protocol == "responses"
    assert response_calls == 1
    assert client.api_protocol == "responses"


async def test_later_generation_reuses_protocol_but_fresh_client_starts_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_error = _responses_required_error()
    mismatch = ProtocolMismatch("chat_completions", "responses")
    chat_calls = 0
    response_calls = 0

    async def fake_chat(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal chat_calls
        chat_calls += 1
        raise ProviderProtocolMismatchError(
            mismatch,
            provider_error=provider_error,
        )

    async def fake_responses(*_args: Any, **_kwargs: Any) -> TextGenerationResult:
        nonlocal response_calls
        response_calls += 1
        return TextGenerationResult(
            text=_statement_json(),
            model="test-model",
            usage={},
            finish_reason="completed",
            reasoning=[],
            api_protocol="responses",
        )

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation.send_llm_request", fake_chat
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._send_responses_request",
        fake_responses,
    )
    client = build_client_config(api_key="key", api_protocol="chat_completions")
    first = await generate_text(client, "first", "system", "test-model")
    second = await generate_text(client, "second", "system", "test-model")
    fresh = await generate_text(
        build_client_config(api_key="key", api_protocol="chat_completions"),
        "fresh run",
        "system",
        "test-model",
    )

    assert (
        first.api_protocol == second.api_protocol == fresh.api_protocol == "responses"
    )
    assert chat_calls == 2
    assert response_calls == 3


async def test_second_protocol_mismatch_surfaces_without_third_leg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_error = _responses_required_error()
    alternate_error = RuntimeError("alternate endpoint also rejected the model")
    chat_calls = 0
    response_calls = 0

    async def reject_chat(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal chat_calls
        chat_calls += 1
        raise ProviderProtocolMismatchError(
            ProtocolMismatch("chat_completions", "responses"),
            provider_error=initial_error,
        )

    async def reject_responses(*_args: Any, **_kwargs: Any) -> TextGenerationResult:
        nonlocal response_calls
        response_calls += 1
        raise ProviderProtocolMismatchError(
            ProtocolMismatch("responses", "chat_completions"),
            provider_error=alternate_error,
        )

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation.send_llm_request", reject_chat
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._send_responses_request",
        reject_responses,
    )

    with pytest.raises(RuntimeError, match="alternate endpoint"):
        await generate_text(
            build_client_config(api_key="key", api_protocol="chat_completions"),
            "content",
            "system",
            "test-model",
        )

    assert chat_calls == 1
    assert response_calls == 1


async def test_protocol_alternate_cancellation_propagates_without_mutating_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_error = _responses_required_error()
    mismatch = ProtocolMismatch("chat_completions", "responses")

    async def fake_chat(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise ProviderProtocolMismatchError(
            mismatch,
            provider_error=provider_error,
        )

    async def fake_responses(*_args: Any, **_kwargs: Any) -> TextGenerationResult:
        raise asyncio.CancelledError

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation.send_llm_request", fake_chat
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._send_responses_request",
        fake_responses,
    )

    client = build_client_config(api_key="key", api_protocol="chat_completions")
    with pytest.raises(asyncio.CancelledError):
        await generate_text(
            client,
            "content",
            "system",
            "test-model",
        )
    assert client.api_protocol == "chat_completions"


async def test_opencode_muse_responses_generation_uses_sdk_retries_only_on_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) <= 2:
            return httpx.Response(
                500,
                headers={"retry-after": "0"},
                json={
                    "error": {
                        "message": "temporary provider failure",
                        "type": "server_error",
                        "code": "server_error",
                    }
                },
            )
        return httpx.Response(200, json=_responses_envelope(_statement_json()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        from langchain_openai import ChatOpenAI as RealChatOpenAI

        monkeypatch.setattr(
            "doc_processing.llm_io.text_generation.ChatOpenAI",
            lambda **kwargs: RealChatOpenAI(
                **kwargs,
                http_async_client=http_client,
            ),
        )
        observer = _UsageObserver()
        result = await generate_text(
            build_client_config(
                api_key="test-key",
                base_url="https://custom-gateway.example/api/v1",
                custom_llm_provider="custom_openai",
                adapter_family="openai_compatible",
                api_protocol="responses",
                timeout=17,
                retries_after_initial=2,
            ),
            "source markdown",
            "extract statements",
            "muse-spark-1.2-contributor-free",
            llm_call_id="llm_muse_responses",
            usage_observer=observer,
        )

    assert result.text == _statement_json()
    assert result.model == "muse-spark-1.2-contributor-free"
    assert result.usage["total_tokens"] == 13
    assert result.reasoning == [{"type": "reasoning", "text": "brief summary"}]
    assert [str(request.url) for request in requests] == [
        "https://custom-gateway.example/api/v1/responses",
        "https://custom-gateway.example/api/v1/responses",
        "https://custom-gateway.example/api/v1/responses",
    ]
    assert all("/chat/completions" not in request.url.path for request in requests)
    assert len(observer.records) == 1
    assert observer.records[0].success is True
    assert observer.records[0].metrics.cached_input_tokens == 2
    assert observer.records[0].metrics.reasoning_tokens == 1


async def test_chat_generation_never_constructs_responses_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def fake_send(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "model": "chat-model",
            "choices": [
                {
                    "message": {"content": _statement_json()},
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation.send_llm_request", fake_send
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._create_responses_model",
        lambda *_args: pytest.fail("Chat route constructed a Responses adapter"),
    )

    result = await generate_text(
        build_client_config(api_key="key", api_protocol="chat_completions"),
        "content",
        "system",
        "chat-model",
    )

    assert calls == 1
    assert result.text == _statement_json()


async def test_opencode_chat_generation_posts_only_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chat_test",
                "object": "chat.completion",
                "created": 0,
                "model": "zen-chat-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": _statement_json(),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 5,
                    "total_tokens": 13,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(litellm, "aclient_session", client)
        result = await generate_text(
            build_client_config(
                api_key="test-key",
                base_url="https://custom-gateway.example/api/v1",
                custom_llm_provider="custom_openai",
                adapter_family="openai_compatible",
                api_protocol="chat_completions",
            ),
            "source markdown",
            "extract statements",
            "zen-chat-model",
        )

    assert result.text == _statement_json()
    assert [str(request.url) for request in requests] == [
        "https://custom-gateway.example/api/v1/chat/completions"
    ]
    assert all("/responses" not in request.url.path for request in requests)


def test_chat_null_content_is_contextual() -> None:
    with pytest.raises(TextGenerationResponseError, match="no message content"):
        _chat_completion_result(
            {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}
        )


def test_chat_refusal_is_contextual() -> None:
    with pytest.raises(TextGenerationResponseError, match="refused"):
        _chat_completion_result(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "refusal": "cannot comply",
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        )


@pytest.mark.parametrize(
    ("content", "metadata", "message"),
    [
        pytest.param(
            [{"type": "refusal", "refusal": "cannot comply"}],
            {"status": "completed"},
            "refused",
            id="refusal",
        ),
        pytest.param(
            [{"type": "mystery_output", "value": "unsafe"}],
            {"status": "completed"},
            "unsupported output item type",
            id="unknown-output-item",
        ),
        pytest.param(
            [{"type": "text", "text": ""}],
            {"status": "incomplete"},
            "incomplete without nonempty text",
            id="incomplete-without-text",
        ),
    ],
)
def test_responses_content_failures_are_contextual(
    content: list[dict[str, object]],
    metadata: dict[str, object],
    message: str,
) -> None:
    response = AIMessage(content=content, response_metadata=metadata)

    with pytest.raises(TextGenerationResponseError, match=message):
        _responses_message_result(response, requested_model="test-model")


@pytest.mark.parametrize(
    ("content", "metadata", "message"),
    [
        pytest.param(
            [{"type": "refusal", "refusal": "cannot comply"}],
            {"status": "completed", "model_name": "gpt-4o-mini"},
            "refused",
            id="refusal",
        ),
        pytest.param(
            [{"type": "text", "text": ""}],
            {"status": "completed", "model_name": "gpt-4o-mini"},
            "without nonempty text",
            id="empty",
        ),
        pytest.param(
            [{"type": "text", "text": ""}],
            {"status": "incomplete", "model_name": "gpt-4o-mini"},
            "incomplete without nonempty text",
            id="incomplete",
        ),
        pytest.param(
            [{"type": "mystery_output", "value": "unsafe"}],
            {"status": "completed", "model_name": "gpt-4o-mini"},
            "unsupported output item type",
            id="unsupported-output-item",
        ),
    ],
)
async def test_responses_rejected_ai_message_records_one_success_with_usage(
    monkeypatch: pytest.MonkeyPatch,
    content: list[dict[str, object]],
    metadata: dict[str, object],
    message: str,
) -> None:
    provider_message = AIMessage(
        content=content,
        response_metadata=metadata,
        usage_metadata={
            "input_tokens": 8,
            "output_tokens": 5,
            "total_tokens": 13,
            "input_token_details": {"cache_read": 2},
            "output_token_details": {"reasoning": 1},
        },
    )

    class _Model:
        async def ainvoke(self, _messages):
            return provider_message

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._create_responses_model",
        lambda *_args: _Model(),
    )
    observer = _UsageObserver()

    with pytest.raises(TextGenerationResponseError, match=message):
        await generate_text(
            build_client_config(
                api_key="key",
                base_url="https://responses.example/v1",
                adapter_family="openai_compatible",
                api_protocol="responses",
            ),
            "content",
            "system",
            "gpt-4o-mini",
            usage_observer=observer,
        )

    assert len(observer.records) == 1
    record = observer.records[0]
    assert record.success is True
    assert record.error_type is None
    assert record.metrics.input_tokens == 8
    assert record.metrics.cached_input_tokens == 2
    assert record.metrics.output_tokens == 5
    assert record.metrics.reasoning_tokens == 1
    assert record.metrics.total_tokens == 13


async def test_responses_unsupported_sdk_result_records_one_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Model:
        async def ainvoke(self, _messages):
            return object()

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._create_responses_model",
        lambda *_args: _Model(),
    )
    observer = _UsageObserver()

    with pytest.raises(TypeError, match="unsupported message object"):
        await generate_text(
            build_client_config(
                api_key="key",
                base_url="https://responses.example/v1",
                adapter_family="openai_compatible",
                api_protocol="responses",
            ),
            "content",
            "system",
            "test-model",
            usage_observer=observer,
        )

    assert len(observer.records) == 1
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "TypeError"


async def test_responses_terminal_transport_error_records_one_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("POST", "https://responses.example/v1/responses")
    provider_error = APITimeoutError(request)

    class _Model:
        async def ainvoke(self, _messages):
            raise provider_error

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._create_responses_model",
        lambda *_args: _Model(),
    )
    observer = _UsageObserver()

    with pytest.raises(APITimeoutError):
        await generate_text(
            build_client_config(
                api_key="key",
                base_url="https://responses.example/v1",
                adapter_family="openai_compatible",
                api_protocol="responses",
            ),
            "content",
            "system",
            "test-model",
            usage_observer=observer,
        )

    assert len(observer.records) == 1
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "APITimeoutError"


@pytest.mark.parametrize("error_kind", ["rate_limit", "timeout"])
async def test_responses_transient_failure_has_no_application_retry_or_switch(
    monkeypatch: pytest.MonkeyPatch,
    error_kind: str,
) -> None:
    attempts = 0
    request = httpx.Request("POST", "https://responses.example/v1/responses")
    retryable_error: Exception
    if error_kind == "rate_limit":
        retryable_error = RateLimitError(
            "retry",
            response=httpx.Response(429, request=request),
            body=None,
        )
    else:
        retryable_error = APITimeoutError(request)

    class _Model:
        async def ainvoke(self, _messages):
            nonlocal attempts
            attempts += 1
            raise retryable_error

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._create_responses_model",
        lambda *_args: _Model(),
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation.send_llm_request",
        lambda *_args, **_kwargs: pytest.fail("Responses retried through Chat"),
    )
    observer = _UsageObserver()
    with pytest.raises(type(retryable_error)):
        await generate_text(
            build_client_config(
                api_key="key",
                base_url="https://responses.example/v1",
                adapter_family="openai_compatible",
                api_protocol="responses",
            ),
            "content",
            "system",
            "gpt-4o-mini",
            usage_observer=observer,
        )

    assert attempts == 1
    assert len(observer.records) == 1
    assert observer.records[0].success is False
