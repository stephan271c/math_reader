from __future__ import annotations

import asyncio
from collections.abc import Mapping
from decimal import Decimal
import logging
from typing import Any

import httpx
import litellm
from litellm import ModelResponse
from litellm.llms.anthropic.chat import handler as anthropic_handler
from litellm.llms.custom_httpx import llm_http_handler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
import pytest

from doc_processing.llm_io.telemetry import LlmUsageTelemetry
from doc_processing.llm_io.client_config import build_client_config
from doc_processing.llm_io.litellm_client import (
    LlmUsageObserverContractError,
    send_llm_request,
)
from doc_processing.llm_io.litellm_retry import litellm_retry_options

RETRIES_AFTER_INITIAL = 2


class _UsageObserver:
    operation = "statement_extraction"

    def __init__(self) -> None:
        self.records: list[LlmUsageTelemetry] = []

    async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
        self.records.append(telemetry)


def _installed_model_response() -> ModelResponse:
    return ModelResponse(
        id="network-free-contract",
        model="provider/model",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "contract response"},
                "finish_reason": "stop",
            }
        ],
        usage={
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
        },
    )


async def test_installed_litellm_response_shape_crosses_the_adapter_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_acompletion(**_kwargs: Any) -> ModelResponse:
        return _installed_model_response()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    completion = await send_llm_request(
        build_client_config(api_key="key"),
        "content",
        "system",
        "provider/model",
    )

    assert completion["id"] == "network-free-contract"
    assert completion["choices"][0]["message"]["content"] == "contract response"
    assert completion["usage"]["total_tokens"] == 5


@pytest.mark.parametrize(
    ("provider", "expected"),
    (
        pytest.param("openai", {"max_retries": 2}, id="openai-sdk"),
        pytest.param("custom_openai", {"max_retries": 2}, id="custom-openai-sdk"),
        pytest.param("zai", {"max_retries": 2}, id="zai-sdk"),
        pytest.param("together_ai", {"max_retries": 2}, id="together-sdk"),
        pytest.param("cerebras", {"max_retries": 2}, id="cerebras-sdk"),
        pytest.param(
            "deepseek",
            {"max_retries": 0, "num_retries": 2},
            id="deepseek-wrapper",
        ),
        pytest.param(
            "openrouter",
            {"max_retries": 0, "num_retries": 2},
            id="openrouter-wrapper",
        ),
        pytest.param(
            "anthropic",
            {"max_retries": 0, "num_retries": 2},
            id="anthropic-wrapper",
        ),
    ),
)
async def test_send_llm_request_pins_one_library_retry_authority(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    expected: dict[str, int],
) -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> ModelResponse:
        captured.update(kwargs)
        return _installed_model_response()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    await send_llm_request(
        build_client_config(
            api_key="key",
            custom_llm_provider=provider,
            retries_after_initial=RETRIES_AFTER_INITIAL,
        ),
        "content",
        "system",
        "provider/model",
    )

    assert {
        key: captured[key] for key in ("max_retries", "num_retries") if key in captured
    } == expected
    assert "retry_policy" not in captured


@pytest.mark.parametrize("provider", ["openai", "deepseek", "anthropic"])
def test_streaming_disables_both_litellm_retry_layers(provider: str) -> None:
    assert litellm_retry_options(
        custom_llm_provider=provider,
        retries_after_initial=RETRIES_AFTER_INITIAL,
        streaming=True,
    ) == {"max_retries": 0, "num_retries": 0}


@pytest.mark.parametrize(
    ("provider", "expected"),
    (
        pytest.param("custom_openai", {"max_retries": 0}, id="sdk"),
        pytest.param(
            "openrouter",
            {"max_retries": 0, "num_retries": 0},
            id="wrapper",
        ),
    ),
)
def test_zero_configures_one_initial_attempt_at_the_owning_layer(
    provider: str,
    expected: dict[str, int],
) -> None:
    assert (
        litellm_retry_options(
            custom_llm_provider=provider,
            retries_after_initial=0,
            streaming=False,
        )
        == expected
    )


@pytest.mark.parametrize("provider", ["openai_like", "novita"])
def test_retry_mapping_rejects_unadmitted_provider_identifiers(provider: str) -> None:
    with pytest.raises(ValueError, match="Unsupported LiteLLM retry provider"):
        litellm_retry_options(
            custom_llm_provider=provider,
            retries_after_initial=2,
            streaming=False,
        )


async def test_litellm_transport_observes_exact_library_retry_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) <= RETRIES_AFTER_INITIAL:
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
        return httpx.Response(
            200,
            json={
                "id": "chat_retry_contract",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(litellm, "aclient_session", client)
        completion = await send_llm_request(
            build_client_config(
                api_key="test-key",
                base_url="https://provider.example/v1",
                custom_llm_provider="custom_openai",
                retries_after_initial=RETRIES_AFTER_INITIAL,
            ),
            "content",
            "system",
            "test-model",
        )

    assert completion["choices"][0]["message"]["content"] == "done"
    assert len(requests) == RETRIES_AFTER_INITIAL + 1


_OPENAI_SUCCESS = {
    "id": "chat_retry_contract",
    "object": "chat.completion",
    "created": 0,
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "done"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_ANTHROPIC_SUCCESS = {
    "id": "msg_retry_contract",
    "type": "message",
    "role": "assistant",
    "model": "claude-test",
    "content": [{"type": "text", "text": "done"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@pytest.mark.parametrize(
    ("provider", "model", "success_body", "getter_module"),
    (
        pytest.param(
            "deepseek",
            "deepseek-chat",
            _OPENAI_SUCCESS,
            llm_http_handler,
            id="deepseek-custom-http",
        ),
        pytest.param(
            "openrouter",
            "provider/model",
            _OPENAI_SUCCESS,
            llm_http_handler,
            id="openrouter-custom-http",
        ),
        pytest.param(
            "anthropic",
            "claude-test",
            _ANTHROPIC_SUCCESS,
            anthropic_handler,
            id="anthropic-custom-http",
        ),
    ),
)
async def test_custom_http_provider_observes_exact_wrapper_retry_count(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    success_body: Mapping[str, Any],
    getter_module: Any,
) -> None:
    requests: list[httpx.Request] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) <= RETRIES_AFTER_INITIAL:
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
        return httpx.Response(200, json=success_body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        handler = AsyncHTTPHandler()
        await handler.close()
        handler.client = http_client
        monkeypatch.setattr(
            getter_module,
            "get_async_httpx_client",
            lambda **_kwargs: handler,
        )

        completion = await send_llm_request(
            build_client_config(
                api_key="test-key",
                base_url="https://provider.example/v1",
                custom_llm_provider=provider,
                retries_after_initial=RETRIES_AFTER_INITIAL,
            ),
            "content",
            "system",
            model,
        )

    assert completion["choices"][0]["message"]["content"] == "done"
    assert len(requests) == RETRIES_AFTER_INITIAL + 1


async def test_custom_http_provider_retries_connection_failures_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) <= RETRIES_AFTER_INITIAL:
            raise httpx.ConnectError("temporary connection failure", request=request)
        return httpx.Response(200, json=_OPENAI_SUCCESS)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        handler = AsyncHTTPHandler()
        await handler.close()
        handler.client = http_client
        monkeypatch.setattr(
            llm_http_handler,
            "get_async_httpx_client",
            lambda **_kwargs: handler,
        )

        completion = await send_llm_request(
            build_client_config(
                api_key="test-key",
                base_url="https://provider.example/v1",
                custom_llm_provider="deepseek",
                retries_after_initial=RETRIES_AFTER_INITIAL,
            ),
            "content",
            "system",
            "deepseek-chat",
        )

    assert completion["choices"][0]["message"]["content"] == "done"
    assert len(requests) == RETRIES_AFTER_INITIAL + 1


@pytest.mark.parametrize("api_key", [None, ""])
def test_build_client_config_requires_api_key(api_key: str | None) -> None:
    with pytest.raises(
        ValueError,
        match="An API key must be dynamically provided from the frontend configuration.",
    ):
        build_client_config(api_key=api_key)


def test_build_client_config_does_not_hardcode_thinking_for_non_zai_provider() -> None:
    client = build_client_config(
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        custom_llm_provider="openrouter",
    )

    assert client.extra_body is None
    assert client.model_kwargs is None


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_model_kwargs"),
    [
        ("none", {"reasoning_effort": "none", "drop_params": True}),
        ("high", {"reasoning_effort": "high", "drop_params": True}),
        ("default", {"thinking": {"type": "enabled"}, "drop_params": True}),
    ],
)
def test_build_client_config_maps_non_zai_reasoning_to_litellm_params(
    reasoning_effort: str,
    expected_model_kwargs: dict[str, Any],
) -> None:
    client = build_client_config(
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        custom_llm_provider="openrouter",
        reasoning_effort=reasoning_effort,
    )

    assert client.extra_body is None
    assert client.model_kwargs == expected_model_kwargs


def test_build_client_config_rejects_unsupported_reasoning_effort() -> None:
    with pytest.raises(
        ValueError,
        match="Unsupported reasoning effort: 'extreme'",
    ):
        build_client_config(api_key="key", reasoning_effort="extreme")


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_body"),
    [
        (None, {"thinking": {"type": "enabled", "clear_thinking": False}}),
        ("default", {"thinking": {"type": "enabled", "clear_thinking": False}}),
        (
            "high",
            {
                "thinking": {"type": "enabled", "clear_thinking": False},
                "reasoning_effort": "high",
            },
        ),
        (
            "max",
            {
                "thinking": {"type": "enabled", "clear_thinking": False},
                "reasoning_effort": "max",
            },
        ),
        ("none", {"thinking": {"type": "disabled"}}),
    ],
)
def test_build_client_config_maps_zai_reasoning_to_thinking(
    reasoning_effort: str | None,
    expected_body: dict[str, Any],
) -> None:
    client = build_client_config(
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        custom_llm_provider="zai",
        reasoning_effort=reasoning_effort,
    )

    assert client.extra_body == expected_body
    assert client.model_kwargs is None


@pytest.mark.parametrize("custom_llm_provider", ["openai", "custom_openai"])
def test_build_client_config_routes_zai_base_url_to_thinking_payload_for_openai_compatible_provider(
    custom_llm_provider: str,
) -> None:
    client = build_client_config(
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        custom_llm_provider=custom_llm_provider,
        reasoning_effort="none",
    )

    assert client.extra_body == {"thinking": {"type": "disabled"}}
    assert client.model_kwargs is None


async def test_send_llm_request_forwards_reasoning_params_without_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any):
        captured.update(kwargs)

        class _Completion:
            def model_dump(self) -> dict[str, Any]:
                return {"choices": []}

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    client = build_client_config(
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        custom_llm_provider="openrouter",
        reasoning_effort="medium",
    )

    await send_llm_request(client, "content", "system", "model")

    assert captured["reasoning_effort"] == "medium"
    assert captured["drop_params"] is True
    assert captured["extra_body"] is None


@pytest.mark.parametrize(
    ("client_kwargs", "model"),
    [
        pytest.param(
            {
                "base_url": "https://openrouter.ai/api/v1",
                "custom_llm_provider": "openrouter",
            },
            "model",
            id="openrouter-provider",
        ),
        pytest.param(
            {
                "base_url": "https://openrouter.ai/api/v1",
                "custom_llm_provider": "openai",
            },
            "google/gemma",
            id="openrouter-base-url-openai-provider",
        ),
    ],
)
async def test_send_llm_request_preserves_text_messages_for_openai_compatible_providers(
    monkeypatch: pytest.MonkeyPatch,
    client_kwargs: dict[str, str],
    model: str,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any):
        captured.update(kwargs)

        class _Completion:
            def model_dump(self) -> dict[str, Any]:
                return {"choices": []}

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    client = build_client_config(api_key="key", **client_kwargs)

    await send_llm_request(client, "content", "system", model)

    assert captured["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "content"},
    ]


async def test_send_llm_request_records_success_usage_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        class _Completion:
            def model_dump(self) -> dict[str, Any]:
                return {
                    "id": "completion-id",
                    "model": "provider/model",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "do not persist"},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 4},
                        "completion_tokens": 6,
                        "completion_tokens_details": {"reasoning_tokens": 2},
                        "total_tokens": 16,
                    },
                    "_hidden_params": {"response_cost": 0.0012},
                }

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    client = build_client_config(
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        custom_llm_provider="openrouter",
    )
    await send_llm_request(
        client,
        "content",
        "system",
        "provider/model",
        llm_call_id="llm_test_chunk_001",
        usage_observer=observer,
    )

    assert len(observer.records) == 1
    record = observer.records[0]
    assert record.operation == "statement_extraction"
    assert record.llm_call_id == "llm_test_chunk_001"
    assert record.success is True
    assert record.metrics.input_tokens == 10
    assert record.metrics.cached_input_tokens == 4
    assert record.metrics.output_tokens == 6
    assert record.metrics.reasoning_tokens == 2
    assert record.metrics.total_tokens == 16
    assert record.metrics.cost == Decimal("0.0012")


async def test_send_llm_request_records_nullable_cost_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        class _Completion:
            def model_dump(self) -> dict[str, Any]:
                return {"choices": [], "usage": None}

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    client = build_client_config(api_key="key", base_url="https://example.test")
    await send_llm_request(
        client,
        "content",
        "system",
        "model",
        usage_observer=observer,
    )

    assert observer.records[0].metrics.input_tokens is None
    assert observer.records[0].metrics.cost is None


async def test_send_llm_request_returns_completion_without_usage_observer_for_partial_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_dump = {"choices": [], "usage": {"prompt_tokens": 1}}

    async def fake_acompletion(**kwargs: Any):
        class _Completion:
            def model_dump(self) -> dict[str, Any]:
                return completion_dump

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    client = build_client_config(api_key="key", base_url="https://example.test")
    completion = await send_llm_request(client, "content", "system", "model")

    assert completion == completion_dump


@pytest.mark.parametrize(
    "completion_dump",
    (
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 3,
                "total_tokens": 2,
            },
        },
        {
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "_hidden_params": {"response_cost": -0.5},
        },
        {
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "_hidden_params": {"response_cost": float("inf")},
        },
        {
            "choices": [],
            "usage": {
                "prompt_tokens": "invalid",
                "completion_tokens": 3,
                "total_tokens": 3,
            },
        },
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 1.5,
                "completion_tokens": 3,
                "total_tokens": 4,
            },
        },
        {
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "_hidden_params": {"response_cost": "invalid"},
        },
    ),
)
async def test_send_llm_request_returns_success_when_accounting_metadata_is_invalid(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    completion_dump: dict[str, Any],
) -> None:
    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        return completion_dump

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    caplog.set_level(logging.WARNING, logger="doc_processing.llm_io.litellm_client")

    result = await send_llm_request(
        build_client_config(api_key="key", base_url="https://example.test"),
        "content",
        "system",
        "model",
        usage_observer=observer,
    )

    assert result == completion_dump
    assert observer.records == []
    warnings = [
        record
        for record in caplog.records
        if record.message == "Failed to record LiteLLM usage accounting."
    ]
    assert len(warnings) == 1
    assert warnings[0].exc_info is None


async def test_send_llm_request_returns_success_when_usage_observer_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _BrokenUsageObserver:
        operation = "statement_extraction"

        async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
            del telemetry
            raise RuntimeError("observer-secret")

    completion_dump = {"choices": [], "usage": {"prompt_tokens": 1}}

    async def fake_acompletion(**kwargs: Any):
        return completion_dump

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    caplog.set_level(logging.WARNING, logger="doc_processing.llm_io.litellm_client")

    result = await send_llm_request(
        build_client_config(api_key="key", base_url="https://example.test"),
        "content",
        "system",
        "model",
        usage_observer=_BrokenUsageObserver(),
    )

    assert result == completion_dump
    assert (
        sum(
            record.message == "Failed to record LiteLLM usage accounting."
            for record in caplog.records
        )
        == 1
    )
    assert "observer-secret" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


async def test_send_llm_request_does_not_swallow_accounting_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _CancelledUsageObserver:
        operation = "statement_extraction"

        async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
            del telemetry
            raise asyncio.CancelledError

    async def fake_acompletion(**kwargs: Any):
        return {"choices": [], "usage": {"prompt_tokens": 1}}

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    with pytest.raises(asyncio.CancelledError):
        await send_llm_request(
            build_client_config(api_key="key", base_url="https://example.test"),
            "content",
            "system",
            "model",
            usage_observer=_CancelledUsageObserver(),
        )


async def test_sync_usage_observer_is_rejected_without_retrying_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SyncUsageObserver:
        operation = "statement_extraction"

        def __init__(self) -> None:
            self.records: list[LlmUsageTelemetry] = []

        def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
            self.records.append(telemetry)
            return None

    calls = 0
    observer = _SyncUsageObserver()

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1

        class _Completion:
            def model_dump(self) -> dict[str, Any]:
                return {"choices": [], "usage": {"prompt_tokens": 1}}

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    client = build_client_config(api_key="key", base_url="https://example.test")
    with pytest.raises(LlmUsageObserverContractError, match="async"):
        await send_llm_request(
            client,
            "content",
            "system",
            "model",
            usage_observer=observer,
        )

    assert calls == 0
    assert observer.records == []


async def test_send_llm_request_records_final_failure_without_changing_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        status_code = 500

    class _FakeRateLimitError(Exception):
        pass

    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        raise _FakeAPIConnectionError("provider failed")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    client = build_client_config(api_key="key", base_url="https://example.test")
    with pytest.raises(_FakeAPIConnectionError, match="provider failed"):
        await send_llm_request(
            client,
            "content",
            "system",
            "model",
            llm_call_id="llm_test_failure",
            usage_observer=observer,
        )

    assert len(observer.records) == 1
    assert observer.records[0].llm_call_id == "llm_test_failure"
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "_FakeAPIConnectionError"
    assert observer.records[0].metrics.cost is None


async def test_failure_accounting_does_not_replace_provider_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _ProviderError(Exception):
        pass

    class _OtherProviderError(Exception):
        pass

    class _BrokenUsageObserver:
        operation = "statement_extraction"

        async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
            del telemetry
            raise RuntimeError("observer failed")

    async def fake_acompletion(**kwargs: Any):
        raise _ProviderError("provider failed")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    caplog.set_level(logging.WARNING, logger="doc_processing.llm_io.litellm_client")

    with pytest.raises(_ProviderError, match="provider failed"):
        await send_llm_request(
            build_client_config(api_key="key", base_url="https://example.test"),
            "content",
            "system",
            "model",
            usage_observer=_BrokenUsageObserver(),
        )

    assert (
        sum(
            record.message == "Failed to record LiteLLM usage accounting."
            for record in caplog.records
        )
        == 1
    )


async def test_send_llm_request_does_not_retry_local_completion_conversion_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        return object()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    client = build_client_config(api_key="key", base_url="https://example.test")
    with pytest.raises(TypeError, match="dictionary model dump"):
        await send_llm_request(
            client,
            "content",
            "system",
            "model",
            llm_call_id="llm_bad_completion",
            usage_observer=observer,
        )

    assert calls == 1
    assert len(observer.records) == 1
    assert observer.records[0].llm_call_id == "llm_bad_completion"
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "TypeError"


async def test_send_llm_request_delegates_provider_failure_without_outer_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPIError(Exception):
        def __init__(self, message: str, status_code: int | None) -> None:
            super().__init__(message)
            self.status_code = status_code

    observer = _UsageObserver()
    calls = 0

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        raise _FakeAPIError("bad request", 400)

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    client = build_client_config(api_key="key", base_url="https://example.test")
    with pytest.raises(_FakeAPIError, match="bad request"):
        await send_llm_request(
            client, "content", "system", "model", usage_observer=observer
        )

    assert calls == 1
    assert len(observer.records) == 1
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "_FakeAPIError"


async def test_send_llm_request_records_unclassified_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _UnclassifiedProviderError(Exception):
        pass

    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        raise _UnclassifiedProviderError("unexpected provider failure")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )

    with pytest.raises(_UnclassifiedProviderError, match="unexpected provider failure"):
        await send_llm_request(
            build_client_config(api_key="key", base_url="https://example.test"),
            "content",
            "system",
            "model",
            llm_call_id="llm_unclassified_failure",
            usage_observer=observer,
        )

    assert len(observer.records) == 1
    assert observer.records[0].llm_call_id == "llm_unclassified_failure"
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "_UnclassifiedProviderError"
