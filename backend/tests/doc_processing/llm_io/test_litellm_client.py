from __future__ import annotations

import asyncio
from decimal import Decimal
import logging
from typing import Any

import httpx
from litellm import ModelResponse
from litellm.exceptions import APIConnectionError, APIError, RateLimitError
import pytest

from app.observability.contracts import LlmUsageTelemetry
from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.litellm_client import (
    LlmUsageObserverContractError,
    send_llm_request,
)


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
        lambda: (
            fake_acompletion,
            APIConnectionError,
            APIError,
            RateLimitError,
        ),
    )

    completion = await send_llm_request(
        get_client(api_key="key"),
        "content",
        "system",
        "provider/model",
    )

    assert completion["id"] == "network-free-contract"
    assert completion["choices"][0]["message"]["content"] == "contract response"
    assert completion["usage"]["total_tokens"] == 5


@pytest.mark.parametrize("error_kind", ["connection", "api", "rate-limit"])
async def test_installed_litellm_retryable_error_shapes_cross_the_adapter(
    monkeypatch: pytest.MonkeyPatch,
    error_kind: str,
) -> None:
    request = httpx.Request("POST", "https://example.invalid/completions")
    if error_kind == "connection":
        provider_error: Exception = APIConnectionError(
            message="offline contract",
            llm_provider="openai",
            model="provider/model",
            request=request,
        )
    elif error_kind == "api":
        provider_error = APIError(
            status_code=503,
            message="unavailable contract",
            llm_provider="openai",
            model="provider/model",
            request=request,
        )
    else:
        provider_error = RateLimitError(
            message="limited contract",
            llm_provider="openai",
            model="provider/model",
            response=httpx.Response(
                429,
                headers={"retry-after": "0"},
                request=request,
            ),
        )
    attempts = 0

    async def fake_acompletion(**_kwargs: Any) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise provider_error
        return _installed_model_response()

    async def fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            APIConnectionError,
            APIError,
            RateLimitError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 2)
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client.asyncio.sleep", fake_sleep
    )

    completion = await send_llm_request(
        get_client(api_key="key"),
        "content",
        "system",
        "provider/model",
    )

    assert attempts == 2
    assert completion["id"] == "network-free-contract"


@pytest.mark.parametrize("api_key", [None, ""])
def test_get_client_requires_api_key(api_key: str | None) -> None:
    with pytest.raises(
        ValueError,
        match="An API key must be dynamically provided from the frontend configuration.",
    ):
        get_client(api_key=api_key)


def test_get_client_does_not_hardcode_thinking_for_non_zai_provider() -> None:
    client = get_client(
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
def test_get_client_maps_non_zai_reasoning_to_litellm_params(
    reasoning_effort: str,
    expected_model_kwargs: dict[str, Any],
) -> None:
    client = get_client(
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        custom_llm_provider="openrouter",
        reasoning_effort=reasoning_effort,
    )

    assert client.extra_body is None
    assert client.model_kwargs == expected_model_kwargs


def test_get_client_rejects_unsupported_reasoning_effort() -> None:
    with pytest.raises(
        ValueError,
        match="Unsupported reasoning effort: 'extreme'",
    ):
        get_client(api_key="key", reasoning_effort="extreme")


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
def test_get_client_maps_zai_reasoning_to_thinking(
    reasoning_effort: str | None,
    expected_body: dict[str, Any],
) -> None:
    client = get_client(
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        custom_llm_provider="zai",
        reasoning_effort=reasoning_effort,
    )

    assert client.extra_body == expected_body
    assert client.model_kwargs is None


@pytest.mark.parametrize("custom_llm_provider", ["openai", "openai_like"])
def test_get_client_routes_zai_base_url_to_thinking_payload_for_openai_compatible_provider(
    custom_llm_provider: str,
) -> None:
    client = get_client(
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
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )
    client = get_client(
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
        pytest.param(
            {
                "base_url": "https://api.novita.ai/openai/v1",
                "custom_llm_provider": "novita",
            },
            "deepseek/deepseek_v3",
            id="novita-provider",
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
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )
    client = get_client(api_key="key", **client_kwargs)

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
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )

    client = get_client(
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
    assert not hasattr(record, "provider")
    assert not hasattr(record, "model")
    assert not hasattr(record, "cost_source")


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
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )

    client = get_client(api_key="key", base_url="https://example.test")
    await send_llm_request(
        client,
        "content",
        "system",
        "model",
        usage_observer=observer,
    )

    assert observer.records[0].metrics.input_tokens is None
    assert observer.records[0].metrics.cost is None
    assert not hasattr(observer.records[0], "cost_source")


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
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )

    client = get_client(api_key="key", base_url="https://example.test")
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
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
    )
    caplog.set_level(logging.WARNING, logger="doc_processing.llm_io.litellm_client")

    result = await send_llm_request(
        get_client(api_key="key", base_url="https://example.test"),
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
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
    )
    caplog.set_level(logging.WARNING, logger="doc_processing.llm_io.litellm_client")

    result = await send_llm_request(
        get_client(api_key="key", base_url="https://example.test"),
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
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
    )

    with pytest.raises(asyncio.CancelledError):
        await send_llm_request(
            get_client(api_key="key", base_url="https://example.test"),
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
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 3)

    client = get_client(api_key="key", base_url="https://example.test")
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
        lambda: (
            fake_acompletion,
            _FakeAPIConnectionError,
            _FakeAPIError,
            _FakeRateLimitError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 1)

    client = get_client(api_key="key", base_url="https://example.test")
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
    assert not hasattr(observer.records[0], "error_message")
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
        lambda: (
            fake_acompletion,
            _ProviderError,
            _OtherProviderError,
            _OtherProviderError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 1)
    caplog.set_level(logging.WARNING, logger="doc_processing.llm_io.litellm_client")

    with pytest.raises(_ProviderError, match="provider failed"):
        await send_llm_request(
            get_client(api_key="key", base_url="https://example.test"),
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
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        status_code = 500

    class _FakeRateLimitError(Exception):
        pass

    calls = 0
    sleeps: list[float] = []
    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        return object()

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            _FakeAPIConnectionError,
            _FakeAPIError,
            _FakeRateLimitError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 3)
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client.asyncio.sleep", fake_sleep
    )

    client = get_client(api_key="key", base_url="https://example.test")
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
    assert sleeps == []
    assert len(observer.records) == 1
    assert observer.records[0].llm_call_id == "llm_bad_completion"
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "TypeError"
    assert not hasattr(observer.records[0], "error_message")


@pytest.mark.parametrize(
    (
        "error_kind",
        "success_at_call",
        "max_retries",
        "expected_sleeps",
        "completion_payload",
        "use_observer",
    ),
    [
        pytest.param(
            "api-error-500",
            3,
            3,
            [0.5, 1.0],
            {"choices": [], "usage": {"prompt_tokens": 1}},
            False,
            id="api-error-500-two-retries",
        ),
        pytest.param(
            "rate-limit",
            2,
            2,
            [0.5],
            {"choices": [], "usage": {"prompt_tokens": 1}},
            True,
            id="rate-limit-one-retry",
        ),
        pytest.param(
            "connection-error",
            2,
            2,
            [0.5],
            {
                "id": "completion-after-retry",
                "choices": [],
                "usage": {"prompt_tokens": 1},
            },
            True,
            id="connection-error-one-retry",
        ),
    ],
)
async def test_send_llm_request_retries_retryable_provider_errors_until_success(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error_kind: str,
    success_at_call: int,
    max_retries: int,
    expected_sleeps: list[float],
    completion_payload: dict[str, Any],
    use_observer: bool,
) -> None:
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        def __init__(self, message: str, status_code: int | None) -> None:
            super().__init__(message)
            self.status_code = status_code

    class _FakeRateLimitError(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.response = type(
                "_Response",
                (),
                {"headers": {"retry-after": "provider-header-secret"}},
            )()

    calls = 0
    sleeps: list[float] = []
    observer = _UsageObserver() if use_observer else None

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        if calls >= success_at_call:
            return completion_payload
        if error_kind == "api-error-500":
            raise _FakeAPIError("provider-error-secret", 500)
        if error_kind == "rate-limit":
            raise _FakeRateLimitError("provider-error-secret")
        raise _FakeAPIConnectionError("provider-error-secret")

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            _FakeAPIConnectionError,
            _FakeAPIError,
            _FakeRateLimitError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", max_retries)
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.INITIAL_RETRY_DELAY", 0.5)
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client.asyncio.sleep", fake_sleep
    )
    caplog.set_level(logging.WARNING, logger="doc_processing.llm_io.litellm_client")

    client = get_client(api_key="key", base_url="https://example.test")
    completion = await send_llm_request(
        client,
        "content",
        "system",
        "model",
        usage_observer=observer,
    )

    assert completion == completion_payload
    assert calls == success_at_call
    assert sleeps == expected_sleeps
    assert "provider-error-secret" not in caplog.text
    assert "provider-header-secret" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    if observer is not None:
        assert len(observer.records) == 1
        assert observer.records[0].success is True
        assert observer.records[0].error_type is None


async def test_send_llm_request_does_not_retry_non_retryable_api_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        def __init__(self, message: str, status_code: int | None) -> None:
            super().__init__(message)
            self.status_code = status_code

    class _FakeRateLimitError(Exception):
        pass

    observer = _UsageObserver()
    calls = 0
    sleeps: list[float] = []

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        raise _FakeAPIError("bad request", 400)

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            _FakeAPIConnectionError,
            _FakeAPIError,
            _FakeRateLimitError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 3)
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client.asyncio.sleep", fake_sleep
    )

    client = get_client(api_key="key", base_url="https://example.test")
    with pytest.raises(_FakeAPIError, match="bad request"):
        await send_llm_request(
            client, "content", "system", "model", usage_observer=observer
        )

    assert calls == 1
    assert sleeps == []
    assert len(observer.records) == 1
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "_FakeAPIError"


async def test_send_llm_request_retries_unclassified_server_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        pass

    class _FakeRateLimitError(Exception):
        pass

    class _UnclassifiedServerError(Exception):
        status_code = 500

    calls = 0
    sleeps: list[float] = []
    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _UnclassifiedServerError("malformed provider response")
        return {"choices": [], "usage": {"prompt_tokens": 1}}

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            _FakeAPIConnectionError,
            _FakeAPIError,
            _FakeRateLimitError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 2)
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.INITIAL_RETRY_DELAY", 0.5)
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client.asyncio.sleep", fake_sleep
    )

    completion = await send_llm_request(
        get_client(api_key="key", base_url="https://example.test"),
        "content",
        "system",
        "model",
        usage_observer=observer,
    )

    assert completion == {"choices": [], "usage": {"prompt_tokens": 1}}
    assert calls == 2
    assert sleeps == [0.5]
    assert len(observer.records) == 1
    assert observer.records[0].success is True


async def test_send_llm_request_records_unclassified_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        pass

    class _FakeRateLimitError(Exception):
        pass

    class _UnclassifiedProviderError(Exception):
        pass

    observer = _UsageObserver()

    async def fake_acompletion(**kwargs: Any):
        raise _UnclassifiedProviderError("unexpected provider failure")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            _FakeAPIConnectionError,
            _FakeAPIError,
            _FakeRateLimitError,
        ),
    )

    with pytest.raises(_UnclassifiedProviderError, match="unexpected provider failure"):
        await send_llm_request(
            get_client(api_key="key", base_url="https://example.test"),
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
