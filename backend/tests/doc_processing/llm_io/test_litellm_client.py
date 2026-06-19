from __future__ import annotations

from decimal import Decimal
from typing import Any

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


def test_get_client_maps_non_zai_reasoning_effort_to_litellm_params() -> None:
    client = get_client(
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        custom_llm_provider="openrouter",
        reasoning_effort="high",
    )

    assert client.extra_body is None
    assert client.model_kwargs == {"reasoning_effort": "high", "drop_params": True}


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_thinking"),
    [
        (None, {"type": "enabled", "clear_thinking": False}),
        ("default", {"type": "enabled", "clear_thinking": False}),
        ("high", {"type": "enabled", "clear_thinking": False}),
        ("none", {"type": "disabled"}),
    ],
)
def test_get_client_maps_zai_reasoning_to_thinking(
    reasoning_effort: str | None,
    expected_thinking: dict[str, Any],
) -> None:
    client = get_client(
        api_key="key",
        base_url="https://api.z.ai/api/paas/v4/",
        custom_llm_provider="zai",
        reasoning_effort=reasoning_effort,
    )

    assert client.extra_body == {"thinking": expected_thinking}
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


async def test_send_llm_request_preserves_openrouter_text_messages(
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
    )

    await send_llm_request(client, "content", "system", "model")

    assert captured["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "content"},
    ]


async def test_send_llm_request_preserves_openrouter_base_url_text_messages(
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
        custom_llm_provider="openai",
    )

    await send_llm_request(client, "content", "system", "google/gemma")

    assert captured["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "content"},
    ]


async def test_send_llm_request_preserves_novita_text_messages(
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
        base_url="https://api.novita.ai/openai/v1",
        custom_llm_provider="novita",
    )

    await send_llm_request(client, "content", "system", "deepseek/deepseek_v3")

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
        observability_metadata={
            "chunk": {
                "chunk_id": "chunk_001",
                "chunk_index": 1,
                "chunk_total": 1,
                "chunk_char_count": 7,
                "source_offsets": {"start": 0, "end": 7},
            }
        },
        usage_observer=observer,
    )

    assert len(observer.records) == 1
    record = observer.records[0]
    assert record.operation == "statement_extraction"
    assert record.llm_call_id == "llm_test_chunk_001"
    assert record.success is True
    assert record.provider == "openrouter"
    assert record.model == "provider/model"
    assert record.input_tokens == 10
    assert record.cached_input_tokens == 4
    assert record.output_tokens == 6
    assert record.reasoning_tokens == 2
    assert record.total_tokens == 16
    assert record.cost_usd == Decimal("0.0012")
    assert record.cost_source == "litellm_response"
    assert record.raw_usage_json["prompt_tokens"] == 10
    assert record.raw_response_metadata_json["finish_reasons"] == ["stop"]
    assert record.observability_metadata_json == {
        "chunk": {
            "chunk_id": "chunk_001",
            "chunk_index": 1,
            "chunk_total": 1,
            "chunk_char_count": 7,
            "source_offsets": {"start": 0, "end": 7},
        }
    }
    assert "choices" not in record.raw_response_metadata_json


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

    assert observer.records[0].input_tokens is None
    assert observer.records[0].cost_usd is None
    assert observer.records[0].cost_source == "unavailable"
    assert observer.records[0].raw_usage_json is None


async def test_send_llm_request_missing_observer_skips_usage_notification_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_acompletion(**kwargs: Any):
        class _Completion:
            def model_dump(self) -> dict[str, Any]:
                return {"choices": [], "usage": {"prompt_tokens": 1}}

        return _Completion()

    def fail_normalize_llm_usage(*args: Any, **kwargs: Any):
        raise AssertionError("usage should not be normalized without an observer")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client.normalize_llm_usage",
        fail_normalize_llm_usage,
    )

    client = get_client(api_key="key", base_url="https://example.test")
    completion = await send_llm_request(client, "content", "system", "model")

    assert completion == {"choices": [], "usage": {"prompt_tokens": 1}}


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

    assert calls == 1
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
            observability_metadata={"chunk": {"chunk_id": "chunk_001"}},
            usage_observer=observer,
        )

    assert len(observer.records) == 1
    assert observer.records[0].llm_call_id == "llm_test_failure"
    assert observer.records[0].success is False
    assert observer.records[0].error_type == "_FakeAPIConnectionError"
    assert observer.records[0].error_message == "provider failed"
    assert observer.records[0].cost_usd is None
    assert observer.records[0].observability_metadata_json == {
        "chunk": {"chunk_id": "chunk_001"}
    }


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
    assert "dictionary model dump" in (observer.records[0].error_message or "")


async def test_send_llm_request_retries_retryable_api_errors(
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

    calls = 0
    sleeps: list[float] = []

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise _FakeAPIError("temporary provider failure", 500)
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
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 3)
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.INITIAL_RETRY_DELAY", 0.5)
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client.asyncio.sleep", fake_sleep
    )

    client = get_client(api_key="key", base_url="https://example.test")
    completion = await send_llm_request(client, "content", "system", "model")

    assert completion == {"choices": [], "usage": {"prompt_tokens": 1}}
    assert calls == 3
    assert sleeps == [0.5, 1.0]


async def test_send_llm_request_retries_rate_limit_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        status_code = 500

    class _FakeRateLimitError(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.response = type(
                "_Response",
                (),
                {"headers": {"retry-after": "2"}},
            )()

    observer = _UsageObserver()
    calls = 0
    sleeps: list[float] = []

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _FakeRateLimitError("too many requests")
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

    client = get_client(api_key="key", base_url="https://example.test")
    completion = await send_llm_request(
        client,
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


async def test_send_llm_request_recovers_after_api_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeAPIConnectionError(Exception):
        pass

    class _FakeAPIError(Exception):
        status_code = 500

    class _FakeRateLimitError(Exception):
        pass

    observer = _UsageObserver()
    calls = 0
    sleeps: list[float] = []

    async def fake_acompletion(**kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _FakeAPIConnectionError("temporary connection failure")
        return {
            "id": "completion-after-retry",
            "choices": [],
            "usage": {"prompt_tokens": 1},
        }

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

    client = get_client(api_key="key", base_url="https://example.test")
    completion = await send_llm_request(
        client,
        "content",
        "system",
        "model",
        usage_observer=observer,
    )

    assert completion == {
        "id": "completion-after-retry",
        "choices": [],
        "usage": {"prompt_tokens": 1},
    }
    assert calls == 2
    assert sleeps == [0.5]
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
