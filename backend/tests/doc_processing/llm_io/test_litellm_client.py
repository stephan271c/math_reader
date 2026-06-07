from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.litellm_client import (
    _completion_cost,
    bind_litellm_usage_observer,
    normalize_litellm_usage,
    send_llm_request,
)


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


def test_normalize_litellm_usage_handles_cached_and_reasoning_tokens() -> None:
    assert normalize_litellm_usage(
        {
            "prompt_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens": 6,
            "completion_tokens_details": {"reasoning_tokens": 2},
            "total_tokens": 16,
        }
    ) == {
        "input_tokens": 10,
        "cached_input_tokens": 4,
        "output_tokens": 6,
        "reasoning_tokens": 2,
        "total_tokens": 16,
    }


def test_normalize_litellm_usage_handles_object_shaped_usage() -> None:
    usage = SimpleNamespace(
        prompt_tokens=10,
        prompt_tokens_details=SimpleNamespace(cached_tokens=4),
        completion_tokens=6,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
        total_tokens=16,
    )

    assert normalize_litellm_usage(usage) == {
        "input_tokens": 10,
        "cached_input_tokens": 4,
        "output_tokens": 6,
        "reasoning_tokens": 2,
        "total_tokens": 16,
    }


def test_normalize_litellm_usage_handles_mixed_nested_usage() -> None:
    assert normalize_litellm_usage(
        {
            "input_tokens": 12,
            "input_tokens_details": SimpleNamespace(cached_tokens=5),
            "output_tokens": 8,
            "output_tokens_details": SimpleNamespace(reasoning_tokens=3),
        }
    ) == {
        "input_tokens": 12,
        "cached_input_tokens": 5,
        "output_tokens": 8,
        "reasoning_tokens": 3,
        "total_tokens": 20,
    }


def test_normalize_litellm_usage_handles_langchain_token_details() -> None:
    assert normalize_litellm_usage(
        {
            "input_tokens": 11,
            "output_tokens": 5,
            "total_tokens": 16,
            "input_token_details": {"cache_read": 4},
            "output_token_details": {"reasoning": 3},
        }
    ) == {
        "input_tokens": 11,
        "cached_input_tokens": 4,
        "output_tokens": 5,
        "reasoning_tokens": 3,
        "total_tokens": 16,
    }


def test_normalize_litellm_usage_tolerates_missing_and_partial_usage() -> None:
    assert normalize_litellm_usage(None) == {
        "input_tokens": None,
        "cached_input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "total_tokens": None,
    }
    assert normalize_litellm_usage({"prompt_tokens": 3}) == {
        "input_tokens": 3,
        "cached_input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "total_tokens": None,
    }


def test_completion_cost_known_model_without_usage_is_unavailable() -> None:
    completion = {
        "id": "completion-id",
        "model": "gpt-4o-mini",
        "choices": [],
    }

    assert _completion_cost(completion, completion) == (None, "unavailable")


async def test_send_llm_request_records_success_usage_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []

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

    async def observer(**kwargs: Any) -> None:
        records.append(kwargs)

    client = get_client(
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        custom_llm_provider="openrouter",
    )
    with bind_litellm_usage_observer(observer, operation="statement_extraction"):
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
        )

    assert len(records) == 1
    record = records[0]
    assert record["operation"] == "statement_extraction"
    assert record["llm_call_id"] == "llm_test_chunk_001"
    assert record["success"] is True
    assert record["provider"] == "openrouter"
    assert record["model"] == "provider/model"
    assert record["input_tokens"] == 10
    assert record["cached_input_tokens"] == 4
    assert record["output_tokens"] == 6
    assert record["reasoning_tokens"] == 2
    assert record["total_tokens"] == 16
    assert record["cost_usd"] == Decimal("0.0012")
    assert record["cost_source"] == "litellm_response"
    assert record["raw_usage_json"]["prompt_tokens"] == 10
    assert record["raw_response_metadata_json"]["finish_reasons"] == ["stop"]
    assert record["observability_metadata_json"] == {
        "chunk": {
            "chunk_id": "chunk_001",
            "chunk_index": 1,
            "chunk_total": 1,
            "chunk_char_count": 7,
            "source_offsets": {"start": 0, "end": 7},
        }
    }
    assert "choices" not in record["raw_response_metadata_json"]


async def test_send_llm_request_records_nullable_cost_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []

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

    async def observer(**kwargs: Any) -> None:
        records.append(kwargs)

    client = get_client(api_key="key", base_url="https://example.test")
    with bind_litellm_usage_observer(observer, operation="statement_extraction"):
        await send_llm_request(client, "content", "system", "model")

    assert records[0]["input_tokens"] is None
    assert records[0]["cost_usd"] is None
    assert records[0]["cost_source"] == "unavailable"
    assert records[0]["raw_usage_json"] is None


async def test_send_llm_request_records_final_failure_without_changing_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        raise RuntimeError("provider failed")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )
    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 1)

    async def observer(**kwargs: Any) -> None:
        records.append(kwargs)

    client = get_client(api_key="key", base_url="https://example.test")
    with bind_litellm_usage_observer(observer, operation="statement_extraction"):
        with pytest.raises(RuntimeError, match="provider failed"):
            await send_llm_request(
                client,
                "content",
                "system",
                "model",
                llm_call_id="llm_test_failure",
                observability_metadata={"chunk": {"chunk_id": "chunk_001"}},
            )

    assert len(records) == 1
    assert records[0]["llm_call_id"] == "llm_test_failure"
    assert records[0]["success"] is False
    assert records[0]["error_type"] == "RuntimeError"
    assert records[0]["error_message"] == "provider failed"
    assert records[0]["cost_usd"] is None
    assert records[0]["observability_metadata_json"] == {
        "chunk": {"chunk_id": "chunk_001"}
    }
