from __future__ import annotations

from typing import Any

import pytest

from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.litellm_client import send_llm_request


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
