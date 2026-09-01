"""Shared construction options for OpenAI-compatible Responses adapters."""

from __future__ import annotations

from typing import Any

from pydantic import SecretStr

from doc_processing.llm_io.reasoning import (
    ReasoningControlKind,
    normalize_reasoning_control,
)


def responses_chat_openai_kwargs(
    *,
    adapter_family: str,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
    reasoning_effort: str | None,
    reasoning_control_kind: ReasoningControlKind | None,
    thinking_enabled: bool,
    streaming: bool,
    retries_after_initial: int,
) -> dict[str, Any]:
    """Return the single proven ChatOpenAI Responses configuration."""

    normalized_family = adapter_family.strip().lower().replace("-", "_")
    if normalized_family == "custom_openai":
        normalized_family = "openai_compatible"
    if normalized_family not in {
        "openai",
        "openai_compatible",
        "openrouter",
        "zai",
    }:
        raise ValueError("Responses API requires an OpenAI-compatible provider route.")

    reasoning = normalize_reasoning_control(
        reasoning_effort=reasoning_effort,
        control_kind=reasoning_control_kind,
        thinking_enabled=thinking_enabled,
    )
    options: dict[str, Any] = {
        "model": model,
        "api_key": SecretStr(api_key),
        "base_url": base_url,
        "timeout": timeout,
        "streaming": streaming,
        "use_responses_api": True,
        "output_version": "responses/v1",
        "max_retries": 0 if streaming else retries_after_initial,
    }
    if streaming:
        options["stream_usage"] = True
    if reasoning.reasoning_effort is not None:
        options["reasoning_effort"] = reasoning.reasoning_effort
    return options


__all__ = ["responses_chat_openai_kwargs"]
