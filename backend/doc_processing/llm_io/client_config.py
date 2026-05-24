from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class LiteLLMClientConfig:
    api_key: str
    base_url: str
    extra_headers: dict[str, str] | None
    custom_llm_provider: str = "openai"
    timeout: float = 1200.0
    thinking: dict[str, Any] | None = None

    async def close(self) -> None:
        return None


def get_client(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    custom_llm_provider: str | None = None,
) -> LiteLLMClientConfig:
    if not api_key:
        raise ValueError(
            "An API key must be dynamically provided from the frontend configuration."
        )

    resolved_base_url = base_url
    resolved_custom_provider = custom_llm_provider or "openai"
    return LiteLLMClientConfig(
        api_key=api_key,
        base_url=resolved_base_url,
        extra_headers=None,
        custom_llm_provider=resolved_custom_provider,
        thinking={"type": "enabled"},
    )


__all__ = [
    "LiteLLMClientConfig",
    "get_client",
]
