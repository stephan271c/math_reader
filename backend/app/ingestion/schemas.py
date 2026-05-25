from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator
from litellm import LITELLM_CHAT_PROVIDERS


_PROVIDER_ALIASES = {"openai-compatible": "openai", "openai_compatible": "openai"}
_CUSTOM_CHAT_PROVIDERS = {"zai"}
_LITELLM_CHAT_PROVIDER_SET = set(LITELLM_CHAT_PROVIDERS)


class ExtractionPipelineConfig(BaseModel):
    api_key: str = Field(min_length=1)
    model: str = Field(min_length=1)
    provider: str = Field(default="openai", min_length=1)
    base_url: str = Field(min_length=1)
    chunk_limit: int = Field(default=10_000, ge=1)

    @field_validator("api_key", "model", "base_url", mode="before")
    @classmethod
    def _strip_required_string(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return value.strip()

    @field_validator("provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        normalized = _PROVIDER_ALIASES.get(value.strip().lower(), value.strip().lower())
        if normalized == "auto":
            raise ValueError(
                "Unsupported LLM provider: 'auto'. Provider must be explicit."
            )
        allowed_providers = _LITELLM_CHAT_PROVIDER_SET | _CUSTOM_CHAT_PROVIDERS
        if normalized not in allowed_providers:
            allowed = ", ".join(sorted(allowed_providers))
            raise ValueError(
                f"Unsupported LLM provider: {value!r}. Expected one of: {allowed}."
            )
        return normalized
