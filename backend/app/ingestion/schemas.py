from __future__ import annotations

from typing import Any
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from litellm.constants import LITELLM_CHAT_PROVIDERS

_CUSTOM_CHAT_PROVIDERS = {"zai"}
_LITELLM_CHAT_PROVIDER_SET = set(LITELLM_CHAT_PROVIDERS)
_REASONING_EFFORTS = {"default", "none", "minimal", "low", "medium", "high", "xhigh"}
ExtractionConfigSource = Literal["registry", "request", "environment"]
ExtractionConfigHandoff = Literal["none", "environment", "database"]


class ExtractionPipelineConfig(BaseModel):
    """Browser-owned extraction options; routing is backend-owned."""

    model_config = ConfigDict(extra="forbid")

    chunk_limit: int | None = Field(default=None, ge=1)


class ResolvedExtractionPipelineConfig(BaseModel):
    """Resolved LLM settings plus internal provenance for async handoff."""

    api_key: str = Field(min_length=1)
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    chunk_limit: int = Field(ge=1)
    reasoning_effort: str | None = Field(default=None, min_length=1)
    source: ExtractionConfigSource = Field(default="registry", exclude=True)
    handoff: ExtractionConfigHandoff = Field(default="database", exclude=True)
    provider_id: UUID | None = Field(default=None, exclude=True)
    credential_id: UUID | None = Field(default=None, exclude=True)
    model_id: UUID | None = Field(default=None, exclude=True)

    @field_validator("api_key", "model", "base_url", "reasoning_effort", mode="before")
    @classmethod
    def _strip_required_string(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        return stripped or None

    @field_validator("provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return _normalize_provider_value(value.strip())

    @field_validator("reasoning_effort")
    @classmethod
    def _validate_reasoning_effort(cls, value: str | None) -> str | None:
        return _validate_reasoning_effort_value(value)


def _normalize_provider_value(value: str) -> str:
    normalized = value.lower()
    if normalized == "auto":
        raise ValueError("Unsupported LLM provider: 'auto'. Provider must be explicit.")
    allowed_providers = _LITELLM_CHAT_PROVIDER_SET | _CUSTOM_CHAT_PROVIDERS
    if normalized not in allowed_providers:
        allowed = ", ".join(sorted(allowed_providers))
        raise ValueError(
            f"Unsupported LLM provider: {value!r}. Expected one of: {allowed}."
        )
    return normalized


def _validate_reasoning_effort_value(value: str | None) -> str | None:
    if value is None:
        return None
    if value not in _REASONING_EFFORTS:
        allowed = ", ".join(sorted(_REASONING_EFFORTS))
        raise ValueError(
            f"Unsupported reasoning effort: {value!r}. Expected one of: {allowed}."
        )
    return value
