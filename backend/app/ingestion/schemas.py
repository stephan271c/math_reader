from __future__ import annotations

from typing import Any
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from litellm import LITELLM_CHAT_PROVIDERS

from app.core.config import Settings


_CUSTOM_CHAT_PROVIDERS = {"zai"}
_LITELLM_CHAT_PROVIDER_SET = set(LITELLM_CHAT_PROVIDERS)
_REASONING_EFFORTS = {"default", "none", "minimal", "low", "medium", "high", "xhigh"}
ExtractionConfigSource = Literal["request", "environment"]
ExtractionConfigHandoff = Literal["none", "environment_sentinel", "database"]
EXTRACTION_CONFIG_ENVIRONMENT_SENTINEL = "environment"


class ExtractionPipelineConfig(BaseModel):
    api_key: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)
    provider: str | None = Field(default=None, min_length=1)
    base_url: str | None = Field(default=None, min_length=1)
    chunk_limit: int | None = Field(default=None, ge=1)
    reasoning_effort: str | None = Field(default=None, min_length=1)

    @field_validator("api_key", "model", "base_url", "reasoning_effort", mode="before")
    @classmethod
    def _strip_optional_string(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        return stripped or None

    @field_validator("provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        return _normalize_provider_value(stripped) if stripped else None

    @field_validator("reasoning_effort")
    @classmethod
    def _validate_reasoning_effort(cls, value: str | None) -> str | None:
        return _validate_reasoning_effort_value(value)


class ResolvedExtractionPipelineConfig(BaseModel):
    api_key: str = Field(min_length=1)
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    chunk_limit: int = Field(ge=1)
    reasoning_effort: str | None = Field(default=None, min_length=1)
    source: ExtractionConfigSource = Field(default="request", exclude=True)
    handoff: ExtractionConfigHandoff = Field(default="database", exclude=True)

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


def resolve_extraction_pipeline_config(
    config: ExtractionPipelineConfig | None,
    *,
    settings: Settings,
) -> ResolvedExtractionPipelineConfig | None:
    has_request_api_key = config is not None and config.api_key is not None
    request_chunk_limit = (
        config.chunk_limit
        if config is not None and config.chunk_limit is not None
        else None
    )
    request_reasoning_effort = (
        config.reasoning_effort
        if config is not None and config.reasoning_effort is not None
        else None
    )
    has_request_overrides = config is not None and any(
        value is not None
        for value in (
            config.model,
            config.provider,
            config.base_url,
            request_chunk_limit,
            request_reasoning_effort,
        )
    )

    if has_request_api_key:
        return ResolvedExtractionPipelineConfig(
            api_key=config.api_key,
            model=config.model,
            provider=config.provider or "openai",
            base_url=config.base_url,
            chunk_limit=(
                request_chunk_limit
                if request_chunk_limit is not None
                else settings.app_extraction_chunk_max_chars
            ),
            reasoning_effort=(
                request_reasoning_effort
                if request_reasoning_effort is not None
                else settings.app_extraction_llm_reasoning_effort
            ),
            source="request",
            handoff="database",
        )

    has_env_config = any(
        value is not None
        for value in (
            settings.app_extraction_llm_api_key,
            settings.app_extraction_llm_model,
            settings.app_extraction_llm_base_url,
        )
    )
    if not has_env_config:
        return None

    return ResolvedExtractionPipelineConfig(
        api_key=settings.app_extraction_llm_api_key,
        model=(
            config.model
            if config is not None and config.model is not None
            else settings.app_extraction_llm_model
        ),
        provider=(
            config.provider
            if config is not None and config.provider is not None
            else settings.app_extraction_llm_provider or "openai"
        ),
        base_url=(
            config.base_url
            if config is not None and config.base_url is not None
            else settings.app_extraction_llm_base_url
        ),
        chunk_limit=(
            request_chunk_limit
            if request_chunk_limit is not None
            else settings.app_extraction_chunk_max_chars
        ),
        reasoning_effort=(
            request_reasoning_effort
            if request_reasoning_effort is not None
            else settings.app_extraction_llm_reasoning_effort
        ),
        source="environment",
        handoff="database" if has_request_overrides else "environment_sentinel",
    )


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
