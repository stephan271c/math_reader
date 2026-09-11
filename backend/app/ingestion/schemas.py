from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from litellm.constants import LITELLM_CHAT_PROVIDERS

from app.llm_registry.contracts import ApiProtocol, admit_api_protocol
from doc_processing.llm_io.reasoning import (
    ReasoningControlKind,
    normalize_reasoning_control,
    validate_reasoning_effort,
)

_CUSTOM_CHAT_PROVIDERS = {"zai"}
_LITELLM_CHAT_PROVIDER_SET = set(LITELLM_CHAT_PROVIDERS)


class ExtractionPipelineConfig(BaseModel):
    """Browser-owned extraction options; routing is backend-owned."""

    model_config = ConfigDict(extra="forbid")

    chunk_limit: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1)


class AdmittedExtractionPipelineConfig(BaseModel):
    """Secret-free symbolic selection captured before pipeline dispatch."""

    model_config = ConfigDict(extra="forbid")

    provider_slug: str = Field(min_length=1, max_length=64)
    remote_model_id: str = Field(min_length=1, max_length=512)
    api_protocol: ApiProtocol
    chunk_limit: int = Field(ge=1)
    concurrency: int = Field(ge=1)
    reasoning_effort: str | None = Field(default=None, min_length=1)
    reasoning_control_kind: ReasoningControlKind | None

    @field_validator(
        "provider_slug", "remote_model_id", "reasoning_effort", mode="before"
    )
    @classmethod
    def _strip_strings(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        return stripped or None

    @field_validator("reasoning_effort")
    @classmethod
    def _validate_reasoning_effort(cls, value: str | None) -> str | None:
        return _validate_reasoning_effort_value(value)

    @field_validator("api_protocol", mode="before")
    @classmethod
    def _validate_api_protocol(cls, value: object) -> ApiProtocol:
        return admit_api_protocol(value)

    @model_validator(mode="after")
    def _validate_reasoning_control(self) -> AdmittedExtractionPipelineConfig:
        normalize_reasoning_control(
            reasoning_effort=self.reasoning_effort,
            control_kind=self.reasoning_control_kind,
        )
        return self


class ResolvedExtractionPipelineConfig(BaseModel):
    """Current executable LLM settings returned only at a resolution boundary."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_key: str = Field(min_length=1, repr=False, exclude=True)
    provider_slug: str = Field(min_length=1, max_length=64, exclude=True)
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_protocol: ApiProtocol
    chunk_limit: int = Field(ge=1)
    concurrency: int = Field(ge=1)
    reasoning_effort: str | None = Field(default=None, min_length=1)
    reasoning_control_kind: ReasoningControlKind | None = Field(
        default=None, exclude=True
    )
    adapter_family: str | None = Field(default=None, min_length=1, exclude=True)

    @field_validator(
        "api_key",
        "provider_slug",
        "model",
        "base_url",
        "reasoning_effort",
        mode="before",
    )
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

    @field_validator("api_protocol", mode="before")
    @classmethod
    def _validate_api_protocol(cls, value: object) -> ApiProtocol:
        return admit_api_protocol(value)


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
    return validate_reasoning_effort(value)
