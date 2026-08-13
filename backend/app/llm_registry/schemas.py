"""Secret-safe HTTP schemas for the LLM registry."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from app.llm_registry.contracts import admit_remote_model_id
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


def _trimmed_non_blank(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("value must not be blank")
    return value


class ProviderRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    slug: str
    display_name: str
    adapter_family: str
    default_base_url: str | None
    discovery_capability: str
    enabled: bool


class CredentialCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    label: str = Field(min_length=1, max_length=128)
    base_url_override: str | None = Field(default=None, max_length=2048)
    authentication_kind: Literal["api_key"] = "api_key"
    secret_json: dict[str, SecretStr] = Field(
        min_length=1,
        repr=False,
        json_schema_extra={"writeOnly": True},
    )

    @field_validator("label")
    @classmethod
    def strip_required(cls, value: str) -> str:
        return _trimmed_non_blank(value)

    @field_validator("secret_json", mode="before")
    @classmethod
    def validate_supported_secret(cls, value: object) -> object:
        if (
            not isinstance(value, dict)
            or set(value) != {"api_key"}
            or not isinstance(value.get("api_key"), str)
            or not value["api_key"].strip()
        ):
            raise ValueError("credential must contain exactly one non-blank api_key")
        return value


class CredentialUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str | None = Field(default=None, min_length=1, max_length=128)
    enabled: bool | None = None

    @field_validator("label")
    @classmethod
    def strip_label(cls, value: str | None) -> str | None:
        return None if value is None else _trimmed_non_blank(value)


class CredentialStatusRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    provider_id: UUID
    label: str
    base_url_override: str | None
    authentication_kind: str
    enabled: bool
    configured: bool


class ManualModelCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    remote_model_id: str = Field(min_length=1, max_length=512)
    display_name: str | None = Field(default=None, min_length=1, max_length=512)

    @field_validator("remote_model_id", mode="before")
    @classmethod
    def admit_remote_model_id(cls, value: object) -> str:
        return admit_remote_model_id(value)

    @field_validator("display_name")
    @classmethod
    def strip_display_name(cls, value: str | None) -> str | None:
        return None if value is None else _trimmed_non_blank(value)


class ManualModelUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: str = Field(min_length=1, max_length=512)

    @field_validator("display_name")
    @classmethod
    def strip_display_name(cls, value: str) -> str:
        return _trimmed_non_blank(value)


class ModelRead(BaseModel):
    id: UUID
    provider_id: UUID
    credential_id: UUID
    remote_model_id: str
    display_name: str
    capability_hints: dict[str, Any]
    context_limit: int | None
    output_limit: int | None
    discovery_source: str
    discovered_at: datetime | None
    enabled: bool
    available: bool


class CatalogRead(BaseModel):
    provider_id: UUID
    credential_id: UUID
    models: list[ModelRead]


class LlmRouteRefSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    provider_id: UUID = Field(alias="providerId")
    credential_id: UUID = Field(alias="credentialId")
    model_id: UUID = Field(alias="modelId")


class TaskSelectionUpdate(LlmRouteRefSchema):
    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        alias="reasoningEffort",
    )

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def validate_reasoning_effort_value(cls, value: object) -> object:
        if value is None or isinstance(value, str):
            return validate_reasoning_effort(value)
        return value


class TaskSelectionRead(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    task_kind: str = Field(alias="taskKind")
    source: str
    configured: bool
    available: bool
    route: LlmRouteRefSchema | None
    provider_display_name: str | None = Field(alias="providerDisplayName")
    credential_label: str | None = Field(alias="credentialLabel")
    model_display_name: str | None = Field(alias="modelDisplayName")
    remote_model_id: str | None = Field(alias="remoteModelId")
    reasoning_effort: ReasoningEffort | None = Field(alias="reasoningEffort")
