"""Secret-safe HTTP schemas for the LLM registry."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from app.llm_registry.contracts import admit_http_base_url, admit_remote_model_id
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


class ConnectionUpsert(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    base_url_override: str | None = Field(default=None, max_length=2048)
    authentication_kind: Literal["api_key"] = "api_key"
    enabled: bool = True
    secret_json: dict[str, SecretStr] = Field(
        min_length=1,
        repr=False,
        json_schema_extra={"writeOnly": True},
    )

    @field_validator("base_url_override", mode="before")
    @classmethod
    def validate_base_url_override(cls, value: object) -> str | None:
        return admit_http_base_url(value)

    @field_validator("secret_json", mode="before")
    @classmethod
    def validate_supported_secret(cls, value: object) -> object:
        if (
            not isinstance(value, dict)
            or set(value) != {"api_key"}
            or not isinstance(value.get("api_key"), str)
            or not value["api_key"].strip()
        ):
            raise ValueError("connection must contain exactly one non-blank api_key")
        return value


class ConnectionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url_override: str | None = Field(default=None, max_length=2048)
    enabled: bool | None = None

    @field_validator("base_url_override", mode="before")
    @classmethod
    def validate_base_url_override(cls, value: object) -> str | None:
        return admit_http_base_url(value)

    @model_validator(mode="after")
    def require_update(self) -> "ConnectionUpdate":
        if not self.model_fields_set:
            raise ValueError("connection update must contain a field")
        if "enabled" in self.model_fields_set and self.enabled is None:
            raise ValueError("enabled must be a boolean")
        return self


class ConnectionStatusRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    provider_id: UUID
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


class ReasoningControlRead(BaseModel):
    kind: Literal["effort", "toggle"]
    options: list[ReasoningEffort]
    default: ReasoningEffort


class ModelRead(BaseModel):
    id: UUID
    provider_id: UUID
    remote_model_id: str
    display_name: str
    capability_hints: dict[str, Any]
    context_limit: int | None
    output_limit: int | None
    discovery_source: str
    discovered_at: datetime | None
    enabled: bool
    available: bool
    reasoning_control: ReasoningControlRead | None


class CatalogRead(BaseModel):
    provider_id: UUID
    models: list[ModelRead]


class LlmRouteRefSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    provider_id: UUID = Field(alias="providerId")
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
    model_display_name: str | None = Field(alias="modelDisplayName")
    remote_model_id: str | None = Field(alias="remoteModelId")
    reasoning_effort: ReasoningEffort | None = Field(alias="reasoningEffort")
