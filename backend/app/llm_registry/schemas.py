"""Secret-safe HTTP schemas for the LLM registry."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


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
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=128)
    base_url_override: str | None = Field(default=None, max_length=2048)
    authentication_kind: str = Field(default="api_key", min_length=1, max_length=64)
    secret_json: dict[str, SecretStr] = Field(
        min_length=1,
        repr=False,
        json_schema_extra={"writeOnly": True},
    )

    @field_validator("label", "authentication_kind")
    @classmethod
    def strip_required(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value must not be blank")
        return value


class CredentialUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str | None = Field(default=None, min_length=1, max_length=128)
    enabled: bool | None = None


class CredentialStatusRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    provider_id: UUID
    label: str
    base_url_override: str | None
    authentication_kind: str
    enabled: bool
    configured: bool = True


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
    reasoning_effort: str | None = Field(default=None, alias="reasoningEffort")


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
    reasoning_effort: str | None = Field(alias="reasoningEffort")
