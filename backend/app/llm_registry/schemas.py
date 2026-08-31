"""Secret-safe HTTP schemas for the LLM registry."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from app.llm_registry.contracts import (
    ApiProtocol,
    admit_api_protocol,
    admit_http_base_url,
    admit_provider_slug,
    admit_remote_model_id,
)
from app.llm_registry.model_context import (
    MAX_CONTEXT_LIMIT_TOKENS,
    MIN_CONTEXT_LIMIT_TOKENS,
    default_compaction_threshold_tokens,
)
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


def _trimmed_non_blank(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("value must not be blank")
    return value


class ProviderRead(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)
    slug: str
    display_name: str
    default_base_url: str | None
    supports_manual_models: bool


class CredentialFieldRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: Literal["api_key", "base_url"]
    label: str
    secret: bool
    required: bool


class ProviderSummaryRead(ProviderRead):
    credential_fields: list[CredentialFieldRead]
    connected: bool
    connection_enabled: bool
    enabled_model_count: int = Field(ge=0)
    catalog_model_count: int = Field(ge=0)


class ConnectionUpsert(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    base_url_override: str | None = Field(default=None, max_length=2048)
    enabled: bool = True
    api_key: SecretStr = Field(
        min_length=1,
        repr=False,
        json_schema_extra={"writeOnly": True},
    )

    @field_validator("base_url_override", mode="before")
    @classmethod
    def validate_base_url_override(cls, value: object) -> str | None:
        return admit_http_base_url(value)

    @field_validator("api_key", mode="before")
    @classmethod
    def validate_api_key(cls, value: object) -> object:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("connection requires one non-blank API key")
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
    model_config = ConfigDict(extra="forbid", from_attributes=True)
    base_url_override: str | None
    enabled: bool
    configured: bool


class ManualModelCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    remote_model_id: str = Field(min_length=1, max_length=512)
    display_name: str | None = Field(default=None, min_length=1, max_length=512)
    api_protocol: ApiProtocol = "chat_completions"

    @field_validator("remote_model_id", mode="before")
    @classmethod
    def admit_remote_model_id(cls, value: object) -> str:
        return admit_remote_model_id(value)

    @field_validator("display_name")
    @classmethod
    def strip_display_name(cls, value: str | None) -> str | None:
        return None if value is None else _trimmed_non_blank(value)

    @field_validator("api_protocol", mode="before")
    @classmethod
    def validate_api_protocol(cls, value: object) -> ApiProtocol:
        return admit_api_protocol(value)


class ManualModelUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: str | None = Field(default=None, min_length=1, max_length=512)
    api_protocol: ApiProtocol | None = None

    @field_validator("display_name")
    @classmethod
    def strip_display_name(cls, value: str | None) -> str | None:
        return None if value is None else _trimmed_non_blank(value)

    @field_validator("api_protocol", mode="before")
    @classmethod
    def validate_api_protocol(cls, value: object) -> ApiProtocol | None:
        return None if value is None else admit_api_protocol(value)

    @model_validator(mode="after")
    def require_update(self) -> "ManualModelUpdate":
        if not self.model_fields_set:
            raise ValueError("manual model update must contain a field")
        if "display_name" in self.model_fields_set and self.display_name is None:
            raise ValueError("display name must be a string")
        if "api_protocol" in self.model_fields_set and self.api_protocol is None:
            raise ValueError("API protocol must be a string")
        return self


class ReasoningControlRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["effort", "toggle"]
    options: list[ReasoningEffort]
    default: ReasoningEffort


class _ModelContextReadBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_slug: str
    remote_model_id: str


class ModelContextAvailableRead(_ModelContextReadBase):
    status: Literal["available"]
    context_limit_tokens: int = Field(
        ge=MIN_CONTEXT_LIMIT_TOKENS, le=MAX_CONTEXT_LIMIT_TOKENS
    )
    effective_compaction_threshold_tokens: int = Field(ge=1)
    compaction_threshold_tokens_override: int | None
    compaction_threshold_source: Literal["default", "override"]

    @model_validator(mode="after")
    def validate_threshold(self) -> "ModelContextAvailableRead":
        override = self.compaction_threshold_tokens_override
        if self.compaction_threshold_source == "default":
            if override is not None:
                raise ValueError("a default threshold cannot carry an override")
            expected = default_compaction_threshold_tokens(self.context_limit_tokens)
        else:
            if override is None:
                raise ValueError("an override threshold requires an override value")
            expected = override
        if not 1 <= expected <= self.context_limit_tokens:
            raise ValueError("compaction threshold must be within the context limit")
        if self.effective_compaction_threshold_tokens != expected:
            raise ValueError("effective compaction threshold is inconsistent")
        return self


class ModelContextUnavailableRead(_ModelContextReadBase):
    status: Literal["unavailable"]


type ModelContextRead = Annotated[
    ModelContextAvailableRead | ModelContextUnavailableRead,
    Field(discriminator="status"),
]


class ModelContextUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context_limit_tokens: int | None = Field(
        default=None,
        strict=True,
        ge=MIN_CONTEXT_LIMIT_TOKENS,
        le=MAX_CONTEXT_LIMIT_TOKENS,
    )
    compaction_threshold_tokens_override: int | None = Field(
        default=None, strict=True, ge=1
    )

    @model_validator(mode="after")
    def require_update(self) -> "ModelContextUpdate":
        if not self.model_fields_set:
            raise ValueError("model context update must contain a field")
        if (
            self.context_limit_tokens is not None
            and self.compaction_threshold_tokens_override is not None
            and self.compaction_threshold_tokens_override > self.context_limit_tokens
        ):
            raise ValueError("compaction threshold must not exceed the context limit")
        return self


class ModelRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    remote_model_id: str
    display_name: str
    api_protocol: ApiProtocol
    editable: bool
    enabled: bool
    available: bool
    deprecated: bool
    max_output_tokens: int | None = Field(default=None, ge=1)
    input_cost_per_token: float | None = Field(default=None, ge=0)
    output_cost_per_token: float | None = Field(default=None, ge=0)
    cache_read_input_cost_per_token: float | None = Field(default=None, ge=0)
    cache_creation_input_cost_per_token: float | None = Field(default=None, ge=0)
    cost_unit: Literal["usd_per_token"]
    input_modalities: list[Literal["text", "image", "audio", "video"]] | None
    output_modalities: list[Literal["text", "image", "audio", "video"]] | None
    catalog_source: Literal["litellm", "discovery", "manual"]
    catalog_revision: str
    reasoning_control: ReasoningControlRead | None
    context: ModelContextRead


class CatalogRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelRead]
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    discovery_warning: str | None = None


class RouteOptionRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_slug: str
    provider_display_name: str
    remote_model_id: str
    model_display_name: str
    api_protocol: ApiProtocol
    reasoning_control: ReasoningControlRead | None


class RouteOptionsRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[RouteOptionRead]


class ProviderModelRefSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    provider_slug: str = Field(alias="providerSlug", min_length=1, max_length=64)
    remote_model_id: str = Field(alias="remoteModelId", min_length=1, max_length=512)

    @field_validator("provider_slug", mode="before")
    @classmethod
    def validate_provider_slug(cls, value: object) -> str:
        return admit_provider_slug(value)

    @field_validator("remote_model_id", mode="before")
    @classmethod
    def validate_remote_model_id(cls, value: object) -> str:
        return admit_remote_model_id(value)


class TaskSelectionUpdate(ProviderModelRefSchema):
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
    configured: bool
    available: bool
    provider_slug: str | None = Field(alias="providerSlug")
    remote_model_id: str | None = Field(alias="remoteModelId")
    provider_display_name: str | None = Field(alias="providerDisplayName")
    model_display_name: str | None = Field(alias="modelDisplayName")
    reasoning_effort: ReasoningEffort | None = Field(alias="reasoningEffort")
