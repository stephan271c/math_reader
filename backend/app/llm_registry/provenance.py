"""Secret-free, versioned symbolic model-execution provenance contracts."""

from __future__ import annotations

from typing import Annotated, Literal, Self
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)

from app.llm_registry.adapter_compatibility import (
    ModelAdapterCompatibility,
    effective_adapter_family,
    normalize_model_adapter_request,
)
from app.llm_registry.task_routing import ResolvedLlmRoute


MODEL_EXECUTION_REF_METADATA_KEY = "math_reader_model_execution_ref"
_LEGACY_MODEL_ROUTE_SUMMARY_MAX_ROUTES = 12
_BoundedIdentity = Annotated[StrictStr, Field(min_length=1, max_length=512)]


class ModelExecutionRefDecodeError(ValueError):
    """Raised when present model-execution provenance is malformed."""


class ModelExecutionRef(BaseModel):
    """Compact checkpoint identity plus irreducible lowering compatibility."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[3] = 3
    provider_slug: _BoundedIdentity
    remote_model_id: _BoundedIdentity
    compatibility: ModelAdapterCompatibility


class MigrationModelExecutionRef(BaseModel):
    """Decode-only legacy checkpoint identity used by pre-cutover migrations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2]
    provider_id: UUID
    model_id: UUID
    remote_model_id: _BoundedIdentity
    adapter_family: Annotated[StrictStr, Field(min_length=1, max_length=64)]
    compatibility_version: Annotated[StrictInt, Field(ge=1, le=65535)] | None = None
    reasoning_mode: Annotated[StrictStr, Field(min_length=1, max_length=64)] | None = (
        None
    )
    compatibility: ModelAdapterCompatibility | None = None

    @model_validator(mode="after")
    def validate_versioned_compatibility(self) -> Self:
        if self.schema_version == 1:
            if self.compatibility is not None:
                raise ValueError(
                    "Version-1 execution refs cannot contain compatibility."
                )
            return self
        if self.compatibility is None:
            raise ValueError("Version-2 execution refs require adapter compatibility.")
        if self.compatibility.adapter_family != self.adapter_family:
            raise ValueError(
                "Execution ref adapter family does not match compatibility."
            )
        if self.compatibility_version is not None or self.reasoning_mode is not None:
            raise ValueError(
                "Version-2 execution refs cannot contain legacy compatibility."
            )
        return self


class ModelRouteSummary(BaseModel):
    """Decode-only SQL projection retained for migration-only legacy input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requested: MigrationModelExecutionRef
    actual: tuple[MigrationModelExecutionRef, ...] = Field(
        min_length=1,
        max_length=_LEGACY_MODEL_ROUTE_SUMMARY_MAX_ROUTES,
    )


def model_execution_ref_from_route(
    route: ResolvedLlmRoute,
    *,
    thinking_enabled: bool = False,
) -> ModelExecutionRef:
    """Snapshot one resolved route without retaining execution credentials."""

    family = effective_adapter_family(
        adapter_family=route.adapter_family,
        provider=route.provider_slug,
        base_url=route.base_url,
        model=route.remote_model_id,
    )
    compatibility = normalize_model_adapter_request(
        adapter_family=family,
        reasoning_effort=route.reasoning_effort,
        reasoning_control_kind=route.reasoning_control_kind,
        thinking_enabled=thinking_enabled,
    ).compatibility
    return ModelExecutionRef(
        provider_slug=route.provider_slug,
        remote_model_id=route.remote_model_id,
        compatibility=compatibility,
    )


def environment_model_execution_ref(
    *,
    provider: str,
    model: str,
    adapter_family: str | None = None,
    base_url: str | None = None,
    reasoning_effort: str | None = None,
    thinking_enabled: bool = False,
) -> ModelExecutionRef:
    """Build a deterministic secret-free identity for environment/test routes."""

    family = effective_adapter_family(
        adapter_family=adapter_family or provider,
        provider=provider,
        base_url=base_url,
        model=model,
    )
    provider_slug = provider.strip()
    remote_model_id = model.strip()
    if not family or not provider_slug or not remote_model_id:
        raise ValueError("Environment model provenance identities must be nonblank.")
    return ModelExecutionRef(
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
        compatibility=normalize_model_adapter_request(
            adapter_family=family,
            reasoning_effort=reasoning_effort,
            thinking_enabled=thinking_enabled,
        ).compatibility,
    )


def model_execution_ref_from_message(
    message: BaseMessage,
) -> ModelExecutionRef | None:
    """Decode provenance, treating only an absent key as legacy unknown origin."""

    if not isinstance(message, AIMessage):
        return None
    metadata = message.response_metadata
    if MODEL_EXECUTION_REF_METADATA_KEY not in metadata:
        return None
    raw = metadata[MODEL_EXECUTION_REF_METADATA_KEY]
    try:
        return ModelExecutionRef.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as exc:
        raise ModelExecutionRefDecodeError(
            "Model execution provenance is present but undecodable."
        ) from exc


def annotate_model_response_message(
    message: BaseMessage,
    execution_ref: ModelExecutionRef,
) -> BaseMessage:
    """Return a detached model output annotated before graph checkpointing."""

    if not isinstance(message, AIMessage):
        return message.model_copy(deep=True)
    metadata = message.response_metadata
    if MODEL_EXECUTION_REF_METADATA_KEY in metadata:
        raise ModelExecutionRefDecodeError(
            "Model output already contains reserved execution provenance."
        )
    copied = message.model_copy(deep=True)
    copied.response_metadata[MODEL_EXECUTION_REF_METADATA_KEY] = (
        execution_ref.model_dump(mode="json")
    )
    return copied


def model_execution_refs_from_checkpoint_messages(
    messages: object,
    *,
    after_human_message_id: UUID,
) -> tuple[ModelExecutionRef, ...]:
    """Read current-turn model calls from one exact checkpoint message list."""

    if not isinstance(messages, list):
        raise ModelExecutionRefDecodeError("Checkpoint messages are invalid.")
    start_index: int | None = None
    expected_human_id = str(after_human_message_id)
    for index, message in enumerate(messages):
        if isinstance(message, BaseMessage) and message.id == expected_human_id:
            start_index = index
    if start_index is None:
        raise ModelExecutionRefDecodeError(
            "Completed checkpoint does not contain its admitted human message."
        )
    refs: list[ModelExecutionRef] = []
    for message in messages[start_index + 1 :]:
        if not isinstance(message, AIMessage):
            continue
        ref = model_execution_ref_from_message(message)
        if ref is None:
            raise ModelExecutionRefDecodeError(
                "New completed checkpoint contains legacy unknown model provenance."
            )
        refs.append(ref)
    if not refs:
        raise ModelExecutionRefDecodeError(
            "Completed checkpoint contains no model-produced messages."
        )
    return tuple(refs)


__all__ = [
    "MODEL_EXECUTION_REF_METADATA_KEY",
    "ModelExecutionRef",
    "ModelExecutionRefDecodeError",
    "ModelAdapterCompatibility",
    "MigrationModelExecutionRef",
    "ModelRouteSummary",
    "annotate_model_response_message",
    "environment_model_execution_ref",
    "model_execution_ref_from_message",
    "model_execution_ref_from_route",
    "model_execution_refs_from_checkpoint_messages",
]
