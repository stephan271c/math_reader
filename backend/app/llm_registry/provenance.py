"""Secret-free, versioned model-execution provenance contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, Self, cast
from uuid import UUID, uuid5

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
MODEL_ROUTE_SUMMARY_MAX_ROUTES = 12
_ENVIRONMENT_ID_NAMESPACE = UUID("4bca5e9a-8103-4b1e-a56c-07d875905416")
_BoundedIdentity = Annotated[StrictStr, Field(min_length=1, max_length=512)]


class ModelExecutionRefDecodeError(ValueError):
    """Raised when present model-execution provenance is malformed."""


class ModelExecutionRef(BaseModel):
    """Immutable route identity attached to one model-produced message.

    Registry rows may later be renamed, disabled, or deleted, so the adapter,
    remote model, and reasoning compatibility facts are snapshotted here. No
    endpoint, label, authentication configuration, or secret is included.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2] = 2
    provider_id: UUID
    credential_id: UUID | Literal["environment"]
    model_id: UUID
    remote_model_id: _BoundedIdentity
    adapter_family: Annotated[StrictStr, Field(min_length=1, max_length=64)]
    # Version-1 fields remain decode-only so existing checkpoints and SQL
    # snapshots can be rendered. They do not prove native compatibility.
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
    """Bounded requested-versus-actual route projection for canonical SQL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requested: ModelExecutionRef
    actual: tuple[ModelExecutionRef, ...] = Field(
        min_length=1,
        max_length=MODEL_ROUTE_SUMMARY_MAX_ROUTES,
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
        thinking_enabled=thinking_enabled,
    ).compatibility
    provider_id = route.provider_id or uuid5(
        _ENVIRONMENT_ID_NAMESPACE,
        f"provider:{route.provider_slug}:{family}",
    )
    model_id = route.model_id or uuid5(
        provider_id,
        f"model:{route.remote_model_id}",
    )
    credential_id: UUID | Literal["environment"] = (
        route.credential_id if route.credential_id is not None else "environment"
    )
    return ModelExecutionRef(
        provider_id=provider_id,
        credential_id=credential_id,
        model_id=model_id,
        remote_model_id=route.remote_model_id,
        adapter_family=family,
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
    provider_slug = provider.strip().lower()
    remote_model_id = model.strip()
    if not family or not provider_slug or not remote_model_id:
        raise ValueError("Environment model provenance identities must be nonblank.")
    provider_id = uuid5(
        _ENVIRONMENT_ID_NAMESPACE,
        f"provider:{provider_slug}:{family}",
    )
    return ModelExecutionRef(
        provider_id=provider_id,
        credential_id="environment",
        model_id=uuid5(provider_id, f"model:{remote_model_id}"),
        remote_model_id=remote_model_id,
        adapter_family=family,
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


def model_route_summary(
    *,
    requested: ModelExecutionRef,
    actual: Sequence[ModelExecutionRef],
) -> ModelRouteSummary:
    """Compact consecutive identical calls into bounded route segments."""

    segments: list[ModelExecutionRef] = []
    for route in actual:
        if not segments or segments[-1] != route:
            segments.append(route)
    if not segments:
        raise ValueError("A completed assistant requires an actual model route.")
    if len(segments) > MODEL_ROUTE_SUMMARY_MAX_ROUTES:
        raise ValueError("Completed assistant model route summary exceeds its bound.")
    return ModelRouteSummary(requested=requested, actual=tuple(segments))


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


def model_execution_ref_storage(value: ModelExecutionRef) -> dict[str, object]:
    """Return the stable JSON spelling used by private SQL snapshots."""

    return cast(dict[str, object], value.model_dump(mode="json"))


def model_execution_ref_from_storage(value: object) -> ModelExecutionRef:
    try:
        if not isinstance(value, Mapping):
            raise TypeError("expected an object")
        return ModelExecutionRef.model_validate(value)
    except (TypeError, ValueError, ValidationError) as exc:
        raise ModelExecutionRefDecodeError(
            "Stored model execution provenance is undecodable."
        ) from exc


__all__ = [
    "MODEL_EXECUTION_REF_METADATA_KEY",
    "MODEL_ROUTE_SUMMARY_MAX_ROUTES",
    "ModelExecutionRef",
    "ModelExecutionRefDecodeError",
    "ModelAdapterCompatibility",
    "ModelRouteSummary",
    "annotate_model_response_message",
    "environment_model_execution_ref",
    "model_execution_ref_from_message",
    "model_execution_ref_from_route",
    "model_execution_ref_from_storage",
    "model_execution_ref_storage",
    "model_execution_refs_from_checkpoint_messages",
    "model_route_summary",
]
