"""Model-dependent reasoning controls exposed by the LLM registry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict, cast
import litellm

from doc_processing.llm_io.reasoning import (
    ReasoningControlKind,
    ReasoningEffort,
    validate_reasoning_effort,
)


_BASE_EFFORTS: tuple[ReasoningEffort, ...] = ("low", "medium", "high")
_SPECIAL_EFFORT_FLAGS: tuple[tuple[ReasoningEffort, str], ...] = (
    ("none", "supports_none_reasoning_effort"),
    ("minimal", "supports_minimal_reasoning_effort"),
    ("xhigh", "supports_xhigh_reasoning_effort"),
    ("max", "supports_max_reasoning_effort"),
)
_LITELLM_PROVIDERS = {
    "anthropic": "anthropic",
    "openai": "openai",
    "openrouter": "openrouter",
    "zai": "zai",
}


@dataclass(frozen=True, slots=True)
class ModelReasoningControl:
    kind: ReasoningControlKind
    options: tuple[ReasoningEffort, ...]
    default: ReasoningEffort

    def __post_init__(self) -> None:
        if not self.options or len(set(self.options)) != len(self.options):
            raise ValueError("Reasoning control options must be nonempty and unique.")
        if self.default not in self.options:
            raise ValueError("Reasoning control default must be one of its options.")
        if self.kind == "effort" and "default" in self.options:
            raise ValueError("Effort controls must expose concrete provider levels.")
        if self.kind == "toggle" and self.options != ("none", "default"):
            raise ValueError("Thinking toggles must expose Off and On.")


class StoredReasoningControlV1(TypedDict):
    kind: ReasoningControlKind
    options: list[ReasoningEffort]
    default: ReasoningEffort


class ModelExecutionFactsV1(TypedDict):
    schema_version: int
    reasoning_control: StoredReasoningControlV1 | None


def freeze_model_execution_facts(
    *,
    provider_slug: str,
    remote_model_id: str,
    provider_hints: Mapping[str, object],
) -> ModelExecutionFactsV1:
    """Freeze the only provider-derived fact that changes execution behavior."""

    control = reasoning_control_for_model(
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
        capability_hints=provider_hints,
    )
    return {
        "schema_version": 1,
        "reasoning_control": (
            None
            if control is None
            else {
                "kind": control.kind,
                "options": list(control.options),
                "default": control.default,
            }
        ),
    }


def reasoning_control_from_execution_facts(
    value: object,
) -> ModelReasoningControl | None:
    """Strictly decode the immutable version-1 execution-fact contract."""

    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "reasoning_control",
    }:
        raise ValueError("model execution facts must have the exact V1 fields")
    version = value["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("model execution facts have an unsupported schema version")
    raw_control = value["reasoning_control"]
    if raw_control is None:
        return None
    if not isinstance(raw_control, Mapping) or set(raw_control) != {
        "kind",
        "options",
        "default",
    }:
        raise ValueError("model reasoning control must have the exact V1 fields")
    kind = raw_control["kind"]
    raw_options = raw_control["options"]
    raw_default = raw_control["default"]
    if (
        not isinstance(kind, str)
        or kind not in {"effort", "toggle"}
        or not isinstance(raw_options, list)
        or not all(isinstance(option, str) for option in raw_options)
        or not isinstance(raw_default, str)
    ):
        raise ValueError("model reasoning control contains invalid scalar types")
    try:
        options = tuple(validate_reasoning_effort(option) for option in raw_options)
        default = validate_reasoning_effort(raw_default)
    except ValueError:
        raise ValueError("model reasoning control contains an invalid value") from None
    if default is None or any(option is None for option in options):
        raise ValueError("model reasoning control cannot contain null values")
    return ModelReasoningControl(
        kind=cast(ReasoningControlKind, kind),
        options=cast(tuple[ReasoningEffort, ...], options),
        default=default,
    )


def reasoning_control_for_model(
    *,
    provider_slug: str,
    remote_model_id: str,
    capability_hints: Mapping[str, object],
) -> ModelReasoningControl | None:
    """Return the narrow control supported by one concrete provider model.

    Provider-supplied typed hints win. Z.ai overrides cover models that LiteLLM
    has not mapped yet. All other known providers use LiteLLM's model snapshot
    and provider adapter metadata instead of a locally duplicated model table.
    """

    explicit = _explicit_control(capability_hints.get("reasoning_control"))
    if explicit is not None:
        return explicit

    model = remote_model_id.strip().lower()
    if provider_slug == "zai":
        if model == "glm-5.3" or model.startswith("glm-5.3-"):
            return ModelReasoningControl(
                kind="effort",
                options=("low", "high", "max"),
                default="max",
            )
        if model == "glm-5-turbo" or model.startswith("glm-5-turbo-"):
            return _thinking_toggle()
        if model.startswith(("glm-4.5", "glm-4.6", "glm-4.7", "glm-5", "glm-5v")):
            return _thinking_toggle()

    litellm_control = _litellm_control(
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
        capability_hints=capability_hints,
    )
    if litellm_control is not None:
        return litellm_control

    supported = capability_hints.get("supported_parameters")
    if isinstance(supported, list) and all(isinstance(item, str) for item in supported):
        if "reasoning_effort" in supported:
            return ModelReasoningControl(
                kind="effort",
                options=_BASE_EFFORTS,
                default="medium",
            )
        if "thinking" in supported:
            return _thinking_toggle()
    return None


def _litellm_control(
    *,
    provider_slug: str,
    remote_model_id: str,
    capability_hints: Mapping[str, object],
) -> ModelReasoningControl | None:
    provider = _LITELLM_PROVIDERS.get(provider_slug)
    if provider is None:
        return None

    supported_parameters = _supported_parameters(
        model=remote_model_id,
        provider=provider,
    )
    provider_parameters = capability_hints.get("supported_parameters")
    if isinstance(provider_parameters, list) and all(
        isinstance(item, str) for item in provider_parameters
    ):
        supported_parameters.update(provider_parameters)

    metadata = _litellm_model_metadata(
        model=remote_model_id,
        provider=provider,
    )
    supports_reasoning = (
        metadata.get("supports_reasoning") is True
        or _litellm_supports_reasoning(model=remote_model_id, provider=provider)
        or (
            isinstance(provider_parameters, list)
            and any(
                parameter in provider_parameters
                for parameter in ("reasoning_effort", "thinking")
            )
        )
    )
    if "reasoning_effort" in supported_parameters and supports_reasoning:
        options = _reasoning_effort_options(
            model=remote_model_id,
            provider=provider,
            metadata=metadata,
        )
        return ModelReasoningControl(
            kind="effort",
            options=options,
            default=_default_effort(options),
        )
    if "thinking" in supported_parameters and supports_reasoning:
        return _thinking_toggle()
    return None


def _supported_parameters(*, model: str, provider: str) -> set[str]:
    try:
        supported = litellm.get_supported_openai_params(
            model=model,
            custom_llm_provider=provider,
        )
    except Exception:
        return set()
    if not isinstance(supported, list):
        return set()
    return {item for item in supported if isinstance(item, str)}


def _litellm_supports_reasoning(*, model: str, provider: str) -> bool:
    try:
        return litellm.supports_reasoning(
            model=model,
            custom_llm_provider=provider,
        )
    except Exception:
        return False


def _litellm_model_metadata(*, model: str, provider: str) -> Mapping[str, object]:
    model_cost = litellm.model_cost
    candidates = (f"{provider}/{model}", model)
    for candidate in candidates:
        value = model_cost.get(candidate)
        if isinstance(value, Mapping):
            return value

    casefolded_candidates = {candidate.casefold() for candidate in candidates}
    for key, value in model_cost.items():
        if (
            isinstance(key, str)
            and key.casefold() in casefolded_candidates
            and isinstance(value, Mapping)
        ):
            return value
    return {}


def _reasoning_effort_options(
    *,
    model: str,
    provider: str,
    metadata: Mapping[str, object],
) -> tuple[ReasoningEffort, ...]:
    special = {effort: metadata.get(flag) for effort, flag in _SPECIAL_EFFORT_FLAGS}
    options: list[ReasoningEffort] = []

    if special["none"] is True or provider == "anthropic":
        options.append("none")
    if special["minimal"] is True or (
        provider == "anthropic"
        or (_is_openai_gpt5(model, provider) and special["minimal"] is not False)
    ):
        options.append("minimal")

    if metadata.get("supports_low_reasoning_effort") is not False:
        options.append("low")
    options.extend(("medium", "high"))

    for effort in ("xhigh", "max"):
        if special[effort] is True:
            options.append(effort)
    return tuple(options)


def _is_openai_gpt5(model: str, provider: str) -> bool:
    if provider != "openai":
        return False
    bare_model = model.rsplit("/", 1)[-1].lower()
    return (
        bare_model == "gpt-5"
        or bare_model.startswith("gpt-5-")
        or bare_model.startswith("gpt-5.")
    )


def _default_effort(options: tuple[ReasoningEffort, ...]) -> ReasoningEffort:
    for effort in ("medium", "high", "low", "minimal", "none", "xhigh", "max"):
        if effort in options:
            return effort
    raise ValueError("Reasoning effort options must be nonempty.")


def _thinking_toggle() -> ModelReasoningControl:
    return ModelReasoningControl(
        kind="toggle",
        options=("none", "default"),
        default="default",
    )


def _explicit_control(value: object) -> ModelReasoningControl | None:
    if not isinstance(value, Mapping):
        return None
    kind = value.get("kind")
    raw_options = value.get("options")
    raw_default = value.get("default")
    if kind not in {"effort", "toggle"} or not isinstance(raw_options, list):
        return None
    try:
        validated_options: list[ReasoningEffort] = []
        for option in raw_options:
            validated_option = validate_reasoning_effort(option)
            if validated_option is None:
                return None
            validated_options.append(validated_option)
        options = tuple(validated_options)
        default = validate_reasoning_effort(raw_default)
    except ValueError:
        return None
    if default is None:
        return None
    try:
        return ModelReasoningControl(
            kind=kind,
            options=options,
            default=default,
        )
    except ValueError:
        return None


__all__ = [
    "ModelExecutionFactsV1",
    "ModelReasoningControl",
    "freeze_model_execution_facts",
    "reasoning_control_for_model",
    "reasoning_control_from_execution_facts",
]
