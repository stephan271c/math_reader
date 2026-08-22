"""Canonical adapter request inputs that govern native continuation reuse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from doc_processing.llm_io.reasoning import (
    ReasoningControlKind,
    normalize_reasoning_control,
    validate_reasoning_effort,
)

_LITELLM_ADAPTER_COMPATIBILITY_VERSION = 2
_OPENROUTER_ADAPTER_COMPATIBILITY_VERSION = 2
_ZAI_ADAPTER_COMPATIBILITY_VERSION = 1


class ModelAdapterCompatibility(BaseModel):
    """Secret-free effective request facts relevant to native continuation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_family: Annotated[StrictStr, Field(min_length=1, max_length=64)]
    adapter_version: Annotated[StrictInt, Field(ge=1, le=65535)]
    reasoning_effort: Annotated[StrictStr, Field(min_length=1, max_length=32)] | None
    thinking_mode: Literal["enabled", "disabled"] | None
    preserve_thinking: bool


@dataclass(frozen=True, slots=True)
class NormalizedModelAdapterRequest:
    """One normalized request contract shared by construction and provenance."""

    compatibility: ModelAdapterCompatibility

    def litellm_model_kwargs(self) -> dict[str, object]:
        compatibility = self.compatibility
        if compatibility.adapter_family == "zai":
            raise ValueError("Z.ai request options are not LiteLLM model kwargs.")
        kwargs: dict[str, object] = {}
        if compatibility.reasoning_effort is not None:
            kwargs["reasoning_effort"] = compatibility.reasoning_effort
        if compatibility.thinking_mode is not None:
            kwargs["thinking"] = {"type": compatibility.thinking_mode}
        return kwargs

    def zai_extra_body(self) -> dict[str, object]:
        compatibility = self.compatibility
        if compatibility.adapter_family != "zai":
            raise ValueError("Only Z.ai adapters have Z.ai request options.")
        thinking: dict[str, object] = {"type": compatibility.thinking_mode}
        if compatibility.preserve_thinking:
            thinking["clear_thinking"] = False
        body: dict[str, object] = {"thinking": thinking}
        if compatibility.reasoning_effort is not None:
            body["reasoning_effort"] = compatibility.reasoning_effort
        return body


def effective_adapter_family(
    *,
    adapter_family: str,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> str:
    """Resolve the protocol family selected by the concrete model boundary."""

    family = _normalized_family(adapter_family)
    provider_family = _normalized_family(provider) if provider is not None else family
    hostname = urlparse(base_url or "").hostname or ""
    if (
        family == "zai"
        or provider_family == "zai"
        or hostname == "z.ai"
        or hostname.endswith(".z.ai")
    ):
        return "zai"
    if (
        family == "openrouter"
        or provider_family == "openrouter"
        or (model or "").startswith("openrouter/")
        or hostname == "openrouter.ai"
        or hostname.endswith(".openrouter.ai")
    ):
        return "openrouter"
    return family


def normalize_model_adapter_request(
    *,
    adapter_family: str,
    reasoning_effort: str | None,
    reasoning_control_kind: ReasoningControlKind | None = None,
    thinking_enabled: bool,
) -> NormalizedModelAdapterRequest:
    """Normalize only inputs that affect adapter-native continuation metadata."""

    family = _normalized_family(adapter_family)
    effort = validate_reasoning_effort(reasoning_effort)
    reasoning = normalize_reasoning_control(
        reasoning_effort=effort,
        control_kind=reasoning_control_kind,
        thinking_enabled=thinking_enabled,
    )

    if family == "zai":
        if reasoning_control_kind == "toggle":
            assert reasoning.thinking_mode is not None
            thinking_mode = reasoning.thinking_mode
            zai_reasoning_effort = None
        elif reasoning_control_kind == "effort":
            thinking_mode = "enabled"
            zai_reasoning_effort = reasoning.reasoning_effort
        else:
            thinking_mode = "disabled" if effort == "none" else "enabled"
            zai_reasoning_effort = (
                effort if effort not in {None, "default", "none"} else None
            )
        compatibility = ModelAdapterCompatibility(
            adapter_family=family,
            adapter_version=_ZAI_ADAPTER_COMPATIBILITY_VERSION,
            reasoning_effort=zai_reasoning_effort,
            thinking_mode=thinking_mode,
            preserve_thinking=thinking_mode == "enabled",
        )
    else:
        compatibility = ModelAdapterCompatibility(
            adapter_family=family,
            adapter_version=(
                _OPENROUTER_ADAPTER_COMPATIBILITY_VERSION
                if family == "openrouter"
                else _LITELLM_ADAPTER_COMPATIBILITY_VERSION
            ),
            reasoning_effort=reasoning.reasoning_effort,
            thinking_mode=reasoning.thinking_mode,
            preserve_thinking=False,
        )
    return NormalizedModelAdapterRequest(compatibility=compatibility)


def _normalized_family(value: str) -> str:
    family = value.strip().lower().replace("-", "_")
    if family == "custom_openai":
        return "openai_compatible"
    if not family:
        raise ValueError("Model adapter family must be nonblank.")
    return family


__all__ = [
    "ModelAdapterCompatibility",
    "NormalizedModelAdapterRequest",
    "effective_adapter_family",
    "normalize_model_adapter_request",
]
