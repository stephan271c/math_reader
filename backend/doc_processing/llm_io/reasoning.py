"""Closed reasoning-effort contract shared by LLM admission and construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast


ReasoningEffort = Literal[
    "default",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
]
ReasoningControlKind = Literal["effort", "toggle"]
REASONING_EFFORT_VALUES = frozenset(
    {"default", "none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def validate_reasoning_effort(value: object | None) -> ReasoningEffort | None:
    """Admit one closed reasoning-effort value at configuration boundaries."""

    if value is None:
        return None
    if not isinstance(value, str) or value not in REASONING_EFFORT_VALUES:
        allowed = ", ".join(sorted(REASONING_EFFORT_VALUES))
        raise ValueError(
            f"Unsupported reasoning effort: {value!r}. Expected one of: {allowed}."
        )
    return cast(ReasoningEffort, value)


@dataclass(frozen=True, slots=True)
class NormalizedReasoningControl:
    """Effective provider request facts for one admitted reasoning selection."""

    reasoning_effort: ReasoningEffort | None
    thinking_mode: Literal["enabled", "disabled"] | None


def normalize_reasoning_control(
    *,
    reasoning_effort: object | None,
    control_kind: ReasoningControlKind | None,
    thinking_enabled: bool = False,
) -> NormalizedReasoningControl:
    """Keep graded effort and thinking-toggle meanings distinct."""

    effort = validate_reasoning_effort(reasoning_effort)
    if control_kind == "toggle":
        if effort not in {"none", "default"}:
            raise ValueError("Thinking toggles require 'none' or 'default'.")
        return NormalizedReasoningControl(
            reasoning_effort=None,
            thinking_mode="disabled" if effort == "none" else "enabled",
        )

    return NormalizedReasoningControl(
        reasoning_effort=effort if effort not in {None, "default"} else None,
        thinking_mode=(
            "enabled"
            if effort == "default" or (effort != "none" and thinking_enabled)
            else None
        ),
    )


__all__ = [
    "NormalizedReasoningControl",
    "REASONING_EFFORT_VALUES",
    "ReasoningControlKind",
    "ReasoningEffort",
    "normalize_reasoning_control",
    "validate_reasoning_effort",
]
