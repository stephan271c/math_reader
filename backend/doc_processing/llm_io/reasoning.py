"""Closed reasoning-effort contract shared by LLM admission and construction."""

from __future__ import annotations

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


__all__ = [
    "REASONING_EFFORT_VALUES",
    "ReasoningEffort",
    "validate_reasoning_effort",
]
