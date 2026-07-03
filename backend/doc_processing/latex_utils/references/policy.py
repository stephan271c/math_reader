"""Reference extraction policy configuration.

The ``gold`` profile defaults to guarded textual parsing and math-only labels;
``legacy`` keeps broader historical behavior for compatibility comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TextualAbsoluteMode = Literal["guarded", "legacy", "off"]


@dataclass(frozen=True)
class ReferencePolicy:
    """Runtime switches that decide which low-confidence references are admitted."""

    profile: Literal["gold", "legacy"] = "gold"
    enable_bracket_citations: bool = False
    textual_absolute_mode: TextualAbsoluteMode = "guarded"
    reference_scope: Literal["math", "all"] = "math"
    suppress_low_confidence_textual_unlinked: bool = False


def _parse_textual_absolute_mode(value: str) -> TextualAbsoluteMode:
    if value == "guarded":
        return "guarded"
    if value == "legacy":
        return "legacy"
    if value == "off":
        return "off"
    raise ValueError(f"Unsupported textual absolute mode: {value}")


def build_reference_policy(
    profile: str,
    *,
    enable_bracket_citations: bool,
    textual_absolute_mode: str | None,
    reference_scope: str | None = None,
    suppress_low_confidence_textual_unlinked: bool = False,
) -> ReferencePolicy:
    """Build the effective extraction policy from profile defaults and overrides."""
    if profile == "legacy":
        effective_brackets = True
        effective_textual_mode: TextualAbsoluteMode = "legacy"
    else:
        effective_brackets = False
        effective_textual_mode = "guarded"

    if profile == "gold" and enable_bracket_citations:
        effective_brackets = True

    if textual_absolute_mode is not None:
        effective_textual_mode = _parse_textual_absolute_mode(textual_absolute_mode)

    effective_reference_scope: Literal["math", "all"] = "math"
    if reference_scope is not None:
        if reference_scope not in {"math", "all"}:
            raise ValueError(f"Unsupported reference scope: {reference_scope}")
        effective_reference_scope = "all" if reference_scope == "all" else "math"

    return ReferencePolicy(
        profile="legacy" if profile == "legacy" else "gold",
        enable_bracket_citations=effective_brackets,
        textual_absolute_mode=effective_textual_mode,
        reference_scope=effective_reference_scope,
        suppress_low_confidence_textual_unlinked=suppress_low_confidence_textual_unlinked,
    )


__all__ = [
    "ReferencePolicy",
    "build_reference_policy",
]
