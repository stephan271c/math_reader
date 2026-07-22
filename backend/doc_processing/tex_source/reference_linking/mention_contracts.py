"""Typed reference mention facts consumed by the canonical resolver."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


ReferenceMentionKind = Literal["absolute", "semantic", "unknown"]


@dataclass(frozen=True, slots=True)
class ReferenceMention:
    raw_text: str
    kind: ReferenceMentionKind
    ref_type: str | None = None
    locator: str | None = None
    label: str | None = None
    command: str | None = None
    citation: str | None = None
    citation_items: tuple[str, ...] = ()
    equation_labels: tuple[str, ...] = ()
    confidence_tier: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


__all__ = ["ReferenceMention", "ReferenceMentionKind"]
