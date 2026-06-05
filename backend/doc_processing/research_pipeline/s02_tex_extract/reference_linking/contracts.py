from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ....latex_utils.references.mention_contracts import ReferenceMention


ReferenceTargetKind = Literal[
    "statement",
    "equation",
    "bibliography",
    "label",
    "non_math",
]
ReferenceResolutionStatus = Literal["linked", "unlinked", "out_of_scope"]


@dataclass(frozen=True, slots=True)
class ReferenceTarget:
    target_kind: ReferenceTargetKind
    index: int
    statement_index: int | None = None
    label: str | None = None
    locator: str | None = None
    display_text: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReferenceResolutionResult:
    mention: ReferenceMention
    status: ReferenceResolutionStatus
    target: ReferenceTarget | None = None
    reason: str | None = None
    candidate_count: int = 0
    candidate_targets: tuple[ReferenceTarget, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


__all__ = [
    "ReferenceResolutionResult",
    "ReferenceResolutionStatus",
    "ReferenceTarget",
    "ReferenceTargetKind",
]
