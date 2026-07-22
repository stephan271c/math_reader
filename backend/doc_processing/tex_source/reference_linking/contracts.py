"""Typed reference targets and conservative resolution results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .mention_contracts import ReferenceMention


ReferenceTargetKind = Literal[
    "statement", "equation", "bibliography", "label", "non_math"
]
ReferenceResolutionStatus = Literal["linked", "unlinked", "out_of_scope"]
REFERENCE_TARGET_KINDS = {"statement", "equation", "bibliography", "label", "non_math"}
REFERENCE_RESOLUTION_STATUSES = {"linked", "unlinked", "out_of_scope"}


@dataclass(frozen=True, slots=True)
class ReferenceTarget:
    target_kind: ReferenceTargetKind
    index: int
    statement_index: int | None = None
    label: str | None = None
    locator: str | None = None
    display_text: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target_kind not in REFERENCE_TARGET_KINDS:
            raise ValueError(f"unknown reference target kind: {self.target_kind!r}")


@dataclass(frozen=True, slots=True)
class ReferenceResolutionResult:
    mention: ReferenceMention
    status: ReferenceResolutionStatus
    target: ReferenceTarget | None = None
    reason: str | None = None
    candidate_count: int = 0
    candidate_targets: tuple[ReferenceTarget, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def linked(
        cls,
        mention: ReferenceMention,
        target: ReferenceTarget,
        *,
        reason: str = "resolved",
        candidates: Sequence[ReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        candidate_targets = (target,) if candidates is None else tuple(candidates)
        return cls(
            mention=mention,
            status="linked",
            target=target,
            reason=reason,
            candidate_count=len(candidate_targets),
            candidate_targets=candidate_targets,
            metadata=metadata or {},
        )

    @classmethod
    def unlinked(
        cls,
        mention: ReferenceMention,
        *,
        reason: str,
        candidates: Sequence[ReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        candidate_targets = tuple(candidates or ())
        return cls(
            mention=mention,
            status="unlinked",
            reason=reason,
            candidate_count=len(candidate_targets),
            candidate_targets=candidate_targets,
            metadata=metadata or {},
        )

    @classmethod
    def out_of_scope(
        cls,
        mention: ReferenceMention,
        *,
        reason: str = "out_of_scope",
        candidates: Sequence[ReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        candidate_targets = tuple(candidates or ())
        return cls(
            mention=mention,
            status="out_of_scope",
            reason=reason,
            candidate_count=len(candidate_targets),
            candidate_targets=candidate_targets,
            metadata=metadata or {},
        )

    @classmethod
    def ambiguous(
        cls,
        mention: ReferenceMention,
        candidates: Sequence[ReferenceTarget],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult:
        if len(candidates) < 2:
            raise ValueError(
                "ambiguous reference resolution requires at least two candidates"
            )
        return cls.unlinked(
            mention,
            reason="ambiguous",
            candidates=candidates,
            metadata=metadata,
        )

    @classmethod
    def choose(
        cls,
        mention: ReferenceMention,
        candidates: Sequence[ReferenceTarget],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReferenceResolutionResult | None:
        if len(candidates) == 1:
            return cls.linked(mention, candidates[0], metadata=metadata)
        if len(candidates) > 1:
            return cls.ambiguous(mention, candidates, metadata=metadata)
        return None

    def __post_init__(self) -> None:
        if self.status not in REFERENCE_RESOLUTION_STATUSES:
            raise ValueError(f"unknown reference resolution status: {self.status!r}")
        if self.candidate_count < 0:
            raise ValueError("reference candidate count cannot be negative")
        if self.candidate_count != len(self.candidate_targets):
            raise ValueError("reference candidate count must match candidate targets")
        if self.status == "linked":
            if self.target is None:
                raise ValueError("linked reference resolution requires a target")
            if self.candidate_count == 0 or self.target not in self.candidate_targets:
                raise ValueError("linked target must occur in the candidate targets")
        elif self.target is not None:
            raise ValueError("unlinked reference resolution cannot have a target")


__all__ = [
    "REFERENCE_RESOLUTION_STATUSES",
    "REFERENCE_TARGET_KINDS",
    "ReferenceResolutionResult",
    "ReferenceResolutionStatus",
    "ReferenceTarget",
    "ReferenceTargetKind",
]
