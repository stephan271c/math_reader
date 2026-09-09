"""Typed reference targets and conservative resolution results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..contracts import TexReferenceTarget

from .mention_contracts import ReferenceMention


ReferenceResolutionStatus = Literal["linked", "unlinked", "out_of_scope"]
REFERENCE_RESOLUTION_STATUSES = {"linked", "unlinked", "out_of_scope"}


@dataclass(frozen=True, slots=True)
class TexMentionResolution:
    """Resolution status and candidate evidence for one TeX reference mention."""

    mention: ReferenceMention
    status: ReferenceResolutionStatus
    target: TexReferenceTarget | None = None
    reason: str | None = None
    candidate_count: int = 0
    candidate_targets: tuple[TexReferenceTarget, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def linked(
        cls,
        mention: ReferenceMention,
        target: TexReferenceTarget,
        *,
        reason: str = "resolved",
        candidates: Sequence[TexReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TexMentionResolution:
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
        candidates: Sequence[TexReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TexMentionResolution:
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
        candidates: Sequence[TexReferenceTarget] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TexMentionResolution:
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
        candidates: Sequence[TexReferenceTarget],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> TexMentionResolution:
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
        candidates: Sequence[TexReferenceTarget],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> TexMentionResolution | None:
        semantic_groups: dict[str, TexReferenceTarget] = {}
        grouped: list[TexReferenceTarget] = []
        for candidate in candidates:
            if candidate.semantic_id is None:
                grouped.append(candidate)
                continue
            if candidate.semantic_id not in semantic_groups:
                semantic_groups[candidate.semantic_id] = candidate
                grouped.append(candidate)
        candidates = tuple(grouped)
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
    "TexMentionResolution",
    "ReferenceResolutionStatus",
]
