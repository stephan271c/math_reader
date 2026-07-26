from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .stats import ResolutionStats

if TYPE_CHECKING:
    from .contracts import InternalReferenceResolverStatementPayload


@dataclass(slots=True, frozen=True)
class UnresolvedReferenceRecord:
    """Small diagnostic shape for unresolved absolute references."""

    index: int | None
    raw: str | None
    target: str | None
    resolution_method: str | None
    resolution_confidence: str | None
    candidate_resolutions: list[dict[str, Any]] | None

    @classmethod
    def from_payload(
        cls, statement: Mapping[str, Any], ref_copy: Mapping[str, Any]
    ) -> UnresolvedReferenceRecord:
        return cls(
            index=statement.get("index"),
            raw=ref_copy.get("raw"),
            target=ref_copy.get("target"),
            resolution_method=ref_copy.get("resolution_method"),
            resolution_confidence=ref_copy.get("resolution_confidence"),
            candidate_resolutions=ref_copy.get("candidate_resolutions"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "raw": self.raw,
            "target": self.target,
            "resolution_method": self.resolution_method,
            "resolution_confidence": self.resolution_confidence,
            "candidate_resolutions": self.candidate_resolutions,
        }


@dataclass(slots=True, frozen=True)
class ReferenceResolutionResult:
    """In-memory result returned by resolver entry points before summary rendering."""

    stats: ResolutionStats
    unresolved: list[UnresolvedReferenceRecord]
    statements: list[InternalReferenceResolverStatementPayload]
