from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .resolver import ReferenceResolverStatementPayload


@dataclass(slots=True, frozen=True)
class UnresolvedReferenceRecord:
    part_file: str | None
    part_statement_index: int | None
    index: int | None
    raw: str | None
    target: str | None
    resolution_method: str | None
    resolution_confidence: str | None
    candidate_resolutions: list[dict[str, Any]] | None

    @classmethod
    def from_payload(
        cls, statement: dict[str, Any], ref_copy: dict[str, Any]
    ) -> UnresolvedReferenceRecord:
        return cls(
            part_file=statement.get("part_file"),
            part_statement_index=statement.get("part_statement_index"),
            index=statement.get("index"),
            raw=ref_copy.get("raw"),
            target=ref_copy.get("target"),
            resolution_method=ref_copy.get("resolution_method"),
            resolution_confidence=ref_copy.get("resolution_confidence"),
            candidate_resolutions=ref_copy.get("candidate_resolutions"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "part_file": self.part_file,
            "part_statement_index": self.part_statement_index,
            "index": self.index,
            "raw": self.raw,
            "target": self.target,
            "resolution_method": self.resolution_method,
            "resolution_confidence": self.resolution_confidence,
            "candidate_resolutions": self.candidate_resolutions,
        }


@dataclass(slots=True, frozen=True)
class ReferenceResolutionResult:
    stats: dict[str, Any]
    unresolved: list[UnresolvedReferenceRecord]
    statements: list[ReferenceResolverStatementPayload]
