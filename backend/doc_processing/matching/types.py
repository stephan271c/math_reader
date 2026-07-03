from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True, slots=True)
class MatchScores:
    """Comparable fuzzy-match metrics shared by layout and statement matching."""

    token_set_ratio: float
    token_ratio: float
    partial_ratio: float
    composite: float
    len_ratio: float
    token_recall: float
    token_precision: float

    def as_dict(self, precision: int = 4) -> dict[str, float]:
        return {
            field.name: round(getattr(self, field.name), precision)
            for field in fields(self)
        }

    @staticmethod
    def perfect() -> "MatchScores":
        return MatchScores(100.0, 100.0, 100.0, 100.0, 1.0, 1.0, 1.0)
