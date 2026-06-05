from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from doc_processing.extraction.contracts import FlattenedStatementPayload


@dataclass(slots=True)
class ResolutionContext:
    statements: Sequence[FlattenedStatementPayload]
    registry: dict[tuple[str, str], list[int]]
    equation_statement_registry: dict[str, list[int]]
    bbox_index: dict[str, Any] | None
    statement_norms: dict[int, str]
    anchor_cache: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
