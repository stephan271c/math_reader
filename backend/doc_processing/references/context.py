from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from doc_processing.layout.bbox_index import DocumentBboxIndex

from .contracts import InternalReferenceResolverStatementPayload


@dataclass(slots=True)
class ResolutionContext:
    """Shared resolver state built once per document traversal.

    Registries are keyed by normalized labels, while ``anchor_cache`` is a
    per-statement memo for expensive bbox anchor searches during equation linking.
    """

    statements: Sequence[InternalReferenceResolverStatementPayload]
    statement_by_index: dict[int, InternalReferenceResolverStatementPayload]
    registry: dict[tuple[str, str], list[int]]
    equation_statement_registry: dict[str, list[int]]
    bbox_index: DocumentBboxIndex | None
    statement_norms: dict[int, str]
    anchor_cache: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
