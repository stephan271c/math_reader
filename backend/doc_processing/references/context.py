from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from doc_processing.layout.artifacts.bbox_index import DocumentBboxIndex
from doc_processing.matching.content import PreparedStatementContent

from .contracts import InternalReferenceResolverStatementPayload

StatementRegistryNamespace = Literal["author_label", "system_number"]


@dataclass(slots=True)
class OcrOwnershipPreparationCounts:
    """Deterministic work performed while preparing OCR ownership indexes."""

    statements_scanned: int = 0
    regions_scanned: int = 0
    block_overlap_checks: int = 0
    ownership_links: int = 0


@dataclass(frozen=True, slots=True)
class StatementIdentityIndexes:
    """Disjoint statement-name indexes with explicit query provenance."""

    author_labels: dict[tuple[str, str], tuple[int, ...]]
    system_numbers: dict[tuple[str, str], tuple[int, ...]]

    def candidates(
        self,
        *,
        namespace: StatementRegistryNamespace,
        statement_type: str,
        label: str,
    ) -> tuple[int, ...]:
        registry = (
            self.author_labels if namespace == "author_label" else self.system_numbers
        )
        return registry.get((statement_type, label), ())


@dataclass(slots=True)
class AbsoluteReferenceWorkCounts:
    """Deterministic request-local work counts for candidate equivalence."""

    prepared_content_builds: int = 0
    semantic_pair_evaluations: int = 0
    semantic_pair_cache_hits: int = 0
    semantic_cluster_builds: int = 0
    semantic_cluster_cache_hits: int = 0


@dataclass(slots=True)
class ResolutionContext:
    """Shared resolver state built once per document traversal.

    Name indexes are keyed by normalized labels, while ``anchor_cache`` is a
    per-statement memo for expensive bbox anchor searches during equation linking.
    """

    statements: Sequence[InternalReferenceResolverStatementPayload]
    statement_by_index: dict[int, InternalReferenceResolverStatementPayload]
    statement_identities: StatementIdentityIndexes
    equation_statement_registry: dict[str, list[int]]
    bbox_index: DocumentBboxIndex | None
    statement_norms: dict[int, str]
    bbox_page_meta: dict[int, dict[str, float]] = field(default_factory=dict)
    anchor_cache: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    statement_block_positions: dict[int, frozenset[int]] = field(default_factory=dict)
    block_statement_owners: dict[int, tuple[int, ...]] = field(default_factory=dict)
    bbox_ownership_prepared: bool = False
    bbox_ownership_counts: OcrOwnershipPreparationCounts = field(
        default_factory=OcrOwnershipPreparationCounts
    )
    statement_content_cache: dict[int, PreparedStatementContent] = field(
        default_factory=dict
    )
    semantic_occurrence_cache: dict[tuple[int, int], bool] = field(default_factory=dict)
    semantic_cluster_cache: dict[tuple[int, ...], tuple[tuple[int, ...], ...]] = field(
        default_factory=dict
    )
    absolute_reference_work_counts: AbsoluteReferenceWorkCounts = field(
        default_factory=AbsoluteReferenceWorkCounts
    )

    def existing_statement_indices(
        self,
        statement_indices: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Validate remapped identities against the canonical statement index."""

        return tuple(
            index for index in statement_indices if index in self.statement_by_index
        )

    def prepared_statement_content(self, index: int) -> PreparedStatementContent:
        """Prepare one statement body at most once for absolute-reference scoring."""

        cached = self.statement_content_cache.get(index)
        if cached is not None:
            return cached
        statement = self.statement_by_index[index]
        prepared = PreparedStatementContent.from_text(
            str(statement.get("statement") or "")
        )
        self.statement_content_cache[index] = prepared
        self.absolute_reference_work_counts.prepared_content_builds += 1
        return prepared
