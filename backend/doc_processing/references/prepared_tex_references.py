"""Prepared indexes shared by TeX reference projection passes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_source_label_key,
)
from doc_processing.references.equation_locator import (
    canonical_equation_label,
    parse_equation_locator,
)
from doc_processing.reconciliation.contracts import ProofDecision, ReconciliationResult
from doc_processing.reconciliation.statement_identity import StatementIdentityDecision
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexReferenceMention,
    TexReferenceTarget,
    TexStatement,
)


def _mention_order_key(mention: TexReferenceMention) -> tuple[int, int, int, str]:
    position = mention.document_position
    if position is not None:
        return (
            position.segment_order,
            position.char_offset,
            position.source_occurrence,
            mention.mention_id,
        )
    return (10**9, mention.span.char_start, 0, mention.mention_id)


def _canonical_source_label(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return normalize_source_label_key(value)


def _canonical_display_number(value: object) -> str | None:
    return normalize_label_canonical(value) if isinstance(value, str) else None


def _canonical_equation_label(value: object) -> str | None:
    return canonical_equation_label(value) if isinstance(value, str) else None


@dataclass(frozen=True, slots=True)
class PreparedTexTargetFacts:
    """Canonical locator facts for one typed TeX reference target."""

    target: TexReferenceTarget
    source_label: str | None
    display_number: str | None
    equation_label: str | None


@dataclass(frozen=True, slots=True)
class PreparedTexMentionFacts:
    """One mention in include-expanded order with canonical equation locators."""

    mention: TexReferenceMention
    equation_labels: frozenset[str]


@dataclass(frozen=True, slots=True)
class PreparedTexStatementFacts:
    """Canonical theorem identity facts for one TeX statement."""

    statement: TexStatement
    canonical_type: str
    source_label: str | None
    display_number: str | None
    source_environment: str
    source_title: str | None
    display_type: str
    type_mapping: str


@dataclass(slots=True)
class TexReferencePreparationWork:
    """Deterministic preparation counts used by performance regressions."""

    mention_sorts: int = 1
    statement_map_builds: int = 1
    proof_map_builds: int = 1
    reconciliation_map_builds: int = 1
    target_map_builds: int = 1
    equation_reference_sources_prepared: int = 0
    equation_references_normalized: int = 0


@dataclass(slots=True)
class _EquationReferenceSourceIndex:
    references: list[dict[str, Any]]
    explicit_by_label: dict[str, list[dict[str, Any]]]
    corroborated_bare_by_label: dict[str, list[dict[str, Any]]]
    order_by_identity: dict[int, int]
    labels_by_identity: dict[int, set[str]]
    bare_label_by_identity: dict[int, str]


@dataclass(slots=True)
class PreparedTexReferenceView:
    """Prepare-once/query-many view of TeX and equation-reference evidence."""

    tex_result: TexExtractionResult
    reconciliation: ReconciliationResult
    mentions: tuple[PreparedTexMentionFacts, ...]
    statement_facts: tuple[PreparedTexStatementFacts, ...]
    statement_index_by_id: Mapping[str, int]
    proof_decision_by_id: Mapping[str, ProofDecision]
    final_index_by_tex_index: Mapping[int, int]
    identity_by_final_index: Mapping[int, StatementIdentityDecision]
    target_by_id: Mapping[str, PreparedTexTargetFacts]
    work: TexReferencePreparationWork
    _equation_sources: dict[int, _EquationReferenceSourceIndex] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )
    _equation_statements: Sequence[dict[str, Any]] | None = field(
        default=None,
        compare=False,
        repr=False,
    )

    def require_context(
        self,
        *,
        tex_result: TexExtractionResult,
        reconciliation: ReconciliationResult,
    ) -> None:
        """Reject reuse with a different extraction/reconciliation transaction."""

        if (
            tex_result is not self.tex_result
            or reconciliation is not self.reconciliation
        ):
            raise ValueError(
                "prepared TeX reference view belongs to a different transaction"
            )

    def prepare_equation_reference_sources(
        self,
        statements: Sequence[dict[str, Any]],
        source_indexes: set[int],
    ) -> None:
        """Index each relevant source's equation references exactly once."""

        if self._equation_statements is None:
            self._equation_statements = statements
        elif statements is not self._equation_statements:
            raise ValueError(
                "prepared TeX equation references belong to a different payload"
            )

        for source_index in sorted(source_indexes):
            if source_index in self._equation_sources:
                continue
            if not 0 <= source_index < len(statements):
                continue
            references = statements[source_index].get("references")
            if not isinstance(references, list):
                raise ValueError("reconciled statement references must be a list")
            typed_references = [
                reference for reference in references if isinstance(reference, dict)
            ]
            source = _EquationReferenceSourceIndex(
                references=typed_references,
                explicit_by_label={},
                corroborated_bare_by_label={},
                order_by_identity={},
                labels_by_identity={},
                bare_label_by_identity={},
            )
            self._equation_sources[source_index] = source
            self.work.equation_reference_sources_prepared += 1
            for reference in typed_references:
                self._index_equation_reference(source, reference)

    def matching_equation_references(
        self,
        source_index: int,
        labels: frozenset[str] | set[str],
    ) -> list[dict[str, Any]]:
        """Return source-order references matching explicit or corroborated labels."""

        source = self._equation_sources[source_index]
        matches_by_identity: dict[int, dict[str, Any]] = {}
        for label in labels:
            for reference in source.explicit_by_label.get(label, ()):
                matches_by_identity[id(reference)] = reference
            for reference in source.corroborated_bare_by_label.get(label, ()):
                matches_by_identity[id(reference)] = reference
        return sorted(
            matches_by_identity.values(),
            key=lambda reference: source.order_by_identity[id(reference)],
        )

    def register_equation_reference_labels(
        self,
        source_index: int,
        reference: dict[str, Any],
        labels: frozenset[str] | set[str],
    ) -> None:
        """Add known canonical labels without renormalizing the reference."""

        source = self._equation_sources[source_index]
        identity = id(reference)
        if identity not in source.order_by_identity:
            source.references.append(reference)
            source.order_by_identity[identity] = len(source.order_by_identity)
        for label in labels:
            indexed = source.explicit_by_label.setdefault(label, [])
            if all(id(item) != identity for item in indexed):
                indexed.append(reference)
        source.labels_by_identity.setdefault(identity, set()).update(labels)

    def equation_labels_for_reference(
        self,
        source_index: int,
        reference: dict[str, Any],
        *,
        corroborating_labels: frozenset[str] | set[str] = frozenset(),
    ) -> set[str]:
        """Return cached labels, admitting a bare locator only when corroborated."""

        source = self._equation_sources[source_index]
        identity = id(reference)
        labels = set(source.labels_by_identity.get(identity, ()))
        bare_label = source.bare_label_by_identity.get(identity)
        if bare_label is not None and bare_label in corroborating_labels:
            labels.add(bare_label)
        return labels

    def _index_equation_reference(
        self,
        source: _EquationReferenceSourceIndex,
        reference: dict[str, Any],
    ) -> None:
        identity = id(reference)
        source.order_by_identity.setdefault(identity, len(source.order_by_identity))
        self.work.equation_references_normalized += 1

        explicit_labels: set[str] = set()
        raw_labels = reference.get("equation_labels")
        if isinstance(raw_labels, list):
            explicit_labels.update(
                label
                for raw_label in raw_labels
                if (label := canonical_equation_label(raw_label)) is not None
            )
        locator = parse_equation_locator(
            reference.get("raw"),
            equation_typed=reference.get("equation_reference") is True,
        )
        if locator is not None:
            explicit_labels.add(locator.canonical_label)
        for label in explicit_labels:
            source.explicit_by_label.setdefault(label, []).append(reference)
        source.labels_by_identity[identity] = explicit_labels

        if locator is None:
            bare_label = canonical_equation_label(reference.get("raw"))
            if bare_label is not None:
                source.bare_label_by_identity[identity] = bare_label
                source.corroborated_bare_by_label.setdefault(bare_label, []).append(
                    reference
                )


def prepare_tex_reference_view(
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
) -> PreparedTexReferenceView:
    """Build the ordered TeX mention and canonical locator state once."""

    target_facts = {
        target.target_id: PreparedTexTargetFacts(
            target=target,
            source_label=_canonical_source_label(target.latex_label),
            display_number=_canonical_display_number(target.display_number),
            equation_label=_canonical_equation_label(target.display_number),
        )
        for target in tex_result.reference_targets
    }
    statement_facts = tuple(
        PreparedTexStatementFacts(
            statement=statement,
            canonical_type=statement.canonical_type,
            source_label=_canonical_source_label(statement.latex_label),
            display_number=_canonical_display_number(statement.display_number),
            source_environment=statement.source_environment
            or statement.environment_name,
            source_title=statement.source_title,
            display_type=statement.display_type or statement.environment_name,
            type_mapping=statement.type_mapping,
        )
        for statement in tex_result.statements
    )
    mentions: list[PreparedTexMentionFacts] = []
    for mention in sorted(tex_result.reference_mentions, key=_mention_order_key):
        equation_labels = {
            label
            for raw_label in mention.equation_labels
            if (label := canonical_equation_label(raw_label)) is not None
        }
        if mention.resolution_status == "linked" and mention.target_ids:
            target = target_facts[mention.target_ids[0]]
            if target.equation_label is not None:
                equation_labels.add(target.equation_label)
        mentions.append(
            PreparedTexMentionFacts(
                mention=mention,
                equation_labels=frozenset(equation_labels),
            )
        )

    return PreparedTexReferenceView(
        tex_result=tex_result,
        reconciliation=reconciliation,
        mentions=tuple(mentions),
        statement_facts=statement_facts,
        statement_index_by_id=MappingProxyType(
            {
                statement.tex_id: index
                for index, statement in enumerate(tex_result.statements)
            }
        ),
        proof_decision_by_id=MappingProxyType(
            {decision.proof_id: decision for decision in reconciliation.proof_decisions}
        ),
        final_index_by_tex_index=MappingProxyType(
            dict(reconciliation.tex_to_final_index)
        ),
        identity_by_final_index=MappingProxyType(
            {
                index: identity
                for index, identity in enumerate(
                    reconciliation.statement_identity_decisions
                )
            }
        ),
        target_by_id=MappingProxyType(target_facts),
        work=TexReferencePreparationWork(),
    )


__all__ = [
    "PreparedTexMentionFacts",
    "PreparedTexReferenceView",
    "PreparedTexStatementFacts",
    "PreparedTexTargetFacts",
    "TexReferencePreparationWork",
    "prepare_tex_reference_view",
]
