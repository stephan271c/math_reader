"""Build exact TeX theorem edges, then merge them into resolved references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_reference_label_canonical,
    normalize_source_label_key,
    normalize_type,
)
from doc_processing.references.equation_locator import canonical_equation_label
from doc_processing.references.equation_locator import parse_equation_locator
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexReferenceMention,
)

from .contracts import (
    InternalReferenceResolverStatementPayload,
)
from .resolved_graph import (
    CanonicalStatementTarget,
    ResolvedReferenceEntry,
    ResolvedReferenceGraph,
)


TexEdgeDecisionKind = Literal[
    "corroborated",
    "corrected",
    "projected",
    "ambiguous_locator_appended",
    "self_target",
    "non_statement_target",
    "equation_target_retained",
    "source_absent",
    "target_absent",
    "orphaned",
    "ambiguous",
    "proof_not_accepted",
]


@dataclass(frozen=True, slots=True)
class TexReferenceEdge:
    """One mapped theorem edge ready for payload-independent merging."""

    mention_id: str
    owner_kind: str
    source_tex_index: int
    target_tex_index: int
    source_final_index: int
    target_final_index: int
    raw_tex: str
    target_type: str
    target_label: str | None
    target_display_number: str | None

    def __post_init__(self) -> None:
        canonical_type = normalize_type(self.target_type)
        if canonical_type is None:
            raise ValueError("TeX reference edge has unknown target statement type")
        if self.target_type != canonical_type:
            raise ValueError("TeX reference edge target type must be canonical")
        for field_name, value in (
            ("target_label", self.target_label),
            ("target_display_number", self.target_display_number),
        ):
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"TeX reference edge {field_name} must be a string or null"
                )
        if not (
            normalize_reference_label_canonical(self.target_label)
            or normalize_reference_label_canonical(self.target_display_number)
        ):
            raise ValueError("TeX reference edge target requires a usable locator")


@dataclass(frozen=True, slots=True)
class TexEdgeDecision:
    """One final decision for a typed TeX reference mention."""

    mention_id: str
    owner_kind: str
    decision: TexEdgeDecisionKind
    source_tex_index: int | None = None
    target_tex_index: int | None = None
    source_final_index: int | None = None
    target_final_index: int | None = None
    target_kind: str | None = None
    reason: str | None = None


TexEdgeBuildItem = TexReferenceEdge | TexEdgeDecision


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionTotals:
    mentions_considered: int
    eligible_statement_edges: int
    corroborated_existing_edges: int
    newly_projected_edges: int
    conflicts: int
    self_targets_dropped: int
    non_statement_targets_dropped: int
    missing_or_excluded_targets: int
    equation_targets_retained: int = 0

    def __post_init__(self) -> None:
        for field_name, value in self.to_payload().items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"reference projection total {field_name} "
                    "must be a non-negative integer"
                )

    def to_payload(self) -> dict[str, int]:
        return {
            "mentions_considered": self.mentions_considered,
            "eligible_statement_edges": self.eligible_statement_edges,
            "corroborated_existing_edges": self.corroborated_existing_edges,
            "newly_projected_edges": self.newly_projected_edges,
            "conflicts": self.conflicts,
            "self_targets_dropped": self.self_targets_dropped,
            "non_statement_targets_dropped": self.non_statement_targets_dropped,
            "missing_or_excluded_targets": self.missing_or_excluded_targets,
            "equation_targets_retained": self.equation_targets_retained,
        }

    @classmethod
    def from_decisions(
        cls, decisions: Sequence[TexEdgeDecision]
    ) -> "TexReferenceProjectionTotals":
        counts = Counter(decision.decision for decision in decisions)
        eligible = {
            "corroborated",
            "corrected",
            "projected",
            "ambiguous_locator_appended",
        }
        return cls(
            mentions_considered=len(decisions),
            eligible_statement_edges=sum(counts[kind] for kind in eligible),
            corroborated_existing_edges=counts["corroborated"],
            newly_projected_edges=(
                counts["projected"] + counts["ambiguous_locator_appended"]
            ),
            conflicts=counts["corrected"] + counts["ambiguous_locator_appended"],
            self_targets_dropped=counts["self_target"],
            non_statement_targets_dropped=counts["non_statement_target"],
            missing_or_excluded_targets=(
                counts["source_absent"] + counts["target_absent"]
            ),
            equation_targets_retained=counts["equation_target_retained"],
        )


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionResult:
    statements: tuple[InternalReferenceResolverStatementPayload, ...]
    decisions: tuple[TexEdgeDecision, ...]
    totals: TexReferenceProjectionTotals


@dataclass(frozen=True, slots=True)
class _TexReferenceGraphProjection:
    decisions: tuple[TexEdgeDecision, ...]
    totals: TexReferenceProjectionTotals


_ReferenceEntry = ResolvedReferenceEntry
_CanonicalStatementTarget = CanonicalStatementTarget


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


def _require_index(
    value: object,
    *,
    field: str,
    upper_bound: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < 0 or (upper_bound is not None and value >= upper_bound):
        raise ValueError(f"{field} is outside its valid range")
    return value


def _tex_equation_target_payload(
    *,
    mention: TexReferenceMention,
    target: Any,
    owner_final_index: int | None,
) -> dict[str, Any]:
    return {
        "mention_id": mention.mention_id,
        "target_id": target.target_id,
        "semantic_id": target.semantic_id,
        "source_label": normalize_source_label_key(target.latex_label),
        "display_label": canonical_equation_label(target.display_number),
        "owner_statement_id": target.statement_id,
        "owner_statement_index": owner_final_index,
        "provenance": target.provenance or "tex_source",
        "raw_tex": target.raw_tex,
        "content_excerpt": target.content_excerpt,
    }


def _reference_equation_labels(
    reference: Mapping[str, Any],
    *,
    corroborating_labels: set[str] | None = None,
) -> set[str]:
    labels: set[str] = set()
    raw_labels = reference.get("equation_labels")
    if isinstance(raw_labels, list):
        for raw_label in raw_labels:
            canonical = canonical_equation_label(raw_label)
            if canonical:
                labels.add(canonical)
    raw = reference.get("raw")
    locator = parse_equation_locator(
        raw,
        equation_typed=reference.get("equation_reference") is True,
    )
    if locator is not None:
        labels.add(locator.canonical_label)
    elif corroborating_labels:
        # A bare parenthetical becomes eligible only because this exact TeX/AUX
        # target independently corroborates its equation identity.
        canonical = canonical_equation_label(raw)
        if canonical in corroborating_labels:
            labels.add(canonical)
    return labels


def project_reconciled_tex_equation_evidence(
    statements: Sequence[dict[str, Any]],
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
) -> tuple[TexEdgeDecision, ...]:
    """Retain linked TeX equation identity/owner evidence before OCR resolution.

    Equation targets are projected onto the matching equation reference for their
    reconciled source statement. When extraction omitted the mention, a typed
    equation reference is appended so an exact TeX target is never discarded.
    This pass intentionally does not create theorem edges.
    """

    statement_index_by_id = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    proof_decisions = {
        decision.proof_id: decision for decision in reconciliation.proof_decisions
    }
    mapping = dict(reconciliation.tex_to_final_index)
    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    decisions: list[TexEdgeDecision] = []

    for mention in sorted(tex_result.reference_mentions, key=_mention_order_key):
        if mention.resolution_status != "linked" or not mention.target_ids:
            continue
        target = target_by_id[mention.target_ids[0]]
        if target.target_kind != "equation":
            continue

        if mention.owner_kind == "statement":
            source_tex_index = statement_index_by_id[mention.owner_id]
        else:
            proof = proof_decisions.get(mention.owner_id)
            if proof is None or not proof.accepted or proof.owner_tex_index is None:
                continue
            source_tex_index = proof.owner_tex_index
        source_final_index = mapping.get(source_tex_index)
        if source_final_index is None or not 0 <= source_final_index < len(statements):
            continue

        owner_final_index: int | None = None
        if target.statement_id is not None:
            owner_tex_index = statement_index_by_id.get(target.statement_id)
            if owner_tex_index is not None:
                owner_final_index = mapping.get(owner_tex_index)

        target_payload = _tex_equation_target_payload(
            mention=mention,
            target=target,
            owner_final_index=owner_final_index,
        )
        target_label = target_payload["display_label"]
        mention_labels = {
            label
            for raw_label in mention.equation_labels
            if (label := canonical_equation_label(raw_label)) is not None
        }
        if isinstance(target_label, str):
            mention_labels.add(target_label)

        references = statements[source_final_index].get("references")
        if not isinstance(references, list):
            raise ValueError("reconciled statement references must be a list")
        candidates = [
            reference
            for reference in references
            if isinstance(reference, dict)
            and mention_labels.intersection(
                _reference_equation_labels(
                    reference,
                    corroborating_labels=mention_labels,
                )
            )
        ]
        if len(candidates) == 1:
            reference = candidates[0]
        else:
            labels = sorted(mention_labels)
            reference = {
                "raw": mention.raw_tex,
                "kind": "absolute",
                "citation": None,
                "target": labels[0] if labels else target.latex_label,
                "equation_reference": True,
                "equation_labels": labels,
                "tex_mention_id": mention.mention_id,
            }
            references.append(reference)
        reference["equation_reference"] = True
        if mention_labels:
            reference["equation_labels"] = sorted(
                _reference_equation_labels(reference) | mention_labels
            )
        reference["_tex_equation_target"] = target_payload
        decisions.append(
            TexEdgeDecision(
                mention_id=mention.mention_id,
                owner_kind=mention.owner_kind,
                decision="equation_target_retained",
                source_tex_index=source_tex_index,
                source_final_index=source_final_index,
                target_final_index=owner_final_index,
                target_kind="equation",
                reason="typed TeX equation identity retained for equation resolver",
            )
        )
    return tuple(decisions)


def _authoritative_edge_locators(
    *,
    target_label: object,
    target_display_number: object,
    statement_label: object,
    statement_display_number: object,
) -> tuple[str | None, str | None]:
    """Project one deliberate locator pair from target and statement facts.

    Source labels use exact TeX/AUX key equality. Display numbers use the
    general display-label contract, which tolerates case, whitespace, and
    balanced outer-delimiter spelling while retaining subitems.
    """

    typed_locators: dict[str, str | None] = {}
    for field_name, value in (
        ("target label", target_label),
        ("target display number", target_display_number),
        ("linked statement label", statement_label),
        ("linked statement display number", statement_display_number),
    ):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"TeX reference {field_name} must be a string or null")
        typed_locators[field_name] = value

    target_label = typed_locators["target label"]
    target_display_number = typed_locators["target display number"]
    statement_label = typed_locators["linked statement label"]
    statement_display_number = typed_locators["linked statement display number"]
    projected_label = (
        normalize_source_label_key(target_label)
        if target_label is not None and target_label.strip()
        else None
    )
    authoritative_label = (
        normalize_source_label_key(statement_label)
        if statement_label is not None and statement_label.strip()
        else None
    )
    if (
        projected_label is not None
        and authoritative_label is not None
        and projected_label != authoritative_label
    ):
        raise ValueError(
            "TeX reference target label disagrees with linked statement label"
        )

    projected_display = normalize_label_canonical(target_display_number)
    authoritative_display = normalize_label_canonical(statement_display_number)
    if (
        projected_display is not None
        and authoritative_display is not None
        and projected_display != authoritative_display
    ):
        raise ValueError(
            "TeX reference target display number disagrees with linked statement "
            "display number"
        )

    return (
        (
            target_label
            if projected_label is not None
            else statement_label
            if authoritative_label is not None
            else None
        ),
        (
            target_display_number
            if projected_display is not None
            else statement_display_number
            if authoritative_display is not None
            else None
        ),
    )


def build_tex_edges(
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
) -> tuple[TexEdgeBuildItem, ...]:
    """Map typed TeX mentions through the authoritative reconciliation result."""

    statement_index_by_id = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    proof_decisions = {
        decision.proof_id: decision for decision in reconciliation.proof_decisions
    }
    mapping = dict(reconciliation.tex_to_final_index)
    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    items: list[TexEdgeBuildItem] = []
    for mention in sorted(tex_result.reference_mentions, key=_mention_order_key):
        if mention.owner_kind == "statement":
            source_tex_index = statement_index_by_id[mention.owner_id]
        else:
            proof_decision = proof_decisions.get(mention.owner_id)
            if proof_decision is None:
                raise ValueError(
                    f"reconciliation is missing proof decision {mention.owner_id!r}"
                )
            source_tex_index = proof_decision.owner_tex_index
            if not proof_decision.accepted or source_tex_index is None:
                items.append(
                    TexEdgeDecision(
                        mention_id=mention.mention_id,
                        owner_kind=mention.owner_kind,
                        decision="proof_not_accepted",
                        source_tex_index=source_tex_index,
                        source_final_index=proof_decision.owner_final_index,
                        reason=(
                            "proof ownership or OCR attachment was not accepted by "
                            "reconciliation"
                        ),
                    )
                )
                continue

        source_final_index = mapping.get(source_tex_index)
        if source_final_index is None:
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="source_absent",
                    source_tex_index=source_tex_index,
                    reason="source statement is absent from the final union",
                )
            )
            continue
        if mention.resolution_status == "ambiguous":
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="ambiguous",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    reason="TeX mention has ambiguous target evidence",
                )
            )
            continue
        if mention.resolution_status != "linked":
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="orphaned",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    reason="TeX mention has no linked target",
                )
            )
            continue
        target = target_by_id[mention.target_ids[0]]
        if target.target_kind == "equation":
            owner_final_index: int | None = None
            if target.statement_id is not None:
                owner_tex_index = statement_index_by_id.get(target.statement_id)
                if owner_tex_index is not None:
                    owner_final_index = mapping.get(owner_tex_index)
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="equation_target_retained",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=owner_final_index,
                    target_kind="equation",
                    reason="typed equation target is handled by equation resolution",
                )
            )
            continue
        if target.target_kind != "statement":
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="non_statement_target",
                    source_tex_index=source_tex_index,
                    source_final_index=source_final_index,
                    target_kind=target.target_kind,
                    reason="typed TeX target is not a theorem-like statement",
                )
            )
            continue
        target_tex_index = statement_index_by_id[cast(str, target.statement_id)]
        target_final_index = mapping.get(target_tex_index)
        if target_final_index is None:
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="target_absent",
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_kind=target.target_kind,
                    reason="target statement is absent from the final union",
                )
            )
            continue
        if source_final_index == target_final_index:
            items.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    decision="self_target",
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=target_final_index,
                    target_kind=target.target_kind,
                    reason="source and target map to the same final statement",
                )
            )
            continue

        target_statement = tex_result.statements[target_tex_index]
        target_type = normalize_type(target_statement.canonical_type)
        if target_type is None:
            raise ValueError("TeX statement target has no canonical statement type")
        target_label, target_display_number = _authoritative_edge_locators(
            target_label=target.latex_label,
            target_display_number=target.display_number,
            statement_label=target_statement.latex_label,
            statement_display_number=target_statement.display_number,
        )
        items.append(
            TexReferenceEdge(
                mention_id=mention.mention_id,
                owner_kind=mention.owner_kind,
                source_tex_index=source_tex_index,
                target_tex_index=target_tex_index,
                source_final_index=source_final_index,
                target_final_index=target_final_index,
                raw_tex=mention.raw_tex,
                target_type=target_type,
                target_label=target_label,
                target_display_number=target_display_number,
            )
        )
    return tuple(items)


def _edge_decision(
    edge: TexReferenceEdge,
    decision: TexEdgeDecisionKind,
    *,
    reason: str | None = None,
) -> TexEdgeDecision:
    return TexEdgeDecision(
        mention_id=edge.mention_id,
        owner_kind=edge.owner_kind,
        decision=decision,
        source_tex_index=edge.source_tex_index,
        target_tex_index=edge.target_tex_index,
        source_final_index=edge.source_final_index,
        target_final_index=edge.target_final_index,
        target_kind="statement",
        reason=reason,
    )


def merge_reference_graph_edges(
    graph: ResolvedReferenceGraph,
    built: Sequence[TexEdgeBuildItem],
) -> _TexReferenceGraphProjection:
    """Merge built TeX edges into the owned graph without publishing it."""

    if graph.statement_indices != tuple(range(graph.statement_count)):
        raise ValueError("final statement indices must be contiguous and zero-based")

    decisions_by_mention: dict[str, TexEdgeDecision] = {}
    edges_by_source: dict[int, list[TexReferenceEdge]] = {}
    for item in built:
        if isinstance(item, TexEdgeDecision):
            decisions_by_mention[item.mention_id] = item
            continue
        edge = item
        _require_index(
            edge.source_final_index,
            field="TeX edge source final index",
            upper_bound=graph.statement_count,
        )
        _require_index(
            edge.target_final_index,
            field="TeX edge target final index",
            upper_bound=graph.statement_count,
        )
        edges_by_source.setdefault(edge.source_final_index, []).append(edge)

    for position in range(graph.statement_count):
        source = graph.source(position)
        for edge in edges_by_source.get(position, ()):
            target = graph.statement(edge.target_final_index)
            target_fact = _CanonicalStatementTarget.from_edge_and_statement(
                edge,
                target,
            )
            if source.target_matches(edge.target_final_index):
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "corroborated"
                )
                continue

            mention_matches = source.mention_matches(edge.mention_id)
            if mention_matches:
                matches = mention_matches
            else:
                matches = source.identity_matches(
                    target_type=target_fact.statement_type,
                    locator_values=(target_fact.source_label,),
                )
                if not matches:
                    matches = source.identity_matches(
                        target_type=target_fact.statement_type,
                        locator_values=(
                            target_fact.display_locator,
                            target_fact.author_locator,
                            target_fact.system_locator,
                        ),
                    )
            if len(matches) == 1:
                match = matches[0]
                source.correct_to_statement(
                    match,
                    edge=edge,
                    target_fact=target_fact,
                    method="tex_source_graph_override",
                )
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "corrected"
                )
                continue

            appended_entry = _ReferenceEntry._for_canonical_statement_target(
                edge=edge,
                target_fact=target_fact,
                method="tex_source_graph",
            )
            source.append(appended_entry)
            if len(matches) > 1:
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge,
                    "ambiguous_locator_appended",
                    reason=(
                        "multiple existing references share the TeX identity or "
                        "fallback locator; none were rewritten"
                    ),
                )
            else:
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "projected"
                )

    graph.retain_unique_forward_targets()
    final_decisions = tuple(decisions_by_mention[item.mention_id] for item in built)
    return _TexReferenceGraphProjection(
        decisions=final_decisions,
        totals=TexReferenceProjectionTotals.from_decisions(final_decisions),
    )


def merge_reference_edges(
    statements: Sequence[Mapping[str, Any]],
    built: Sequence[TexEdgeBuildItem],
) -> TexReferenceProjectionResult:
    """Admit a standalone resolved payload, merge, and publish once."""

    graph = ResolvedReferenceGraph.from_payloads(statements)
    projection = merge_reference_graph_edges(graph, built)
    return TexReferenceProjectionResult(
        statements=tuple(graph.publish()),
        decisions=projection.decisions,
        totals=projection.totals,
    )


def project_reconciled_tex_statement_reference_graph(
    graph: ResolvedReferenceGraph,
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
) -> _TexReferenceGraphProjection:
    """Build canonical TeX edges and apply them to an owned resolver graph."""

    return merge_reference_graph_edges(
        graph,
        build_tex_edges(tex_result=tex_result, reconciliation=reconciliation),
    )


def project_reconciled_tex_statement_reference_edges(
    statements: Sequence[Mapping[str, Any]],
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
) -> TexReferenceProjectionResult:
    """Build canonical TeX edges and merge them into resolved LLM references."""

    return merge_reference_edges(
        statements,
        build_tex_edges(tex_result=tex_result, reconciliation=reconciliation),
    )


__all__ = [
    "TexEdgeBuildItem",
    "TexEdgeDecision",
    "TexEdgeDecisionKind",
    "TexReferenceEdge",
    "TexReferenceProjectionResult",
    "TexReferenceProjectionTotals",
    "build_tex_edges",
    "merge_reference_edges",
    "merge_reference_graph_edges",
    "project_reconciled_tex_statement_reference_graph",
    "project_reconciled_tex_statement_reference_edges",
    "project_reconciled_tex_equation_evidence",
]
