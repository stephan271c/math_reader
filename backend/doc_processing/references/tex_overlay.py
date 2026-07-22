"""Build exact TeX theorem edges, then merge them into resolved references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_type,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexReferenceMention,
)

from .classification import assign_analysis_status, is_citation_reference
from .contracts import (
    InternalReferenceResolverStatementPayload,
    ResolverReferencePayload,
    build_internal_reference_resolver_statements,
    required_resolver_reference_list,
)
from .identity import AbsoluteReferenceIdentity
from .resolution_state import ReferenceResolutionState
from .resolver import attach_used_by_links


TexEdgeDecisionKind = Literal[
    "corroborated",
    "corrected",
    "projected",
    "ambiguous_locator_appended",
    "self_target",
    "non_statement_target",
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
        )


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionResult:
    statements: tuple[InternalReferenceResolverStatementPayload, ...]
    decisions: tuple[TexEdgeDecision, ...]
    totals: TexReferenceProjectionTotals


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


def _validated_id_index(values: Sequence[Any], field: str) -> dict[str, int]:
    ids = [getattr(value, field) for value in values]
    if len(ids) != len(set(ids)):
        raise ValueError(f"TeX {field.replace('_id', '')} identities must be unique")
    return {identity: index for index, identity in enumerate(ids)}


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


def _require_optional_index(
    value: object,
    *,
    field: str,
    upper_bound: int | None = None,
) -> int | None:
    if value is None:
        return None
    return _require_index(value, field=field, upper_bound=upper_bound)


def build_tex_edges(
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
) -> tuple[TexEdgeBuildItem, ...]:
    """Map typed TeX mentions through the authoritative reconciliation result."""

    statement_index_by_id = _validated_id_index(tex_result.statements, "tex_id")
    proof_index_by_id = _validated_id_index(tex_result.proof_candidates, "proof_id")
    target_index_by_id = _validated_id_index(tex_result.reference_targets, "target_id")
    mention_ids = [mention.mention_id for mention in tex_result.reference_mentions]
    if len(mention_ids) != len(set(mention_ids)):
        raise ValueError("TeX reference mention identities must be unique")
    for target in tex_result.reference_targets:
        if target.target_kind == "statement" and not target.statement_id:
            raise ValueError(
                f"statement target {target.target_id!r} has no statement identity"
            )
        if (
            target.statement_id is not None
            and target.statement_id not in statement_index_by_id
        ):
            raise ValueError(
                f"TeX target {target.target_id!r} names an unknown statement"
            )
    for mention in tex_result.reference_mentions:
        if mention.owner_kind == "statement":
            if mention.owner_id not in statement_index_by_id:
                raise ValueError(
                    f"statement reference {mention.mention_id!r} has unknown owner"
                )
        elif mention.owner_id not in proof_index_by_id:
            raise ValueError(
                f"proof reference {mention.mention_id!r} has unknown owner"
            )
        unknown_targets = set(mention.target_ids) - set(target_index_by_id)
        if unknown_targets:
            raise ValueError(
                f"TeX reference {mention.mention_id!r} has unknown targets: "
                f"{sorted(unknown_targets)}"
            )
        if mention.resolution_status == "linked" and len(mention.target_ids) != 1:
            raise ValueError(
                f"linked TeX reference {mention.mention_id!r} requires one target"
            )

    statement_decisions = {
        decision.tex_id: decision for decision in reconciliation.statement_decisions
    }
    if set(statement_decisions) != set(statement_index_by_id):
        raise ValueError("reconciliation does not cover every TeX statement identity")
    for tex_id, tex_index in statement_index_by_id.items():
        decision = statement_decisions[tex_id]
        _require_index(
            decision.tex_index,
            field="reconciliation statement TeX index",
            upper_bound=len(tex_result.statements),
        )
        _require_optional_index(
            decision.final_index,
            field="reconciliation statement final index",
            upper_bound=len(reconciliation.statements),
        )
        if decision.tex_index != tex_index:
            raise ValueError(
                "reconciliation TeX statement index disagrees with identity"
            )

    proof_decisions = {
        decision.proof_id: decision for decision in reconciliation.proof_decisions
    }
    if set(proof_decisions) != set(proof_index_by_id):
        raise ValueError("reconciliation does not cover every TeX proof identity")
    mapping: dict[int, int] = {}
    for tex_index, final_index in reconciliation.tex_to_final_index:
        validated_tex_index = _require_index(
            tex_index,
            field="reconciliation mapping TeX index",
            upper_bound=len(tex_result.statements),
        )
        validated_final_index = _require_index(
            final_index,
            field="reconciliation mapping final index",
            upper_bound=len(reconciliation.statements),
        )
        if validated_tex_index in mapping:
            raise ValueError("reconciliation mapping contains a duplicate TeX index")
        mapping[validated_tex_index] = validated_final_index
    for proof_id, decision in proof_decisions.items():
        owner_final_index = _require_optional_index(
            decision.owner_final_index,
            field="proof decision final owner index",
            upper_bound=len(reconciliation.statements),
        )
        if decision.owner_tex_index is None:
            if decision.accepted:
                raise ValueError("accepted proof decision has no TeX owner index")
            continue
        owner_tex_index = _require_index(
            decision.owner_tex_index,
            field="proof decision TeX owner index",
            upper_bound=len(tex_result.statements),
        )
        owner = tex_result.statements[owner_tex_index]
        if decision.owner_tex_id != owner.tex_id:
            raise ValueError("proof decision owner identity disagrees with owner index")
        if decision.accepted and owner_final_index != mapping.get(owner_tex_index):
            raise ValueError(
                "accepted proof owner disagrees with reconciliation mapping"
            )

    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    items: list[TexEdgeBuildItem] = []
    for mention in sorted(tex_result.reference_mentions, key=_mention_order_key):
        if mention.owner_kind == "statement":
            source_tex_index = statement_index_by_id.get(mention.owner_id)
            if source_tex_index is None:
                raise ValueError(
                    f"statement reference {mention.mention_id!r} has unknown owner"
                )
        else:
            if mention.owner_id not in proof_index_by_id:
                raise ValueError(
                    f"proof reference {mention.mention_id!r} has unknown owner"
                )
            proof_decision = proof_decisions[mention.owner_id]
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
        if not target.statement_id:
            raise ValueError(
                f"statement target {target.target_id!r} has no statement identity"
            )
        target_tex_index = statement_index_by_id.get(target.statement_id)
        if target_tex_index is None:
            raise ValueError(
                f"TeX target {target.target_id!r} names an unknown statement"
            )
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
                target_label=target.latex_label,
                target_display_number=target.display_number,
            )
        )
    return tuple(items)


def _reference_identity(
    reference: Mapping[str, Any],
) -> tuple[str | None, frozenset[str]]:
    identity = AbsoluteReferenceIdentity.from_reference_payload(reference)
    return identity.statement_type, frozenset(
        locator
        for locator in (identity.target_label, identity.parsed_label)
        if locator is not None
    )


def _locator_matches(
    references: Sequence[ResolverReferencePayload],
    *,
    target_type: str,
    locators: frozenset[str],
    require_type: bool,
) -> list[ResolverReferencePayload]:
    if not locators:
        return []
    matches: list[ResolverReferencePayload] = []
    for reference in references:
        reference_type, reference_locators = _reference_identity(reference)
        if (
            not require_type or reference_type == target_type
        ) and reference_locators & locators:
            matches.append(reference)
    return matches


def _apply_target(
    reference: ResolverReferencePayload,
    *,
    edge: TexReferenceEdge,
    target_statement: InternalReferenceResolverStatementPayload,
    method: str,
) -> None:
    ReferenceResolutionState.for_statement_target(
        index=edge.target_final_index,
        statement=target_statement,
        method=method,
        confidence="high",
    ).apply_to_payload(reference)
    reference["tex_mention_id"] = edge.mention_id
    assign_analysis_status(reference)


def _appended_reference(
    *,
    edge: TexReferenceEdge,
    target_statement: InternalReferenceResolverStatementPayload,
) -> ResolverReferencePayload:
    locator = normalize_reference_label_canonical(
        edge.target_label
    ) or normalize_reference_label_canonical(edge.target_display_number)
    reference: ResolverReferencePayload = {
        "raw": edge.raw_tex,
        "kind": "absolute",
        "citation": None,
        "target": edge.target_display_number or edge.target_label,
        "_parsed_type": edge.target_type,
        "tex_mention_id": edge.mention_id,
    }
    if locator is not None:
        reference["_parsed_label"] = locator
    _apply_target(
        reference,
        edge=edge,
        target_statement=target_statement,
        method="tex_source_graph",
    )
    return reference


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


def merge_reference_edges(
    statements: Sequence[Mapping[str, Any]],
    built: Sequence[TexEdgeBuildItem],
) -> TexReferenceProjectionResult:
    """Merge built TeX edges atomically, then rebuild the reverse graph once."""

    projected = build_internal_reference_resolver_statements(statements)
    if tuple(statement["index"] for statement in projected) != tuple(
        range(len(projected))
    ):
        raise ValueError("final statement indices must be contiguous and zero-based")

    decisions: list[TexEdgeDecision] = []
    for item in built:
        if isinstance(item, TexEdgeDecision):
            decisions.append(item)
            continue
        edge = item
        _require_index(edge.source_tex_index, field="TeX edge source TeX index")
        _require_index(edge.target_tex_index, field="TeX edge target TeX index")
        _require_index(
            edge.source_final_index,
            field="TeX edge source final index",
            upper_bound=len(projected),
        )
        _require_index(
            edge.target_final_index,
            field="TeX edge target final index",
            upper_bound=len(projected),
        )
        source = projected[edge.source_final_index]
        target = projected[edge.target_final_index]
        references = required_resolver_reference_list(
            source, position=edge.source_final_index
        )
        noncitations = [
            reference
            for reference in references
            if not is_citation_reference(reference)
            and reference.get("equation_reference") is not True
        ]
        if any(
            reference.get("resolved_index") == edge.target_final_index
            for reference in noncitations
        ):
            decisions.append(_edge_decision(edge, "corroborated"))
            continue

        mention_matches = [
            reference
            for reference in noncitations
            if reference.get("tex_mention_id") == edge.mention_id
        ]
        strong_locators = frozenset(
            locator
            for locator in (normalize_reference_label_canonical(edge.target_label),)
            if locator is not None
        )
        fallback_locators = frozenset(
            locator
            for value in (
                edge.target_display_number,
                target.get("author_label"),
                target.get("system_number"),
            )
            if (locator := normalize_reference_label_canonical(value)) is not None
        )
        strong_matches = _locator_matches(
            noncitations,
            target_type=edge.target_type,
            locators=strong_locators,
            require_type=True,
        )
        fallback_matches = _locator_matches(
            noncitations,
            target_type=edge.target_type,
            locators=fallback_locators,
            require_type=True,
        )
        matches = mention_matches or strong_matches or fallback_matches
        if len(matches) == 1:
            _apply_target(
                matches[0],
                edge=edge,
                target_statement=target,
                method="tex_source_graph_override",
            )
            source["references"] = references
            decisions.append(_edge_decision(edge, "corrected"))
            continue

        references.append(_appended_reference(edge=edge, target_statement=target))
        source["references"] = references
        if len(matches) > 1:
            decisions.append(
                _edge_decision(
                    edge,
                    "ambiguous_locator_appended",
                    reason=(
                        "multiple existing references share the TeX identity or "
                        "fallback locator; none were rewritten"
                    ),
                )
            )
        else:
            decisions.append(_edge_decision(edge, "projected"))

    for position, statement in enumerate(projected):
        references = required_resolver_reference_list(statement, position=position)
        seen_targets: set[int] = set()
        deduplicated: list[ResolverReferencePayload] = []
        for reference in references:
            if is_citation_reference(reference):
                deduplicated.append(reference)
                continue
            target_index = reference.get("resolved_index")
            if isinstance(target_index, bool) or not isinstance(target_index, int):
                target_index = None
            if target_index == position:
                continue
            if target_index is None or target_index not in seen_targets:
                deduplicated.append(reference)
            if target_index is not None:
                seen_targets.add(target_index)
        statement["references"] = deduplicated

    attach_used_by_links(projected)
    final_decisions = tuple(decisions)
    return TexReferenceProjectionResult(
        statements=tuple(projected),
        decisions=final_decisions,
        totals=TexReferenceProjectionTotals.from_decisions(final_decisions),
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
    "project_reconciled_tex_statement_reference_edges",
]
