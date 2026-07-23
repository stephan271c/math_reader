"""Build exact TeX theorem edges, then merge them into resolved references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_type,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexReferenceMention,
)

from .contracts import (
    InternalReferenceResolverStatementPayload,
    ResolverReferencePayload,
    build_internal_reference_resolver_statements,
)
from .classification import is_citation_reference
from .identity import AbsoluteReferenceIdentity
from .resolution_state import ReferenceResolutionState
from .resolver import _attach_used_by_resolved_links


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


_ReferenceClassification = Literal["citation", "equation", "merge_eligible"]


@dataclass(frozen=True, slots=True)
class _ReferenceSnapshot:
    payload: ResolverReferencePayload
    state: ReferenceResolutionState | None
    identity: AbsoluteReferenceIdentity | None


class _ReferenceEntry:
    """One encapsulated overlay payload and its coherent parsed lifecycle facts."""

    __slots__ = ("__snapshot",)

    def __init__(self, payload: ResolverReferencePayload) -> None:
        owned_payload = deepcopy(payload)
        if is_citation_reference(owned_payload):
            self.__snapshot = _ReferenceSnapshot(owned_payload, None, None)
            return

        state = ReferenceResolutionState.from_payload(owned_payload)
        identity = (
            None
            if owned_payload.get("equation_reference") is True
            else AbsoluteReferenceIdentity.from_reference_payload(owned_payload)
        )
        self.__snapshot = _ReferenceSnapshot(owned_payload, state, identity)

    @classmethod
    def from_payload(cls, payload: ResolverReferencePayload) -> "_ReferenceEntry":
        return cls(payload)

    @classmethod
    def for_statement_target(
        cls,
        *,
        edge: TexReferenceEdge,
        target_statement: InternalReferenceResolverStatementPayload,
        method: str,
    ) -> "_ReferenceEntry":
        payload: ResolverReferencePayload = {
            "raw": edge.raw_tex,
            "kind": "absolute",
            "citation": None,
        }
        snapshot = cls._statement_target_snapshot(
            payload,
            edge=edge,
            target_statement=target_statement,
            method=method,
        )
        entry = cls.__new__(cls)
        entry.__snapshot = snapshot
        return entry

    @property
    def payload(self) -> ResolverReferencePayload:
        """Return a detached payload so callers cannot change lifecycle facts."""

        return deepcopy(self.__snapshot.payload)

    @property
    def state(self) -> ReferenceResolutionState | None:
        return self.__snapshot.state

    @property
    def identity(self) -> AbsoluteReferenceIdentity | None:
        return self.__snapshot.identity

    @property
    def classification(self) -> _ReferenceClassification:
        if self.state is None:
            return "citation"
        if self.identity is None:
            return "equation"
        return "merge_eligible"

    @staticmethod
    def _statement_target_snapshot(
        payload: ResolverReferencePayload,
        *,
        edge: TexReferenceEdge,
        target_statement: InternalReferenceResolverStatementPayload,
        method: str,
    ) -> _ReferenceSnapshot:
        if is_citation_reference(payload) or payload.get("equation_reference") is True:
            raise ValueError("only merge-eligible entries can target a statement")

        updated_payload = deepcopy(payload)
        target = edge.target_display_number or edge.target_label
        locator = normalize_reference_label_canonical(
            edge.target_label
        ) or normalize_reference_label_canonical(edge.target_display_number)
        normalized_target = normalize_reference_label_canonical(target)
        state = ReferenceResolutionState.for_statement_target(
            index=edge.target_final_index,
            statement=target_statement,
            method=method,
            confidence="high",
        )
        identity = AbsoluteReferenceIdentity(
            edge.target_type,
            locator,
            normalized_target,
        )
        state.apply_to_payload(updated_payload)
        updated_payload["target"] = target
        updated_payload["_parsed_type"] = edge.target_type
        if locator is None:
            updated_payload.pop("_parsed_label", None)
        else:
            updated_payload["_parsed_label"] = locator
        updated_payload["tex_mention_id"] = edge.mention_id
        updated_payload["analysis_status"] = "success"
        return _ReferenceSnapshot(updated_payload, state, identity)

    def resolve_to_statement(
        self,
        *,
        edge: TexReferenceEdge,
        target_statement: InternalReferenceResolverStatementPayload,
        method: str,
    ) -> None:
        if self.classification != "merge_eligible":
            raise ValueError("only merge-eligible entries can target a statement")
        snapshot = self._statement_target_snapshot(
            self.__snapshot.payload,
            edge=edge,
            target_statement=target_statement,
            method=method,
        )
        self.__snapshot = snapshot

    def retain_indices(self, indices: tuple[int, ...]) -> None:
        state = self.state
        if state is None:
            raise ValueError("citation entries have no resolution state")
        retained = state.retaining_indices(indices)
        updated_payload = deepcopy(self.__snapshot.payload)
        if retained.indices != state.indices or "resolved_index" not in updated_payload:
            retained.apply_to_payload(updated_payload)
        self.__snapshot = _ReferenceSnapshot(
            updated_payload,
            retained,
            self.identity,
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


def _locator_matches(
    entries: Sequence[_ReferenceEntry],
    *,
    target_type: str,
    locator_values: Sequence[str | None],
) -> list[_ReferenceEntry]:
    locators = frozenset(
        locator
        for value in locator_values
        if (locator := normalize_reference_label_canonical(value)) is not None
    )
    if not locators:
        return []
    matches: list[_ReferenceEntry] = []
    for entry in entries:
        identity = entry.identity
        if identity is None:
            continue
        reference_locators = {identity.target_label, identity.parsed_label} - {None}
        if identity.statement_type == target_type and reference_locators & locators:
            matches.append(entry)
    return matches


def _apply_target(
    entry: _ReferenceEntry,
    *,
    edge: TexReferenceEdge,
    target_statement: InternalReferenceResolverStatementPayload,
    method: str,
) -> None:
    entry.resolve_to_statement(
        edge=edge,
        target_statement=target_statement,
        method=method,
    )


def _appended_entry(
    *,
    edge: TexReferenceEdge,
    target_statement: InternalReferenceResolverStatementPayload,
) -> _ReferenceEntry:
    return _ReferenceEntry.for_statement_target(
        edge=edge,
        target_statement=target_statement,
        method="tex_source_graph",
    )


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
            upper_bound=len(projected),
        )
        _require_index(
            edge.target_final_index,
            field="TeX edge target final index",
            upper_bound=len(projected),
        )
        edges_by_source.setdefault(edge.source_final_index, []).append(edge)

    entries_by_source: dict[int, list[_ReferenceEntry]] = {}
    for position, statement in enumerate(projected):
        entries = [
            _ReferenceEntry.from_payload(reference)
            for reference in statement["references"]
        ]
        merge_entries = [
            entry for entry in entries if entry.classification == "merge_eligible"
        ]
        for edge in edges_by_source.get(position, ()):
            target = projected[edge.target_final_index]
            if any(
                entry.state is not None
                and edge.target_final_index in entry.state.indices
                for entry in merge_entries
            ):
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "corroborated"
                )
                continue

            mention_matches = [
                entry
                for entry in merge_entries
                if entry.payload.get("tex_mention_id") == edge.mention_id
            ]
            if mention_matches:
                matches = mention_matches
            else:
                matches = _locator_matches(
                    merge_entries,
                    target_type=edge.target_type,
                    locator_values=(edge.target_label,),
                )
                if not matches:
                    matches = _locator_matches(
                        merge_entries,
                        target_type=edge.target_type,
                        locator_values=(
                            edge.target_display_number,
                            target.get("author_label"),
                            target.get("system_number"),
                        ),
                    )
            if len(matches) == 1:
                match = matches[0]
                _apply_target(
                    match,
                    edge=edge,
                    target_statement=target,
                    method="tex_source_graph_override",
                )
                decisions_by_mention[edge.mention_id] = _edge_decision(
                    edge, "corrected"
                )
                continue

            appended_entry = _appended_entry(edge=edge, target_statement=target)
            entries.append(appended_entry)
            merge_entries.append(appended_entry)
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

        seen_targets: set[int] = set()
        retained_entries: list[_ReferenceEntry] = []
        for entry in entries:
            state = entry.state
            if state is None:
                retained_entries.append(entry)
                continue
            if not state.is_resolved:
                retained_entries.append(entry)
                continue
            retained = tuple(
                index
                for index in state.indices
                if index != position and index not in seen_targets
            )
            if not retained:
                continue
            entry.retain_indices(retained)
            if entry.state is None:
                raise AssertionError("retained non-citation entry lost its state")
            seen_targets.update(entry.state.indices)
            retained_entries.append(entry)
        entries_by_source[position] = retained_entries
        statement["references"] = [entry.payload for entry in retained_entries]

    _attach_used_by_resolved_links(
        projected,
        {
            source_index: [(entry.payload, entry.state) for entry in entries]
            for source_index, entries in entries_by_source.items()
        },
    )
    final_decisions = tuple(decisions_by_mention[item.mention_id] for item in built)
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
