"""Build exact TeX theorem edges, then merge them into resolved references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_reference_label_canonical,
    normalize_source_label_key,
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


@dataclass(frozen=True, slots=True)
class _CanonicalStatementTarget:
    """Validated canonical facts shared by target payload, state, and identity."""

    index: int
    statement_type: str
    parsed_label: str
    source_label: str | None
    display_locator: str | None
    target_text: str
    target_label: str
    author_label: str | None
    system_number: str | None
    author_locator: str | None
    system_locator: str | None

    @classmethod
    def from_edge_and_statement(
        cls,
        edge: TexReferenceEdge,
        statement: InternalReferenceResolverStatementPayload,
    ) -> "_CanonicalStatementTarget":
        statement_type = normalize_type(edge.target_type)
        if statement_type is None:
            raise ValueError("TeX reference edge has unknown target statement type")
        if edge.target_type != statement_type:
            raise ValueError("TeX reference edge target type must be canonical")

        normalized_statement_type = normalize_type(statement.get("type"))
        if normalized_statement_type != statement_type:
            raise ValueError(
                "TeX reference edge target type disagrees with target statement"
            )

        index = _require_index(
            edge.target_final_index,
            field="TeX edge target final index",
        )
        statement_index = _require_index(
            statement.get("index"),
            field="target statement index",
        )
        if statement_index != index:
            raise ValueError(
                "TeX reference edge target index disagrees with target statement"
            )

        label_locator = normalize_reference_label_canonical(edge.target_label)
        display_locator = normalize_reference_label_canonical(
            edge.target_display_number
        )
        parsed_label = label_locator or display_locator
        if parsed_label is None:
            raise ValueError("TeX reference edge target requires a usable locator")

        if display_locator is not None:
            target_text = cast(str, edge.target_display_number)
            target_label = display_locator
        else:
            target_text = cast(str, edge.target_label)
            target_label = cast(str, label_locator)

        author_label = statement.get("author_label")
        system_number = statement.get("system_number")
        return cls(
            index=index,
            statement_type=statement_type,
            parsed_label=parsed_label,
            source_label=label_locator,
            display_locator=display_locator,
            target_text=target_text,
            target_label=target_label,
            author_label=author_label if isinstance(author_label, str) else None,
            system_number=system_number if isinstance(system_number, str) else None,
            author_locator=normalize_reference_label_canonical(author_label),
            system_locator=normalize_reference_label_canonical(system_number),
        )

    def resolution_state(self, *, method: str) -> ReferenceResolutionState:
        return ReferenceResolutionState.for_statement_target(
            index=self.index,
            statement={
                "type": self.statement_type,
                "author_label": self.author_label,
                "system_number": self.system_number,
            },
            method=method,
            confidence="high",
        )

    @property
    def identity(self) -> AbsoluteReferenceIdentity:
        return AbsoluteReferenceIdentity(
            self.statement_type,
            self.parsed_label,
            self.target_label,
        )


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
        target_fact = _CanonicalStatementTarget.from_edge_and_statement(
            edge,
            target_statement,
        )
        return cls._for_canonical_statement_target(
            edge=edge,
            target_fact=target_fact,
            method=method,
        )

    @classmethod
    def _for_canonical_statement_target(
        cls,
        *,
        edge: TexReferenceEdge,
        target_fact: _CanonicalStatementTarget,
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
            target_fact=target_fact,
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
        return deepcopy(self.__snapshot.state)

    @property
    def _owned_state(self) -> ReferenceResolutionState | None:
        """Return lifecycle state only to trusted module-local orchestration."""

        return self.__snapshot.state

    @property
    def identity(self) -> AbsoluteReferenceIdentity | None:
        return self.__snapshot.identity

    @property
    def classification(self) -> _ReferenceClassification:
        if self.__snapshot.state is None:
            return "citation"
        if self.__snapshot.identity is None:
            return "equation"
        return "merge_eligible"

    @staticmethod
    def _statement_target_snapshot(
        payload: ResolverReferencePayload,
        *,
        edge: TexReferenceEdge,
        target_fact: _CanonicalStatementTarget,
        method: str,
    ) -> _ReferenceSnapshot:
        if is_citation_reference(payload) or payload.get("equation_reference") is True:
            raise ValueError("only merge-eligible entries can target a statement")

        updated_payload = deepcopy(payload)
        state = target_fact.resolution_state(method=method)
        identity = target_fact.identity
        state.apply_to_payload(updated_payload)
        updated_payload["target"] = target_fact.target_text
        updated_payload["_parsed_type"] = target_fact.statement_type
        updated_payload["_parsed_label"] = target_fact.parsed_label
        updated_payload["tex_mention_id"] = edge.mention_id
        updated_payload["analysis_status"] = "success"
        reparsed_identity = AbsoluteReferenceIdentity.from_parsed_payload(
            updated_payload
        )
        if (
            state.indices != (target_fact.index,)
            or state.primary_index != target_fact.index
            or state.resolved_type != target_fact.statement_type
            or updated_payload.get("resolved_index") != target_fact.index
            or updated_payload.get("resolved_type") != target_fact.statement_type
            or reparsed_identity != identity
        ):
            raise ValueError(
                "canonical statement target snapshot is internally inconsistent"
            )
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
        target_fact = _CanonicalStatementTarget.from_edge_and_statement(
            edge,
            target_statement,
        )
        self._resolve_to_canonical_statement(
            edge=edge,
            target_fact=target_fact,
            method=method,
        )

    def _resolve_to_canonical_statement(
        self,
        *,
        edge: TexReferenceEdge,
        target_fact: _CanonicalStatementTarget,
        method: str,
    ) -> None:
        if self.classification != "merge_eligible":
            raise ValueError("only merge-eligible entries can target a statement")
        snapshot = self._statement_target_snapshot(
            self.__snapshot.payload,
            edge=edge,
            target_fact=target_fact,
            method=method,
        )
        self.__snapshot = snapshot

    def retain_indices(self, indices: tuple[int, ...]) -> None:
        state = self.__snapshot.state
        if state is None:
            raise ValueError("citation entries have no resolution state")
        retained = state.retaining_indices(indices)
        updated_payload = deepcopy(self.__snapshot.payload)
        if retained.indices != state.indices or "resolved_index" not in updated_payload:
            retained.apply_to_payload(updated_payload)
        self.__snapshot = _ReferenceSnapshot(
            updated_payload,
            retained,
            self.__snapshot.identity,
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


def _locator_matches(
    entries: Sequence[_ReferenceEntry],
    *,
    target_type: str,
    locator_values: Sequence[str | None],
) -> list[_ReferenceEntry]:
    locators = frozenset(value for value in locator_values if value)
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

    detached_entries_by_source: dict[
        int,
        list[tuple[ResolverReferencePayload, ReferenceResolutionState | None]],
    ] = {}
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
            target_fact = _CanonicalStatementTarget.from_edge_and_statement(
                edge,
                target,
            )
            if any(
                edge.target_final_index in state.indices
                for entry in merge_entries
                if (state := entry._owned_state) is not None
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
                    target_type=target_fact.statement_type,
                    locator_values=(target_fact.source_label,),
                )
                if not matches:
                    matches = _locator_matches(
                        merge_entries,
                        target_type=target_fact.statement_type,
                        locator_values=(
                            target_fact.display_locator,
                            target_fact.author_locator,
                            target_fact.system_locator,
                        ),
                    )
            if len(matches) == 1:
                match = matches[0]
                match._resolve_to_canonical_statement(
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
            state = entry._owned_state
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
            retained_state = entry._owned_state
            if retained_state is None:
                raise AssertionError("retained non-citation entry lost its state")
            seen_targets.update(retained_state.indices)
            retained_entries.append(entry)
        detached_entries = [
            (entry.payload, entry._owned_state) for entry in retained_entries
        ]
        detached_entries_by_source[position] = detached_entries
        statement["references"] = [payload for payload, _state in detached_entries]

    _attach_used_by_resolved_links(
        projected,
        detached_entries_by_source,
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
