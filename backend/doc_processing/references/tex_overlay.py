"""Atomically merge validated TeX statement edges into the resolved graph."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
)

from .contracts import (
    InternalReferenceResolverStatementPayload,
    ResolverReferencePayload,
    build_internal_reference_resolver_statements,
    required_resolver_reference_list,
)
from .identity import AbsoluteReferenceIdentity
from .resolution_state import ReferenceResolutionState
from .resolver import attach_used_by_links


TEX_REFERENCE_PROJECTION_SCHEMA_VERSION = 2
TEX_REFERENCE_PROJECTION_POLICY_VERSION = "identity-safe-atomic-v1"


TexEdgeDecisionKind = Literal[
    "corroborated",
    "projected",
    "conflict_overridden",
    "identity_collision_retained",
    "self_target",
    "non_statement_target",
    "source_absent",
    "target_absent",
    "orphaned",
    "ambiguous",
    "proof_unowned",
    "proof_not_accepted",
]


@dataclass(frozen=True, slots=True)
class TexEdgeDecision:
    """One auditable source-graph projection decision."""

    mention_id: str
    owner_kind: str
    source_tex_index: int | None
    target_tex_index: int | None
    source_final_index: int | None
    target_final_index: int | None
    decision: TexEdgeDecisionKind
    target_kind: str | None = None
    replaced_final_indices: tuple[int, ...] = ()
    reason: str | None = None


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
    invalid_mappings: int


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionResult:
    schema_version: int
    policy_version: str
    statements: tuple[InternalReferenceResolverStatementPayload, ...]
    decisions: tuple[TexEdgeDecision, ...]
    totals: TexReferenceProjectionTotals


@dataclass(slots=True)
class _MutableTotals:
    mentions_considered: int = 0
    eligible_statement_edges: int = 0
    corroborated_existing_edges: int = 0
    newly_projected_edges: int = 0
    conflicts: int = 0
    self_targets_dropped: int = 0
    non_statement_targets_dropped: int = 0
    missing_or_excluded_targets: int = 0
    invalid_mappings: int = 0

    def freeze(self) -> TexReferenceProjectionTotals:
        return TexReferenceProjectionTotals(
            mentions_considered=self.mentions_considered,
            eligible_statement_edges=self.eligible_statement_edges,
            corroborated_existing_edges=self.corroborated_existing_edges,
            newly_projected_edges=self.newly_projected_edges,
            conflicts=self.conflicts,
            self_targets_dropped=self.self_targets_dropped,
            non_statement_targets_dropped=self.non_statement_targets_dropped,
            missing_or_excluded_targets=self.missing_or_excluded_targets,
            invalid_mappings=self.invalid_mappings,
        )


@dataclass(frozen=True, slots=True)
class _ValidatedTexGraph:
    statement_index_by_id: Mapping[str, int]
    proof_by_id: Mapping[str, TexProofCandidate]
    target_by_id: Mapping[str, TexReferenceTarget]
    mentions: tuple[TexReferenceMention, ...]


def _strict_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _statement_index_registry(
    statements: Sequence[InternalReferenceResolverStatementPayload],
) -> dict[int, InternalReferenceResolverStatementPayload]:
    registry: dict[int, InternalReferenceResolverStatementPayload] = {}
    for position, statement in enumerate(statements):
        index = _strict_int(statement.get("index"))
        if index is None:
            raise ValueError(
                f"final statement at position {position} has no strict integer index"
            )
        if index in registry:
            raise ValueError(f"final statement index {index} appears more than once")
        registry[index] = statement
    if set(registry) != set(range(len(statements))):
        raise ValueError("final statement indices must be contiguous and zero-based")
    return registry


def _validated_mapping(
    mapping: Mapping[int, int],
    *,
    tex_statement_count: int,
    final_indices: Collection[int],
) -> dict[int, int]:
    output: dict[int, int] = {}
    final_owners: dict[int, int] = {}
    for tex_index, final_index in mapping.items():
        if _strict_int(tex_index) is None or _strict_int(final_index) is None:
            raise ValueError("TeX-to-final mapping indices must be strict integers")
        if not 0 <= tex_index < tex_statement_count:
            raise ValueError(
                f"TeX-to-final mapping has out-of-range TeX index {tex_index}"
            )
        if final_index not in final_indices:
            raise ValueError(
                f"TeX-to-final mapping points to unknown final index {final_index}"
            )
        previous = final_owners.get(final_index)
        if previous is not None:
            raise ValueError(
                "TeX-to-final mapping must be one-to-one; final index "
                f"{final_index} is mapped from TeX indices {previous} and {tex_index}"
            )
        output[tex_index] = final_index
        final_owners[final_index] = tex_index
    return output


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


def _validated_tex_graph(
    tex_result: TexExtractionResult,
    *,
    accepted_proof_ids: Collection[str],
) -> _ValidatedTexGraph:
    """Validate every identity before considering admission or target kind."""

    statement_index_by_id = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    if len(statement_index_by_id) != len(tex_result.statements):
        raise ValueError("TeX statement identities must be unique")
    proof_by_id = {proof.proof_id: proof for proof in tex_result.proof_candidates}
    if len(proof_by_id) != len(tex_result.proof_candidates):
        raise ValueError("TeX proof identities must be unique")
    mention_by_id = {
        mention.mention_id: mention for mention in tex_result.reference_mentions
    }
    if len(mention_by_id) != len(tex_result.reference_mentions):
        raise ValueError("TeX reference mention identities must be unique")
    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    if len(target_by_id) != len(tex_result.reference_targets):
        raise ValueError("TeX reference target identities must be unique")

    unknown_accepted = set(accepted_proof_ids) - set(proof_by_id)
    if unknown_accepted:
        raise ValueError(
            f"accepted proof identities are unknown: {sorted(unknown_accepted)}"
        )
    listed_proof_owner: dict[str, str] = {}
    for statement in tex_result.statements:
        for proof_id in statement.proof_candidate_ids:
            if proof_id not in proof_by_id:
                raise ValueError(
                    f"TeX statement {statement.tex_id!r} references unknown proof "
                    f"{proof_id!r}"
                )
            previous = listed_proof_owner.setdefault(proof_id, statement.tex_id)
            if previous != statement.tex_id:
                raise ValueError(f"TeX proof {proof_id!r} has multiple owners")
        for mention_id in statement.reference_mention_ids:
            mention = mention_by_id.get(mention_id)
            if mention is None:
                raise ValueError(
                    f"TeX statement {statement.tex_id!r} references unknown mention "
                    f"{mention_id!r}"
                )
            if mention.owner_kind == "statement":
                consistent_owner = mention.owner_id == statement.tex_id
            else:
                proof = proof_by_id.get(mention.owner_id)
                consistent_owner = (
                    proof is not None
                    and proof.ownership.owner_statement_id == statement.tex_id
                )
            if not consistent_owner:
                raise ValueError(
                    f"TeX mention {mention_id!r} has inconsistent statement ownership"
                )

    for proof in tex_result.proof_candidates:
        ownership = proof.ownership
        owner_id = ownership.owner_statement_id
        if owner_id is not None and owner_id not in statement_index_by_id:
            raise ValueError(
                f"TeX proof {proof.proof_id!r} names unknown statement {owner_id!r}"
            )
        unknown_candidates = set(ownership.candidate_owner_ids) - set(
            statement_index_by_id
        )
        if unknown_candidates:
            raise ValueError(
                f"TeX proof {proof.proof_id!r} has unknown owner candidates: "
                f"{sorted(unknown_candidates)}"
            )
        listed_owner = listed_proof_owner.get(proof.proof_id)
        if (
            listed_owner is not None
            and owner_id is not None
            and listed_owner != owner_id
        ):
            raise ValueError(
                f"TeX proof {proof.proof_id!r} has inconsistent owner identity"
            )

    for target in tex_result.reference_targets:
        if target.target_kind == "statement" and not target.statement_id:
            raise ValueError(
                f"statement target {target.target_id!r} is missing statement identity"
            )
        if (
            target.statement_id is not None
            and target.statement_id not in statement_index_by_id
        ):
            raise ValueError(
                f"TeX target {target.target_id!r} names unknown statement "
                f"{target.statement_id!r}"
            )

    for mention in tex_result.reference_mentions:
        if mention.owner_kind == "statement":
            if mention.owner_id not in statement_index_by_id:
                raise ValueError(
                    f"statement reference {mention.mention_id!r} has unknown owner "
                    f"{mention.owner_id!r}"
                )
        elif mention.owner_id not in proof_by_id:
            raise ValueError(
                f"proof reference {mention.mention_id!r} has unknown owner "
                f"{mention.owner_id!r}"
            )
        unknown_targets = set(mention.target_ids) - set(target_by_id)
        if unknown_targets:
            raise ValueError(
                f"TeX reference {mention.mention_id!r} has unknown targets: "
                f"{sorted(unknown_targets)}"
            )
        if mention.resolution_status == "linked" and len(mention.target_ids) != 1:
            raise ValueError(
                f"linked TeX reference {mention.mention_id!r} requires one target"
            )

    return _ValidatedTexGraph(
        statement_index_by_id=MappingProxyType(statement_index_by_id),
        proof_by_id=MappingProxyType(proof_by_id),
        target_by_id=MappingProxyType(target_by_id),
        mentions=tuple(sorted(tex_result.reference_mentions, key=_mention_order_key)),
    )


def _source_tex_index(
    mention: TexReferenceMention,
    *,
    graph: _ValidatedTexGraph,
    accepted_proof_ids: Collection[str],
) -> tuple[int | None, TexEdgeDecisionKind | None, str | None]:
    if mention.owner_kind == "statement":
        return graph.statement_index_by_id[mention.owner_id], None, None
    proof = graph.proof_by_id[mention.owner_id]
    ownership = proof.ownership
    if (
        ownership.association_status != "associated"
        or not ownership.owner_statement_id
        or not ownership.eligible_by_source_order
    ):
        return None, "proof_unowned", "proof ownership is not accepted and forward"
    source_tex_index = graph.statement_index_by_id[ownership.owner_statement_id]
    if mention.owner_id not in accepted_proof_ids:
        return source_tex_index, "proof_not_accepted", "proof OCR span was not admitted"
    return source_tex_index, None, None


def _target_tex_index(
    target: TexReferenceTarget,
    *,
    graph: _ValidatedTexGraph,
) -> int:
    assert target.statement_id is not None
    return graph.statement_index_by_id[target.statement_id]


def _normalized_locator(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return normalize_label_canonical(value)


def _target_identity(
    target: TexReferenceTarget,
    target_statement: InternalReferenceResolverStatementPayload,
) -> tuple[str | None, frozenset[str]]:
    statement_type = normalize_type(target_statement.get("type"))
    locators = frozenset(
        locator
        for value in (
            target.display_number,
            target.latex_label,
            target_statement.get("author_label"),
            target_statement.get("system_number"),
        )
        if (locator := _normalized_locator(value)) is not None
    )
    return statement_type, locators


def _reference_identity(
    reference: Mapping[str, Any],
) -> tuple[str | None, frozenset[str]]:
    identity = AbsoluteReferenceIdentity.from_reference_payload(reference)
    locators = frozenset(
        locator
        for locator in (identity.target_label, identity.parsed_label)
        if locator is not None
    )
    return identity.statement_type, locators


def _correlates_reference(
    reference: Mapping[str, Any],
    *,
    mention: TexReferenceMention,
    target_type: str | None,
    target_locators: frozenset[str],
) -> bool:
    private_identity = reference.get("_tex_source_mention_id")
    if isinstance(private_identity, str):
        return private_identity == mention.mention_id
    reference_type, reference_locators = _reference_identity(reference)
    return bool(
        target_type
        and reference_type == target_type
        and target_locators
        and reference_locators & target_locators
    )


def _has_uncorrelated_locator_collision(
    references: Sequence[Mapping[str, Any]],
    *,
    target_type: str | None,
    target_locators: frozenset[str],
) -> bool:
    for reference in references:
        reference_type, locators = _reference_identity(reference)
        if (
            reference_type
            and target_type
            and reference_type != target_type
            and locators & target_locators
        ):
            return True
    return False


def _apply_statement_target_state(
    reference: ResolverReferencePayload,
    *,
    target_final_index: int,
    target_statement: InternalReferenceResolverStatementPayload,
    method: str,
) -> None:
    ReferenceResolutionState.for_statement_target(
        index=target_final_index,
        statement=target_statement,
        method=method,
        confidence="high",
    ).apply_to_payload(reference)


def _tex_reference_payload(
    *,
    mention: TexReferenceMention,
    target: TexReferenceTarget,
    target_final_index: int,
    target_statement: InternalReferenceResolverStatementPayload,
) -> ResolverReferencePayload:
    target_type, target_locators = _target_identity(target, target_statement)
    locator = _normalized_locator(target.display_number) or _normalized_locator(
        target.latex_label
    )
    payload: ResolverReferencePayload = {
        "raw": mention.raw_tex,
        "kind": "absolute",
        "citation": None,
        "target": target.display_number or target.latex_label,
    }
    if target_type is not None:
        payload["_parsed_type"] = target_type
    if locator is not None:
        payload["_parsed_label"] = locator
    elif target_locators:
        payload["_parsed_label"] = sorted(target_locators)[0]
    _apply_statement_target_state(
        payload,
        target_final_index=target_final_index,
        target_statement=target_statement,
        method="tex_source_graph",
    )
    return payload


def _deduplicate_forward_edges(
    statement: InternalReferenceResolverStatementPayload,
    *,
    position: int,
) -> None:
    references = required_resolver_reference_list(statement, position=position)
    seen_targets: set[int] = set()
    output: list[ResolverReferencePayload] = []
    for reference in references:
        state = ReferenceResolutionState.from_payload(reference)
        target_index = state.primary_index
        if reference.get("citation") is not None or target_index is None:
            output.append(reference)
            continue
        if target_index in seen_targets:
            continue
        seen_targets.add(target_index)
        output.append(reference)
    statement["references"] = output


def project_tex_statement_reference_edges(
    statements: Sequence[Mapping[str, Any]],
    *,
    tex_result: TexExtractionResult,
    tex_index_to_final_index: Mapping[int, int],
    accepted_proof_ids: Collection[str] = (),
) -> TexReferenceProjectionResult:
    """Validate, decide, and atomically merge TeX statement edges."""

    projected = build_internal_reference_resolver_statements(statements)
    final_registry = _statement_index_registry(projected)
    mapping = _validated_mapping(
        tex_index_to_final_index,
        tex_statement_count=len(tex_result.statements),
        final_indices=final_registry,
    )
    graph = _validated_tex_graph(
        tex_result,
        accepted_proof_ids=accepted_proof_ids,
    )
    decisions: list[TexEdgeDecision] = []
    totals = _MutableTotals()

    for mention in graph.mentions:
        totals.mentions_considered += 1
        source_tex_index, source_rejection, source_reason = _source_tex_index(
            mention,
            graph=graph,
            accepted_proof_ids=accepted_proof_ids,
        )
        if source_rejection is not None:
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=None,
                    source_final_index=(
                        mapping.get(source_tex_index)
                        if source_tex_index is not None
                        else None
                    ),
                    target_final_index=None,
                    decision=source_rejection,
                    reason=source_reason,
                )
            )
            continue
        assert source_tex_index is not None
        source_final_index = mapping.get(source_tex_index)
        if source_final_index is None:
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=None,
                    source_final_index=None,
                    target_final_index=None,
                    decision="source_absent",
                    reason="source statement is excluded from the final union",
                )
            )
            continue
        if mention.resolution_status == "ambiguous":
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=None,
                    source_final_index=source_final_index,
                    target_final_index=None,
                    decision="ambiguous",
                    reason="TeX mention has ambiguous target evidence",
                )
            )
            continue
        if mention.resolution_status != "linked":
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=None,
                    source_final_index=source_final_index,
                    target_final_index=None,
                    decision="orphaned",
                    reason="TeX mention has no linked target",
                )
            )
            continue

        target = graph.target_by_id[mention.target_ids[0]]
        if target.target_kind != "statement":
            totals.non_statement_targets_dropped += 1
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=None,
                    source_final_index=source_final_index,
                    target_final_index=None,
                    decision="non_statement_target",
                    target_kind=target.target_kind,
                    reason="canonical TeX target kind is not theorem-like",
                )
            )
            continue
        target_tex_index = _target_tex_index(target, graph=graph)
        target_final_index = mapping.get(target_tex_index)
        if target_final_index is None:
            totals.missing_or_excluded_targets += 1
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=None,
                    decision="target_absent",
                    target_kind=target.target_kind,
                    reason="target statement is excluded from the final union",
                )
            )
            continue
        if source_final_index == target_final_index:
            totals.self_targets_dropped += 1
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=target_final_index,
                    decision="self_target",
                    target_kind=target.target_kind,
                    reason="source and target map to the same final statement",
                )
            )
            continue

        totals.eligible_statement_edges += 1
        source_statement = final_registry[source_final_index]
        target_statement = final_registry[target_final_index]
        references = required_resolver_reference_list(
            source_statement,
            position=source_final_index,
        )
        target_type, target_locators = _target_identity(target, target_statement)
        correlated = [
            reference
            for reference in references
            if reference.get("citation") is None
            and _correlates_reference(
                reference,
                mention=mention,
                target_type=target_type,
                target_locators=target_locators,
            )
        ]
        existing_target = [
            reference
            for reference in references
            if reference.get("citation") is None
            and ReferenceResolutionState.from_payload(reference).primary_index
            == target_final_index
        ]
        conflicting = [
            reference
            for reference in correlated
            if ReferenceResolutionState.from_payload(reference).primary_index
            != target_final_index
        ]
        if conflicting:
            replaced_indices = tuple(
                sorted(
                    {
                        state.primary_index
                        for reference in conflicting
                        if (
                            state := ReferenceResolutionState.from_payload(reference)
                        ).primary_index
                        is not None
                    }
                )
            )
            for reference in correlated:
                _apply_statement_target_state(
                    reference,
                    target_final_index=target_final_index,
                    target_statement=target_statement,
                    method="tex_source_graph_override",
                )
            source_statement["references"] = references
            totals.conflicts += 1
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=target_final_index,
                    decision="conflict_overridden",
                    target_kind=target.target_kind,
                    replaced_final_indices=replaced_indices,
                    reason="canonical mention identity correlates both evidence sources",
                )
            )
            continue
        if correlated or existing_target:
            totals.corroborated_existing_edges += 1
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=target_tex_index,
                    source_final_index=source_final_index,
                    target_final_index=target_final_index,
                    decision="corroborated",
                    target_kind=target.target_kind,
                )
            )
            continue

        locator_collision = _has_uncorrelated_locator_collision(
            references,
            target_type=target_type,
            target_locators=target_locators,
        )
        references.append(
            _tex_reference_payload(
                mention=mention,
                target=target,
                target_final_index=target_final_index,
                target_statement=target_statement,
            )
        )
        source_statement["references"] = references
        totals.newly_projected_edges += 1
        decisions.append(
            TexEdgeDecision(
                mention_id=mention.mention_id,
                owner_kind=mention.owner_kind,
                source_tex_index=source_tex_index,
                target_tex_index=target_tex_index,
                source_final_index=source_final_index,
                target_final_index=target_final_index,
                decision=(
                    "identity_collision_retained" if locator_collision else "projected"
                ),
                target_kind=target.target_kind,
                reason=(
                    "locator collision has a different canonical statement type"
                    if locator_collision
                    else None
                ),
            )
        )

    for position, statement in enumerate(projected):
        _deduplicate_forward_edges(statement, position=position)
    attach_used_by_links(projected)
    return TexReferenceProjectionResult(
        schema_version=TEX_REFERENCE_PROJECTION_SCHEMA_VERSION,
        policy_version=TEX_REFERENCE_PROJECTION_POLICY_VERSION,
        statements=tuple(projected),
        decisions=tuple(decisions),
        totals=totals.freeze(),
    )


def project_reconciled_tex_statement_reference_edges(
    statements: Sequence[Mapping[str, Any]],
    *,
    tex_result: TexExtractionResult,
    reconciliation: ReconciliationResult,
) -> TexReferenceProjectionResult:
    """Consume the validated reconciliation sidecar without string heuristics."""

    reconciled_by_index = {item.tex_index: item for item in reconciliation.tex_results}
    if len(reconciled_by_index) != len(reconciliation.tex_results):
        raise ValueError("reconciliation contains duplicate TeX statement indices")
    if len(reconciled_by_index) != len(tex_result.statements):
        raise ValueError("reconciliation does not cover every TeX statement identity")
    for tex_index, tex_statement in enumerate(tex_result.statements):
        reconciled = reconciled_by_index.get(tex_index)
        if reconciled is None or reconciled.tex_id != tex_statement.tex_id:
            raise ValueError(
                "reconciliation TeX identity does not match the source artifact at "
                f"index {tex_index}"
            )
    accepted_proof_ids = {
        proof.proof_id
        for statement in reconciliation.tex_results
        for proof in statement.proofs
        if proof.strictly_after_owner
        and (
            proof.accepted_for_attachment or proof.classification == "already_complete"
        )
    }
    return project_tex_statement_reference_edges(
        statements,
        tex_result=tex_result,
        tex_index_to_final_index=dict(reconciliation.tex_index_to_final_index),
        accepted_proof_ids=accepted_proof_ids,
    )


__all__ = [
    "TEX_REFERENCE_PROJECTION_POLICY_VERSION",
    "TEX_REFERENCE_PROJECTION_SCHEMA_VERSION",
    "TexEdgeDecision",
    "TexEdgeDecisionKind",
    "TexReferenceProjectionResult",
    "TexReferenceProjectionTotals",
    "project_reconciled_tex_statement_reference_edges",
    "project_tex_statement_reference_edges",
]
