"""Project trusted TeX statement references onto the final statement graph.

The ordinary resolver runs first.  This module then remaps source-graph edges
through reconciliation's TeX-to-final index mapping, merges them with resolved
textual references, and rebuilds reverse ``used_by`` links exactly once.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
)
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexReferenceMention,
    TexReferenceTarget,
)

from .contracts import (
    InternalReferenceResolverStatementPayload,
    ResolverReferencePayload,
    build_internal_reference_resolver_statements,
    required_resolver_reference_list,
)
from .resolver import attach_used_by_links


TexEdgeDecisionKind = Literal[
    "corroborated",
    "projected",
    "conflict_overridden",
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
    replaced_final_indices: tuple[int, ...] = ()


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
        previous_tex_index = final_owners.get(final_index)
        if previous_tex_index is not None:
            raise ValueError(
                "TeX-to-final mapping must be one-to-one; final index "
                f"{final_index} is mapped from TeX indices "
                f"{previous_tex_index} and {tex_index}"
            )
        output[tex_index] = final_index
        final_owners[final_index] = tex_index
    return output


def _proof_source_tex_index(
    mention: TexReferenceMention,
    *,
    tex_result: TexExtractionResult,
    tex_index_by_id: Mapping[str, int],
    accepted_proof_ids: Collection[str],
) -> tuple[int | None, TexEdgeDecisionKind | None]:
    if mention.owner_id not in accepted_proof_ids:
        return None, "proof_not_accepted"
    proof = next(
        (
            candidate
            for candidate in tex_result.proof_candidates
            if candidate.proof_id == mention.owner_id
        ),
        None,
    )
    if proof is None:
        raise ValueError(
            f"proof reference {mention.mention_id!r} has unknown owner {mention.owner_id!r}"
        )
    ownership = proof.ownership
    if (
        ownership.association_status != "associated"
        or not ownership.owner_statement_id
        or not ownership.eligible_by_source_order
    ):
        return None, "proof_unowned"
    source_tex_index = tex_index_by_id.get(ownership.owner_statement_id)
    if source_tex_index is None:
        raise ValueError(
            f"proof {proof.proof_id!r} owns unknown TeX statement "
            f"{ownership.owner_statement_id!r}"
        )
    return source_tex_index, None


def _source_tex_index(
    mention: TexReferenceMention,
    *,
    tex_result: TexExtractionResult,
    tex_index_by_id: Mapping[str, int],
    accepted_proof_ids: Collection[str],
) -> tuple[int | None, TexEdgeDecisionKind | None]:
    if mention.owner_kind == "statement":
        source_tex_index = tex_index_by_id.get(mention.owner_id)
        if source_tex_index is None:
            raise ValueError(
                f"statement reference {mention.mention_id!r} has unknown owner "
                f"{mention.owner_id!r}"
            )
        return source_tex_index, None
    return _proof_source_tex_index(
        mention,
        tex_result=tex_result,
        tex_index_by_id=tex_index_by_id,
        accepted_proof_ids=accepted_proof_ids,
    )


def _target_tex_index(
    target: TexReferenceTarget,
    *,
    tex_index_by_id: Mapping[str, int],
) -> int:
    if not target.statement_id:
        raise ValueError(
            f"statement target {target.target_id!r} is missing statement identity"
        )
    target_tex_index = tex_index_by_id.get(target.statement_id)
    if target_tex_index is None:
        raise ValueError(
            f"statement target {target.target_id!r} points to unknown TeX statement "
            f"{target.statement_id!r}"
        )
    return target_tex_index


def _normalized_locator(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return normalize_label_canonical(value) or ""


def _reference_matches_target_locator(
    reference: Mapping[str, Any], target: TexReferenceTarget
) -> bool:
    expected = {
        locator
        for locator in (
            _normalized_locator(target.display_number),
            _normalized_locator(target.latex_label),
        )
        if locator
    }
    if not expected:
        return False
    observed = {
        locator
        for locator in (
            _normalized_locator(reference.get("target")),
            _normalized_locator(reference.get("citation_statement_number")),
            _normalized_locator(reference.get("citation_locator")),
        )
        if locator
    }
    return bool(expected & observed)


def _tex_reference_payload(
    *,
    target_final_index: int,
    target_statement: InternalReferenceResolverStatementPayload,
) -> ResolverReferencePayload:
    payload: ResolverReferencePayload = {
        "resolved_index": target_final_index,
        "resolution_method": "tex_source_graph",
        "resolution_confidence": "high",
    }
    statement_type = target_statement.get("type")
    if isinstance(statement_type, str) and statement_type:
        payload["resolved_type"] = statement_type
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
        target_index = _strict_int(reference.get("resolved_index"))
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
    """Overlay eligible TeX edges and recompute the final reverse graph.

    ``accepted_proof_ids`` must come from reconciliation after exact OCR proof
    location and the strict proof-after-owner check have succeeded.
    """

    projected = build_internal_reference_resolver_statements(statements)
    final_registry = _statement_index_registry(projected)
    mapping = _validated_mapping(
        tex_index_to_final_index,
        tex_statement_count=len(tex_result.statements),
        final_indices=final_registry,
    )
    tex_index_by_id = {
        statement.tex_id: tex_index
        for tex_index, statement in enumerate(tex_result.statements)
    }
    if len(tex_index_by_id) != len(tex_result.statements):
        raise ValueError("TeX statement identities must be unique")
    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    if len(target_by_id) != len(tex_result.reference_targets):
        raise ValueError("TeX reference target identities must be unique")

    decisions: list[TexEdgeDecision] = []
    totals = _MutableTotals()

    for mention in tex_result.reference_mentions:
        totals.mentions_considered += 1
        source_tex_index, source_rejection = _source_tex_index(
            mention,
            tex_result=tex_result,
            tex_index_by_id=tex_index_by_id,
            accepted_proof_ids=accepted_proof_ids,
        )
        if source_rejection is not None:
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=None,
                    target_tex_index=None,
                    source_final_index=None,
                    target_final_index=None,
                    decision=source_rejection,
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
                )
            )
            continue
        if mention.resolution_status == "ambiguous" or len(mention.target_ids) > 1:
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=None,
                    source_final_index=source_final_index,
                    target_final_index=None,
                    decision="ambiguous",
                )
            )
            continue
        if mention.resolution_status != "linked" or len(mention.target_ids) != 1:
            decisions.append(
                TexEdgeDecision(
                    mention_id=mention.mention_id,
                    owner_kind=mention.owner_kind,
                    source_tex_index=source_tex_index,
                    target_tex_index=None,
                    source_final_index=source_final_index,
                    target_final_index=None,
                    decision="orphaned",
                )
            )
            continue

        target_id = mention.target_ids[0]
        target = target_by_id.get(target_id)
        if target is None:
            totals.invalid_mappings += 1
            raise ValueError(
                f"linked TeX reference {mention.mention_id!r} has unknown target "
                f"{target_id!r}"
            )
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
                )
            )
            continue
        target_tex_index = _target_tex_index(target, tex_index_by_id=tex_index_by_id)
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
                )
            )
            continue

        totals.eligible_statement_edges += 1
        source_statement = final_registry[source_final_index]
        references = required_resolver_reference_list(
            source_statement, position=source_final_index
        )
        if any(
            _strict_int(reference.get("resolved_index")) == target_final_index
            and reference.get("citation") is None
            for reference in references
        ):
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
                )
            )
            continue

        conflicting_references = [
            reference
            for reference in references
            if _strict_int(reference.get("resolved_index")) is not None
            and _strict_int(reference.get("resolved_index")) != target_final_index
            and _reference_matches_target_locator(reference, target)
        ]
        if conflicting_references:
            replaced_indices = tuple(
                sorted(
                    {
                        index
                        for reference in conflicting_references
                        if (index := _strict_int(reference.get("resolved_index")))
                        is not None
                    }
                )
            )
            for reference in conflicting_references:
                reference["resolved_index"] = target_final_index
                reference["resolution_method"] = "tex_source_graph_override"
                reference["resolution_confidence"] = "high"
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
                    replaced_final_indices=replaced_indices,
                )
            )
            continue

        references.append(
            _tex_reference_payload(
                target_final_index=target_final_index,
                target_statement=final_registry[target_final_index],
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
                decision="projected",
            )
        )

    for position, statement in enumerate(projected):
        _deduplicate_forward_edges(statement, position=position)
    attach_used_by_links(projected)
    return TexReferenceProjectionResult(
        schema_version=1,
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
    "TexEdgeDecision",
    "TexEdgeDecisionKind",
    "TexReferenceProjectionResult",
    "TexReferenceProjectionTotals",
    "project_reconciled_tex_statement_reference_edges",
    "project_tex_statement_reference_edges",
]
