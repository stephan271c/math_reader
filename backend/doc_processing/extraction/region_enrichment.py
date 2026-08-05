"""Attach reference resolution and source regions to extracted statements.

Reference resolution owns statement-to-statement and equation target links. This
module coordinates that resolver with validation-gated statement offsets and
best-effort proof offsets/regions derived after a statement boundary is
accepted.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, cast

from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    resolve_span_regions,
)
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.layout.geometry import line_regions_within_page_ratio
from doc_processing.layout.geometry import page_meta_by_index
from doc_processing.references.contracts import (
    InternalReferenceResolverStatementPayload,
)
from doc_processing.references.resolver import resolve_reference_graph
from doc_processing.references.resolved_graph import ResolvedReferenceGraph
from doc_processing.references.prepared_tex_references import (
    PreparedTexReferenceView,
    prepare_tex_reference_view,
)
from doc_processing.references.stats import ResolutionStats
from doc_processing.references.summary import build_reference_resolution_summary
from doc_processing.references.tex_overlay import (
    TexEdgeDecision,
    TexReferenceProjectionResult,
    TexReferenceProjectionOutcome,
    TexReferenceProjectionTotals,
    classify_tex_reference_projection_outcome,
    project_reconciled_tex_equation_evidence,
    project_reconciled_tex_statement_reference_graph,
)
from doc_processing.reconciliation import ReconciliationPolicy, ReconciliationResult
from doc_processing.reconciliation.contracts import (
    ProofDecisionKind,
    ReconciledStatementPayload,
    StatementTextOrigin,
)
from doc_processing.reconciliation.reconciler import _reconcile_admitted_statements
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.reconciliation.statement_body_repair import (
    StatementBodyRepairDecision,
)
from doc_processing.statement_location_contracts import (
    BoundaryEvidence,
    MAX_LOCATION_ATOM_REGIONS,
    STATEMENT_LOCATION_METHODS,
    STRUCTURAL_PAGE_GAP_ANOMALY,
    StatementLocationMethod,
)
from doc_processing.statement_span_validation import (
    STATEMENT_SPAN_MATCH_KINDS,
    StatementSpanValidation,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import TexExtractionResult

from .contracts import EnrichmentConfig, ExtractionPart, ExtractionStageResult
from .parts import FlattenedStatement, flatten_statement_payloads_strict
from .proof_assignment import ProofOwnerDecision, ProofOwnerRequest
from .location_evidence import (
    LocationAtomSourceKind,
    PartLocalAtomProjection,
    StatementLocationAtom,
    StatementLocationPayload,
    apply_statement_highlight_safety_guard,
    normalize_statement_location_atoms,
    prepared_scope_key,
    project_part_local_proof_atoms,
    statement_location_is_canonical,
    statement_location_payload,
)
from .statement_location import (
    CanonicalStatementLocation,
    StatementLocationRequest,
    StatementRowLocationResult,
    _proof_location_from_decision,
    locate_statement_rows_joint,
)
from .prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchScope,
)
from .statement_spans import (
    LocatedSpan,
    StatementBoundaryScopeKey,
    build_next_statement_boundary_index,
    recover_partial_statement_span,
    statement_span_needs_recovery,
    validate_statement_span,
)
from .statement_offsets import (
    StatementRecoveryCandidateResult,
    StatementRecoverySpanMatch,
    statement_recovery_candidate_from_match,
)

RegionEnrichmentStatement = InternalReferenceResolverStatementPayload
StatementSpanCounts = dict[str, int]
StatementPublicationOutcome = TexReferenceProjectionOutcome
StatementLocationEvidencePair = tuple[
    StatementLocationPayload | None,
    StatementLocationPayload | None,
]
_LARGE_STATEMENT_PAGE_RATIO = 0.50
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StructuralReconciliationStageResult:
    extraction: ExtractionStageResult
    reconciliation: ReconciliationResult
    statements: tuple[ReconciledStatementPayload, ...]
    statement_part_contexts: Mapping[int, ExtractionPart]
    parts_processed: int
    parts_skipped: int
    provenance_by_final_index: Mapping[int, StatementBodyRepairDecision]
    statement_location_results: Mapping[int, StatementRowLocationResult] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )
    statement_search_context: PreparedStatementSearchContext = field(
        default_factory=PreparedStatementSearchContext,
        compare=False,
        repr=False,
    )


@dataclass(frozen=True, slots=True)
class GeometryEnrichmentStageResult:
    structural: StructuralReconciliationStageResult
    statements: tuple[InternalReferenceResolverStatementPayload, ...]
    highlighted_statements: int
    statement_span_counts: Mapping[str, int]
    proof_span_counts: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _TrustedProofClaim:
    span: TextSpan
    geometry_method: StatementLocationMethod
    source_location_method: str
    proof_text_origin: StatementTextOrigin
    decision: ProofDecisionKind


@dataclass(frozen=True, slots=True)
class _TrustedProofAuthority:
    """One trusted reservation and its final publication decision."""

    source_index: int
    claim: _TrustedProofClaim
    reservation: ProofOwnerRequest
    decision: ProofOwnerDecision


@dataclass(slots=True)
class _DeferredProofAttachment:
    statement: RegionEnrichmentStatement
    proof_text: str | None
    prepared_scope: PreparedStatementSearchScope
    statement_atoms: tuple[StatementLocationAtom, ...]
    proof_atoms: tuple[StatementLocationAtom, ...]
    proof_span: LocatedSpan
    canonical_proof_span: LocatedSpan
    proof_pdf_regions: list[PdfRegion]
    proof_line_regions: list[LineRegion]
    proof_validation: StatementSpanValidation | None


def _publish_final_proof_attachments(
    attachments: Sequence[_DeferredProofAttachment],
    *,
    document_markdown: str,
    layout_context: PdfBackedDocumentLayoutContext,
    config: EnrichmentConfig,
    search_context: PreparedStatementSearchContext,
) -> None:
    projected_proof_atoms = project_part_local_proof_atoms(
        tuple(
            PartLocalAtomProjection(
                prepared_scope=attachment.prepared_scope,
                proof_text=attachment.proof_text,
                statement_atoms=attachment.statement_atoms,
                proof_atoms=attachment.proof_atoms,
            )
            for attachment in attachments
        ),
        context=search_context,
    )
    for attachment, proof_atoms in zip(attachments, projected_proof_atoms, strict=True):
        attach_proof_location(
            attachment.statement,
            proof_span=attachment.canonical_proof_span,
            proof_pdf_regions=attachment.proof_pdf_regions,
            proof_line_regions=attachment.proof_line_regions,
            validation=attachment.proof_validation,
            location_evidence_span=attachment.proof_span,
            atoms=_atoms_with_geometry(
                proof_atoms,
                document_markdown=document_markdown,
                layout_context=layout_context,
                config=config,
            ),
        )


def _prepared_scope_for_part(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    context: PreparedStatementSearchContext,
) -> PreparedStatementSearchScope:
    if extraction_part is None:
        return context.prepare_scope(
            scope_id="document",
            raw_text=document_markdown,
            document_start=0,
        )
    return context.prepare_scope(
        scope_id=(
            f"part:{extraction_part.part_name}:{extraction_part.source_chunk_id}"
        ),
        raw_text=extraction_part.source_text,
        document_start=extraction_part.source_start,
    )


def _statement_boundary_scope_key(
    extraction_part: ExtractionPart | None,
    *,
    document_length: int,
) -> StatementBoundaryScopeKey:
    if extraction_part is None:
        return ("document", "document", 0, document_length)
    return (
        extraction_part.part_name,
        extraction_part.source_chunk_id,
        extraction_part.source_start,
        extraction_part.source_end,
    )


def _trusted_boundary_evidence(
    claim: _TrustedProofClaim,
) -> BoundaryEvidence:
    if claim.source_location_method == "heading":
        return "paragraph_boundary"
    if claim.geometry_method == "exact_raw":
        return "raw_exact"
    if claim.geometry_method == "exact_normalized":
        return "normalized_token"
    return "ordered_alignment"


def _trusted_geometry_method(source_method: str) -> StatementLocationMethod:
    if source_method in STATEMENT_LOCATION_METHODS:
        return cast(StatementLocationMethod, source_method)
    if source_method == "exact_tokens":
        return "exact_normalized"
    if source_method in {"edge_tokens", "heading", "internal_tokens"}:
        return "aligned_two_sided"
    raise ValueError(f"unsupported trusted proof location method: {source_method}")


def _trusted_proof_owner_request(
    *,
    owner_index: int,
    prepared_scope: PreparedStatementSearchScope,
    proof_text: str,
    owner_span: tuple[int, int] | None,
    trusted_claim: _TrustedProofClaim,
    context: PreparedStatementSearchContext,
) -> ProofOwnerRequest:
    source_start = trusted_claim.span.start - prepared_scope.document_start
    source_end = trusted_claim.span.end - prepared_scope.document_start
    if not (0 <= source_start < source_end <= len(prepared_scope.raw_text)):
        raise ValueError("trusted proof span must belong to its originating part")
    boundary_evidence = _trusted_boundary_evidence(trusted_claim)
    candidate = replace(
        statement_recovery_candidate_from_match(
            prepared_scope,
            context.prepare_query(proof_text),
            StatementRecoverySpanMatch(
                span=(source_start, source_end),
                strategy="direct",
                is_prefix_fallback=False,
            ),
            tier="light_exact",
        ),
        method=trusted_claim.geometry_method,
        start_evidence=boundary_evidence,
        end_evidence=boundary_evidence,
    )
    return ProofOwnerRequest(
        owner_index=owner_index,
        prepared_scope=prepared_scope,
        proof_text=proof_text,
        owner_span=owner_span,
        candidate_result=StatementRecoveryCandidateResult((candidate,)),
        fixed_decision=ProofOwnerDecision(
            owner_index=owner_index,
            selected_candidate=candidate,
            reason=(
                f"fixed_{trusted_claim.proof_text_origin}_{trusted_claim.decision}_"
                f"{trusted_claim.source_location_method}"
            ),
            tie_count=1,
        ),
    )


_AdmittedGeometryStatement = tuple[
    int,
    ExtractionPart | None,
    str,
    CanonicalStatementLocation | None,
    StatementRowLocationResult | None,
    _TrustedProofAuthority | None,
]


def _candidate_spans_overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[0] < second[1] and second[0] < first[1]


def _settle_trusted_proof_authority(
    authorities: Mapping[int, _TrustedProofAuthority],
) -> dict[int, _TrustedProofAuthority]:
    """Abstain conflicting trusted owners without releasing their reservations."""

    by_scope: dict[tuple[str, int, int], list[_TrustedProofAuthority]] = {}
    for authority in authorities.values():
        by_scope.setdefault(
            prepared_scope_key(authority.reservation.prepared_scope), []
        ).append(authority)

    settled = dict(authorities)
    for scope_key, scoped in by_scope.items():
        conflict_counts: dict[int, int] = {}
        for left_index, left in enumerate(scoped):
            left_candidate = left.reservation.fixed_decision
            if left_candidate is None or left_candidate.selected_candidate is None:
                continue
            for right in scoped[left_index + 1 :]:
                right_candidate = right.reservation.fixed_decision
                if (
                    right_candidate is None
                    or right_candidate.selected_candidate is None
                    or not _candidate_spans_overlap(
                        left_candidate.selected_candidate.document_span,
                        right_candidate.selected_candidate.document_span,
                    )
                ):
                    continue
                conflict_counts[left.source_index] = (
                    conflict_counts.get(left.source_index, 0) + 1
                )
                conflict_counts[right.source_index] = (
                    conflict_counts.get(right.source_index, 0) + 1
                )

        if not conflict_counts:
            continue
        bounded_owner_indices = tuple(sorted(conflict_counts))[:5]
        logger.warning(
            "Conflicting trusted proof reservations omitted from final geometry: "
            "part_key=%s owner_indices=%s owner_count=%d owners_truncated=%s "
            "overlap_count=%d",
            scope_key,
            bounded_owner_indices,
            len(conflict_counts),
            len(conflict_counts) > len(bounded_owner_indices),
            sum(conflict_counts.values()) // 2,
        )
        for source_index, conflict_count in conflict_counts.items():
            authority = settled[source_index]
            settled[source_index] = replace(
                authority,
                decision=ProofOwnerDecision(
                    owner_index=authority.reservation.owner_index,
                    selected_candidate=None,
                    reason="proof_evidence_contended",
                    tie_count=conflict_count + 1,
                ),
            )
    return settled


def _supersede_carried_proof_selection(
    carried: StatementRowLocationResult,
    *,
    source_index: int,
    trusted_authorities: Sequence[_TrustedProofAuthority],
) -> StatementRowLocationResult:
    decision = carried.proof_decision
    if decision is None or decision.selected_candidate is None:
        return carried
    candidate = decision.selected_candidate
    carried_scope_key = prepared_scope_key(carried.prepared_scope)
    if not any(
        authority.source_index != source_index
        and prepared_scope_key(authority.reservation.prepared_scope)
        == carried_scope_key
        and authority.reservation.fixed_decision is not None
        and authority.reservation.fixed_decision.selected_candidate is not None
        and _candidate_spans_overlap(
            candidate.document_span,
            authority.reservation.fixed_decision.selected_candidate.document_span,
        )
        for authority in trusted_authorities
    ):
        return carried

    abstention = replace(
        decision,
        selected_candidate=None,
        reason="superseded_by_trusted_proof",
        direction=None,
        distance=None,
    )
    request = ProofOwnerRequest(
        owner_index=decision.owner_index,
        prepared_scope=carried.prepared_scope,
        proof_text=carried.proof_text or "",
        owner_span=carried.location.document_span,
        candidate_result=carried.proof_candidate_result,
        outside_part_occurrence_count=carried.proof_global_occurrence_count,
        fixed_decision=abstention,
    )
    return replace(
        carried,
        proof_location=_proof_location_from_decision(abstention, request),
        proof_atoms=(),
        proof_decision=abstention,
    )


def _prepare_location_authority(
    statements: Sequence[RegionEnrichmentStatement],
    *,
    document_markdown: str,
    statement_part_contexts: Mapping[int, ExtractionPart],
    trusted_statement_locations: Mapping[int, CanonicalStatementLocation],
    trusted_proof_claims: Mapping[int, _TrustedProofClaim],
    carried_statement_locations: Mapping[int, StatementRowLocationResult],
    suppressed_proof_locations: frozenset[int],
    search_context: PreparedStatementSearchContext,
) -> tuple[
    list[_AdmittedGeometryStatement],
    dict[int, StatementRowLocationResult],
]:
    """Carry final decisions and run fallback only for unresolved rows."""

    admitted_inputs: list[
        tuple[
            int,
            ExtractionPart | None,
            str,
            CanonicalStatementLocation | None,
            StatementRowLocationResult | None,
        ]
    ] = []
    trusted_authorities: dict[int, _TrustedProofAuthority] = {}
    for statement_index, statement in enumerate(statements):
        source_index = _required_int_field(
            statement,
            position=statement_index,
            field_name="index",
            context="region enrichment statement",
        )
        statement_text = _required_str_field(
            statement,
            position=statement_index,
            field_name="statement",
            context="region enrichment statement",
        )
        extraction_part = statement_part_contexts.get(source_index)
        trusted_statement_location = trusted_statement_locations.get(source_index)
        carried_statement_location = carried_statement_locations.get(source_index)
        admitted_inputs.append(
            (
                source_index,
                extraction_part,
                statement_text,
                trusted_statement_location,
                carried_statement_location,
            )
        )
        proof_text = (
            None
            if source_index in suppressed_proof_locations
            else statement.get("proof")
        )
        trusted_claim = trusted_proof_claims.get(source_index)
        if trusted_claim is None or not isinstance(proof_text, str) or not proof_text:
            continue
        prepared_scope = _prepared_scope_for_part(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            context=search_context,
        )
        reservation = _trusted_proof_owner_request(
            owner_index=-(statement_index + 1),
            prepared_scope=prepared_scope,
            proof_text=proof_text,
            owner_span=(
                trusted_statement_location.location.document_span
                if trusted_statement_location is not None
                else carried_statement_location.location.document_span
                if carried_statement_location is not None
                else None
            ),
            trusted_claim=trusted_claim,
            context=search_context,
        )
        fixed_decision = reservation.fixed_decision
        if fixed_decision is None:  # Protected by the trusted request constructor.
            raise AssertionError("trusted proof reservation lost its fixed decision")
        trusted_authorities[source_index] = _TrustedProofAuthority(
            source_index=source_index,
            claim=trusted_claim,
            reservation=reservation,
            decision=fixed_decision,
        )

    trusted_authorities = _settle_trusted_proof_authority(trusted_authorities)
    trusted_reservations = tuple(trusted_authorities.values())
    admitted: list[_AdmittedGeometryStatement] = []
    joint_positions: list[int] = []
    joint_requests: list[StatementLocationRequest] = []
    proof_owner_peers: list[ProofOwnerRequest] = []
    for statement_index, (statement, admitted_input) in enumerate(
        zip(statements, admitted_inputs, strict=True)
    ):
        (
            source_index,
            extraction_part,
            statement_text,
            trusted_statement_location,
            carried_statement_location,
        ) = admitted_input
        trusted_proof_authority = trusted_authorities.get(source_index)
        if carried_statement_location is not None:
            carried_statement_location = _supersede_carried_proof_selection(
                carried_statement_location,
                source_index=source_index,
                trusted_authorities=trusted_reservations,
            )
        admitted.append(
            (
                source_index,
                extraction_part,
                statement_text,
                trusted_statement_location,
                carried_statement_location,
                trusted_proof_authority,
            )
        )
        proof_text = (
            None
            if source_index in suppressed_proof_locations
            else statement.get("proof")
        )
        normalized_proof_text = proof_text if isinstance(proof_text, str) else None
        peer_index = -(statement_index + 1)
        prepared_scope = _prepared_scope_for_part(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            context=search_context,
        )
        if trusted_proof_authority is not None:
            proof_owner_peers.append(trusted_proof_authority.reservation)
            if (
                trusted_statement_location is not None
                or carried_statement_location is not None
            ):
                continue
            joint_positions.append(statement_index)
            joint_requests.append(
                StatementLocationRequest(statement_text, extraction_part, None)
            )
            continue
        if (
            carried_statement_location is not None
            and carried_statement_location.proof_text == normalized_proof_text
        ):
            proof_owner_peers.append(
                ProofOwnerRequest(
                    owner_index=peer_index,
                    prepared_scope=carried_statement_location.prepared_scope,
                    proof_text=carried_statement_location.proof_text or "",
                    owner_span=carried_statement_location.location.document_span,
                    candidate_result=carried_statement_location.proof_candidate_result,
                    outside_part_occurrence_count=(
                        carried_statement_location.proof_global_occurrence_count
                    ),
                    fixed_decision=(
                        replace(
                            carried_statement_location.proof_decision,
                            owner_index=peer_index,
                        )
                        if carried_statement_location.proof_decision is not None
                        else None
                    ),
                )
            )
            continue
        if trusted_statement_location is not None and (
            not isinstance(proof_text, str) or not proof_text.strip()
        ):
            proof_owner_peers.append(
                ProofOwnerRequest(
                    owner_index=peer_index,
                    prepared_scope=prepared_scope,
                    proof_text="",
                    owner_span=trusted_statement_location.location.document_span,
                    candidate_result=StatementRecoveryCandidateResult(()),
                )
            )
            continue
        joint_positions.append(statement_index)
        joint_requests.append(
            StatementLocationRequest(
                statement_text,
                extraction_part,
                proof_text if isinstance(proof_text, str) else None,
            )
        )
    fallback_rows = (
        locate_statement_rows_joint(
            joint_requests,
            document_markdown=document_markdown,
            search_context=search_context,
            proof_owner_peers=proof_owner_peers,
        )
        if joint_requests
        else ()
    )
    return admitted, dict(zip(joint_positions, fallback_rows, strict=True))


@dataclass(frozen=True, slots=True)
class BaseReferenceGraphStageResult:
    geometry: GeometryEnrichmentStageResult
    graph: ResolvedReferenceGraph
    stats: ResolutionStats
    location_evidence_by_index: Mapping[int, StatementLocationEvidencePair]
    bbox_index_loaded: bool
    tex_reference_view: PreparedTexReferenceView | None = field(
        default=None,
        compare=False,
        repr=False,
    )


@dataclass(frozen=True, slots=True)
class TexReferenceProjectionStageResult:
    base: BaseReferenceGraphStageResult
    publication_graph: ResolvedReferenceGraph
    decisions: tuple[TexEdgeDecision, ...]
    totals: TexReferenceProjectionTotals | None
    outcome: StatementPublicationOutcome


@dataclass(frozen=True, slots=True)
class StatementPublicationStageResult:
    resolved_statements: dict[str, Any]
    enrichment: dict[str, Any]
    reconciliation_summary: ReconciliationObservabilitySummary | None
    outcome: StatementPublicationOutcome


def _empty_span_counts() -> StatementSpanCounts:
    return {kind: 0 for kind in STATEMENT_SPAN_MATCH_KINDS}


def _empty_proof_span_counts() -> StatementSpanCounts:
    return {
        "following": 0,
        "preceding": 0,
        "rejected_ambiguous_preceding": 0,
        "cross_part_mismatch": 0,
        "unlocated": 0,
    }


def _required_int_field(
    payload: Mapping[str, Any],
    *,
    position: int,
    field_name: str,
    context: str,
) -> int:
    value = payload.get(field_name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"{context} at position {position} field {field_name!r} "
            "must be a non-boolean integer"
        )
    return value


def _required_str_field(
    payload: Mapping[str, Any],
    *,
    position: int,
    field_name: str,
    context: str,
) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str):
        raise ValueError(
            f"{context} at position {position} field {field_name!r} must be a string"
        )
    return value


def _flatten_extraction_parts(
    parts: Sequence[ExtractionPart],
) -> tuple[tuple[FlattenedStatement, ...], dict[int, ExtractionPart], int]:
    flattened = flatten_statement_payloads_strict(
        (part.part_name, part.payload) for part in parts
    )
    parts_by_name = {part.part_name: part for part in parts}
    part_sources = {
        part_name: parts_by_name[part_name]
        for part_name in flattened.valid_part_names
        if part_name in parts_by_name
    }
    statement_part_contexts: dict[int, ExtractionPart] = {}
    for position, statement in enumerate(flattened.statements):
        statement_index = statement.index
        part_name = statement.part_file
        if part_name not in part_sources:
            raise ValueError(
                f"flattened statement at position {position} field 'part_file' "
                f"references unknown extraction part {part_name!r}"
            )
        statement_part_contexts[statement_index] = part_sources[part_name]

    return flattened.statements, statement_part_contexts, flattened.skipped


def _pre_reconciliation_locations(
    statements: Sequence[FlattenedStatement],
    *,
    statement_part_contexts: dict[int, ExtractionPart],
    document_markdown: str,
    search_context: PreparedStatementSearchContext | None = None,
) -> dict[int, StatementRowLocationResult]:
    """Admit chunk-confined LLM locations before the union changes identities."""

    statement_list = list(statements)
    row_results = locate_statement_rows_joint(
        [
            StatementLocationRequest(
                statement_text=statement.statement,
                extraction_part=statement_part_contexts.get(statement.index),
                proof_text=statement.proof,
            )
            for statement in statement_list
        ],
        document_markdown=document_markdown,
        search_context=search_context or PreparedStatementSearchContext(),
    )
    return {
        statement.index: row_result
        for statement, row_result in zip(statement_list, row_results, strict=True)
    }


def _reconciled_part_contexts(
    statements: list[ReconciledStatementPayload],
    *,
    parts: Sequence[ExtractionPart],
    reconciliation_result: ReconciliationResult,
) -> dict[int, ExtractionPart]:
    by_origin = {
        (part.part_name, local_index): part
        for part in parts
        for local_index in range(len(part.payload["response"]))
    }
    contexts: dict[int, ExtractionPart] = {}
    global_context_indices = {
        proof.owner_final_index
        for proof in reconciliation_result.proof_decisions
        if proof.decision == "attached"
        and proof.proof_text_origin == "tex"
        and proof.owner_final_index is not None
    }
    for position, statement in enumerate(statements):
        source_index = _required_int_field(
            statement,
            position=position,
            field_name="index",
            context="reconciled statement",
        )
        if source_index in global_context_indices:
            continue
        part_name = statement.get("part_file")
        local_index = statement.get("part_statement_index")
        if isinstance(part_name, str) and isinstance(local_index, int):
            source = by_origin.get((part_name, local_index))
            if source is not None:
                contexts[source_index] = source
    return contexts


def _reconciled_location_results(
    statements: Sequence[FlattenedStatement],
    *,
    location_results: Mapping[int, StatementRowLocationResult],
    reconciled_statements: Sequence[ReconciledStatementPayload],
) -> dict[int, StatementRowLocationResult]:
    by_origin = {
        (statement.part_file, statement.part_statement_index): location_results.get(
            statement.index
        )
        for statement in statements
    }
    remapped: dict[int, StatementRowLocationResult] = {}
    for position, statement in enumerate(reconciled_statements):
        part_file = statement.get("part_file")
        part_statement_index = statement.get("part_statement_index")
        if not isinstance(part_file, str) or not isinstance(part_statement_index, int):
            continue
        result = by_origin.get((part_file, part_statement_index))
        if result is not None:
            remapped[position] = result
    return remapped


def attach_statement_location(
    statement: RegionEnrichmentStatement,
    *,
    statement_span: LocatedSpan,
    pdf_regions: list[PdfRegion],
    line_regions: list[LineRegion],
    validation: StatementSpanValidation | None = None,
    location_evidence_span: LocatedSpan | None = None,
    atoms: Sequence[StatementLocationAtom] = (),
) -> None:
    statement["markdown_start_offset"] = (
        statement_span.document_span[0]
        if statement_span.document_span is not None
        else None
    )
    statement["markdown_end_offset"] = (
        statement_span.document_span[1]
        if statement_span.document_span is not None
        else None
    )
    statement["pdf_regions"] = pdf_regions
    statement["line_regions"] = line_regions
    if validation is not None:
        cast(dict[str, Any], statement)["statement_location"] = (
            statement_location_payload(
                location_evidence_span or statement_span,
                validation,
                atoms=atoms,
            )
        )


def attach_proof_location(
    statement: RegionEnrichmentStatement,
    *,
    proof_span: LocatedSpan,
    proof_pdf_regions: list[PdfRegion],
    proof_line_regions: list[LineRegion],
    validation: StatementSpanValidation | None = None,
    location_evidence_span: LocatedSpan | None = None,
    atoms: Sequence[StatementLocationAtom] = (),
) -> None:
    statement["proof_markdown_start_offset"] = (
        proof_span.document_span[0] if proof_span.document_span is not None else None
    )
    statement["proof_markdown_end_offset"] = (
        proof_span.document_span[1] if proof_span.document_span is not None else None
    )
    statement["proof_pdf_regions"] = proof_pdf_regions
    statement["proof_line_regions"] = proof_line_regions
    if validation is not None:
        cast(dict[str, Any], statement)["proof_location"] = statement_location_payload(
            location_evidence_span or proof_span,
            validation,
            highlight_scope="proof",
            atoms=atoms,
        )


def _text_regions(
    *,
    layout_context: PdfBackedDocumentLayoutContext,
    span: tuple[int, int] | None,
    text: str,
    config: EnrichmentConfig,
) -> tuple[list[PdfRegion], list[LineRegion]]:
    if not text.strip():
        return [], []
    return resolve_span_regions(
        layout_context,
        start=span[0] if span is not None else None,
        end=span[1] if span is not None else None,
        fallback_text=text,
        max_block_span=config.highlight_max_block_span,
        topk=config.highlight_window_topk,
    )


def _location_with_geometry_anomalies(
    location: LocatedSpan,
    *,
    line_regions: list[LineRegion],
    layout_context: PdfBackedDocumentLayoutContext,
) -> tuple[LocatedSpan, bool]:
    """Apply page-layout safety facts to one independently located part."""

    if not line_regions:
        return location, False
    page_indices = sorted(
        {int(region["page_index"]) for region in line_regions if "page_index" in region}
    )
    structural_page_gap = any(
        right - left > 1 for left, right in zip(page_indices, page_indices[1:])
    )
    anomalies = set(location.anomalies)
    if structural_page_gap:
        anomalies.add(STRUCTURAL_PAGE_GAP_ANOMALY)
    if not line_regions_within_page_ratio(
        pdf_line_index=layout_context.region_resolver.pdf_line_index,
        line_regions=line_regions,
        max_page_ratio=_LARGE_STATEMENT_PAGE_RATIO,
    ):
        anomalies.add("large_page_extent")
    return replace(location, anomalies=tuple(sorted(anomalies))), structural_page_gap


def _publication_atoms(
    *,
    carried_atoms: Sequence[StatementLocationAtom],
    source_kind: LocationAtomSourceKind,
    location: LocatedSpan,
    canonical: bool,
    final_atom_decision: bool = False,
) -> tuple[StatementLocationAtom, ...]:
    """Project final canonical authority beside carried tight fragments."""

    atoms = [atom for atom in carried_atoms if not atom.canonical]
    if location.document_span is not None and location.location_method != "unlocated":
        primary = StatementLocationAtom(
            source_kind=source_kind,
            span=TextSpan(*location.document_span),
            method=location.location_method,
            start_evidence=location.start_evidence,
            end_evidence=location.end_evidence,
            canonical=canonical,
            fragment_shape=None,
            source_order=0,
            anomalies=location.anomalies,
            tie_count=location.tie_count,
            candidate_truncated=location.candidate_truncated,
        )
        if canonical or (
            not final_atom_decision and not atoms and primary.atomic_chunk_protection
        ):
            atoms.append(primary)
    return normalize_statement_location_atoms(atoms)


def _bounded_atom_geometry[T](regions: Sequence[T]) -> tuple[T, ...]:
    """Retain bounded first/last geometry for one independently stored atom."""

    if len(regions) <= MAX_LOCATION_ATOM_REGIONS:
        return tuple(regions)
    head_count = MAX_LOCATION_ATOM_REGIONS // 2
    return tuple(regions[:head_count]) + tuple(
        regions[-(MAX_LOCATION_ATOM_REGIONS - head_count) :]
    )


def _atoms_with_geometry(
    atoms: Sequence[StatementLocationAtom],
    *,
    document_markdown: str,
    layout_context: PdfBackedDocumentLayoutContext,
    config: EnrichmentConfig,
) -> tuple[StatementLocationAtom, ...]:
    enriched: list[StatementLocationAtom] = []
    for atom in atoms:
        atom_text = document_markdown[atom.span.start : atom.span.end]
        pdf_regions, line_regions = _text_regions(
            layout_context=layout_context,
            span=(atom.span.start, atom.span.end),
            text=atom_text,
            config=config,
        )
        atom_location = LocatedSpan(
            source_span=None,
            document_span=(atom.span.start, atom.span.end),
            location_method=atom.method,
            start_evidence=atom.start_evidence,
            end_evidence=atom.end_evidence,
            anomalies=tuple(
                anomaly
                for anomaly in atom.anomalies
                if anomaly not in {"large_page_extent", STRUCTURAL_PAGE_GAP_ANOMALY}
            ),
            tie_count=atom.tie_count,
            candidate_truncated=atom.candidate_truncated,
        )
        if line_regions:
            atom_location, structural_page_gap = _location_with_geometry_anomalies(
                atom_location,
                line_regions=line_regions,
                layout_context=layout_context,
            )
            if structural_page_gap:
                pdf_regions = []
                line_regions = []
        enriched.append(
            replace(
                atom,
                anomalies=atom_location.anomalies,
                pdf_regions=_bounded_atom_geometry(pdf_regions),
                line_regions=_bounded_atom_geometry(line_regions),
            )
        )
    return normalize_statement_location_atoms(enriched)


def _attach_statement_regions(
    statements: list[RegionEnrichmentStatement],
    *,
    document_markdown: str,
    statement_part_contexts: dict[int, ExtractionPart],
    layout_context: PdfBackedDocumentLayoutContext,
    config: EnrichmentConfig,
    trusted_statement_locations: Mapping[int, CanonicalStatementLocation] | None = None,
    trusted_proof_claims: Mapping[int, _TrustedProofClaim] | None = None,
    carried_statement_locations: Mapping[int, StatementRowLocationResult] | None = None,
    suppressed_proof_locations: frozenset[int] = frozenset(),
    search_context: PreparedStatementSearchContext | None = None,
) -> tuple[int, StatementSpanCounts, StatementSpanCounts]:
    highlighted_count = 0
    span_counts = _empty_span_counts()
    proof_span_counts = _empty_proof_span_counts()

    joint_search_context = search_context or PreparedStatementSearchContext()
    trusted_locations = trusted_statement_locations or {}
    carried_locations = carried_statement_locations or {}
    admitted, joint_results = _prepare_location_authority(
        statements,
        document_markdown=document_markdown,
        statement_part_contexts=statement_part_contexts,
        trusted_statement_locations=trusted_locations,
        trusted_proof_claims=trusted_proof_claims or {},
        carried_statement_locations=carried_locations,
        suppressed_proof_locations=suppressed_proof_locations,
        search_context=joint_search_context,
    )

    prepared: list[
        tuple[
            int,
            ExtractionPart | None,
            str,
            CanonicalStatementLocation | None,
            LocatedSpan,
            StatementRowLocationResult | None,
            _TrustedProofAuthority | None,
        ]
    ] = []
    for statement_index, (
        source_index,
        extraction_part,
        statement_text,
        trusted_statement_location,
        carried_statement_location,
        trusted_proof_authority,
    ) in enumerate(admitted):
        fallback_result = joint_results.get(statement_index)
        effective_carried_location = (
            carried_statement_location if fallback_result is None else fallback_result
        )
        trusted_statement_span = (
            trusted_statement_location.span
            if trusted_statement_location is not None
            else None
        )
        initial_statement_span = (
            trusted_statement_location.location
            if trusted_statement_location is not None
            else LocatedSpan(
                source_span=(
                    (
                        trusted_statement_location.source_span.start,
                        trusted_statement_location.source_span.end,
                    )
                    if trusted_statement_location is not None
                    and trusted_statement_location.source_span is not None
                    else None
                ),
                document_span=(
                    trusted_statement_span.start,
                    trusted_statement_span.end,
                ),
                location_method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
            )
            if trusted_statement_span is not None
            else effective_carried_location.location
            if effective_carried_location is not None
            else LocatedSpan(source_span=None, document_span=None)
        )
        prepared.append(
            (
                source_index,
                extraction_part,
                statement_text,
                trusted_statement_location,
                initial_statement_span,
                effective_carried_location,
                trusted_proof_authority,
            )
        )

    boundary_index = build_next_statement_boundary_index(
        statements=statements,
        statement_spans=[row[4] for row in prepared],
        statement_scope_keys=[
            _statement_boundary_scope_key(
                row[1], document_length=len(document_markdown)
            )
            for row in prepared
        ],
    )
    deferred_proof_attachments: list[_DeferredProofAttachment] = []
    for statement_index, statement in enumerate(statements):
        (
            source_index,
            extraction_part,
            statement_text,
            trusted_statement_location,
            statement_span,
            carried_statement_location,
            trusted_proof_authority,
        ) = prepared[statement_index]
        trusted_statement_span = (
            trusted_statement_location.span
            if trusted_statement_location is not None
            else None
        )
        next_statement_boundary = boundary_index.after(
            statement_index,
            start_at=(
                statement_span.document_span[0]
                if statement_span.document_span is not None
                else None
            ),
        )
        if (
            next_statement_boundary.start is not None
            and statement_span.document_span is not None
            and statement_span.document_span[1] > next_statement_boundary.start
        ):
            clipped_start = statement_span.document_span[0]
            clipped_end = next_statement_boundary.start
            while (
                clipped_end > clipped_start
                and document_markdown[clipped_end - 1].isspace()
            ):
                clipped_end -= 1
            if clipped_start < clipped_end:
                source_span = (
                    (
                        clipped_start - extraction_part.source_start,
                        clipped_end - extraction_part.source_start,
                    )
                    if extraction_part is not None
                    and extraction_part.source_start <= clipped_start
                    and clipped_end <= extraction_part.source_end
                    else None
                )
                statement_span = replace(
                    statement_span,
                    source_span=source_span,
                    document_span=(clipped_start, clipped_end),
                    location_method="bounded_one_sided",
                    end_evidence="next_statement",
                )

        proof_text = (
            None
            if source_index in suppressed_proof_locations
            else statement.get("proof")
        )
        trusted_proof_claim = (
            trusted_proof_authority.claim
            if trusted_proof_authority is not None
            and trusted_proof_authority.decision.selected_candidate is not None
            else None
        )
        needs_statement_recovery = (
            trusted_statement_location is None
            and statement_span_needs_recovery(
                document_markdown=document_markdown,
                statement_text=statement_text,
                statement_span=statement_span,
            )
        )
        carried_proof_span = (
            carried_statement_location.proof_location
            if carried_statement_location is not None
            and carried_statement_location.proof_text == proof_text
            else None
        )
        recovery_proof_span = (
            LocatedSpan(
                source_span=None,
                document_span=(
                    trusted_proof_claim.span.start,
                    trusted_proof_claim.span.end,
                ),
                location_method=trusted_proof_claim.geometry_method,
                start_evidence=_trusted_boundary_evidence(trusted_proof_claim),
                end_evidence=_trusted_boundary_evidence(trusted_proof_claim),
                anomalies=(
                    "fixed_proof_origin:"
                    f"{trusted_proof_claim.proof_text_origin}:"
                    f"{trusted_proof_claim.source_location_method}",
                ),
            )
            if trusted_proof_claim is not None
            else _proof_location_from_decision(
                trusted_proof_authority.decision,
                trusted_proof_authority.reservation,
            )
            if trusted_proof_authority is not None
            else carried_proof_span
            if carried_proof_span is not None
            else LocatedSpan(
                source_span=None,
                document_span=None,
                anomalies=("proof_unlocated",),
            )
            if needs_statement_recovery
            and isinstance(proof_text, str)
            and proof_text.strip()
            else LocatedSpan(source_span=None, document_span=None)
        )

        statement_span = (
            statement_span
            if trusted_statement_span is not None
            else recover_partial_statement_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                statement_text=statement_text,
                statement_span=statement_span,
                proof_span=recovery_proof_span,
                next_statement_boundary=next_statement_boundary,
                layout_context=layout_context,
            )
        )
        if (
            next_statement_boundary.start is not None
            and statement_span.document_span is not None
            and statement_span.document_span[1] <= next_statement_boundary.start
            and not document_markdown[
                statement_span.document_span[1] : next_statement_boundary.start
            ].strip()
            and statement_span.location_method in {"bounded_one_sided", "weak_interval"}
            and statement_span.end_evidence != "next_statement"
        ):
            statement_span = replace(
                statement_span,
                location_method="bounded_one_sided",
                end_evidence="next_statement",
            )
        span_validation = (
            trusted_statement_location.validation
            if trusted_statement_location is not None
            and statement_span.document_span
            == trusted_statement_location.location.document_span
            else carried_statement_location.validation
            if carried_statement_location is not None
            and carried_statement_location.statement_text == statement_text
            and statement_span.document_span
            == carried_statement_location.location.document_span
            else validate_statement_span(
                document_markdown=document_markdown,
                statement_text=statement_text,
                statement_span=statement_span,
            )
        )
        span_counts[span_validation.kind] += 1
        statement_span = apply_statement_highlight_safety_guard(
            statement_span,
            span_validation,
        )
        statement_span_is_best_effort = statement_span.best_effort_eligible

        # Proof ownership is already decided independently within the originating
        # extraction part. Final geometry must not make it conditional on the
        # owner's statement highlight eligibility.
        proof_span = LocatedSpan(source_span=None, document_span=None)
        if isinstance(proof_text, str) and proof_text.strip():
            if trusted_proof_authority is None and not needs_statement_recovery:
                recovery_proof_span = (
                    carried_statement_location.proof_location
                    if carried_statement_location is not None
                    and carried_statement_location.proof_text == proof_text
                    and carried_statement_location.proof_location is not None
                    else LocatedSpan(
                        source_span=None,
                        document_span=None,
                        anomalies=("proof_unlocated",),
                    )
                )
            proof_start = (
                recovery_proof_span.document_span[0]
                if recovery_proof_span.document_span is not None
                else None
            )
            proof_end = (
                recovery_proof_span.document_span[1]
                if recovery_proof_span.document_span is not None
                else None
            )
            if proof_start is not None and proof_end is not None:
                proof_span = recovery_proof_span

        proof_validation = (
            validate_statement_span(
                document_markdown=document_markdown,
                statement_text=proof_text,
                statement_span=proof_span,
            )
            if isinstance(proof_text, str) and proof_text.strip()
            else None
        )
        proof_span_is_canonical = (
            proof_validation is not None
            and statement_location_is_canonical(proof_span, proof_validation)
        )
        canonical_proof_span = (
            proof_span
            if proof_span_is_canonical
            else LocatedSpan(source_span=None, document_span=None)
        )

        if statement_span_is_best_effort:
            pdf_regions, line_regions = _text_regions(
                layout_context=layout_context,
                span=statement_span.document_span,
                text=statement_text,
                config=config,
            )
        else:
            pdf_regions = []
            line_regions = []

        if line_regions:
            statement_span, structural_page_gap = _location_with_geometry_anomalies(
                statement_span,
                line_regions=line_regions,
                layout_context=layout_context,
            )
            if structural_page_gap:
                statement_span_is_best_effort = False
                pdf_regions = []
                line_regions = []

        statement_span_is_canonical = statement_location_is_canonical(
            statement_span,
            span_validation,
        )
        canonical_statement_span = (
            statement_span
            if statement_span_is_canonical
            else LocatedSpan(source_span=None, document_span=None)
        )
        carried_statement_is_canonical = trusted_statement_location is not None or (
            carried_statement_location is not None
            and carried_statement_location.canonical_location is not None
        )
        if carried_statement_is_canonical != statement_span_is_canonical:
            carried_method = (
                trusted_statement_location.location.location_method
                if trusted_statement_location is not None
                else carried_statement_location.location.location_method
                if carried_statement_location is not None
                else "unlocated"
            )
            carried_span = (
                trusted_statement_location.location.document_span
                if trusted_statement_location is not None
                else carried_statement_location.location.document_span
                if carried_statement_location is not None
                else None
            )
            logger.warning(
                "Statement location authority changed during final geometry "
                "projection: statement_index=%d source_index=%d "
                "carried_canonical=%s final_canonical=%s carried_method=%s "
                "final_method=%s span_changed=%s",
                statement_index,
                source_index,
                carried_statement_is_canonical,
                statement_span_is_canonical,
                carried_method,
                statement_span.location_method,
                carried_span != statement_span.document_span,
            )

        if isinstance(proof_text, str) and proof_text.strip():
            canonical_proof_offsets = canonical_proof_span.document_span
            statement_offsets = statement_span.document_span
            if canonical_proof_offsets is not None and statement_offsets is not None:
                proof_span_counts[
                    "preceding"
                    if canonical_proof_offsets[1] <= statement_offsets[0]
                    else "following"
                ] += 1
            else:
                proof_anomalies = set(recovery_proof_span.anomalies)
                if "proof_preceding_ambiguous" in proof_anomalies:
                    proof_span_counts["rejected_ambiguous_preceding"] += 1
                elif "proof_cross_part_mismatch" in proof_anomalies:
                    proof_span_counts["cross_part_mismatch"] += 1
                else:
                    proof_span_counts["unlocated"] += 1

        carried_statement_atoms = (
            carried_statement_location.statement_atoms
            if carried_statement_location is not None
            and carried_statement_location.statement_text == statement_text
            else ()
        )
        statement_atoms = _atoms_with_geometry(
            _publication_atoms(
                carried_atoms=carried_statement_atoms,
                source_kind="statement",
                location=statement_span,
                canonical=statement_span_is_canonical,
            ),
            document_markdown=document_markdown,
            layout_context=layout_context,
            config=config,
        )
        attach_statement_location(
            statement,
            statement_span=canonical_statement_span,
            pdf_regions=pdf_regions,
            line_regions=line_regions,
            validation=span_validation,
            location_evidence_span=statement_span,
            atoms=statement_atoms,
        )

        if (
            proof_span.best_effort_eligible
            and isinstance(proof_text, str)
            and proof_span.document_span is not None
        ):
            proof_pdf_regions, proof_line_regions = _text_regions(
                layout_context=layout_context,
                span=proof_span.document_span,
                text=proof_text,
                config=config,
            )
        else:
            proof_pdf_regions = []
            proof_line_regions = []

        if proof_line_regions:
            proof_span, proof_structural_page_gap = _location_with_geometry_anomalies(
                proof_span,
                line_regions=proof_line_regions,
                layout_context=layout_context,
            )
            if proof_structural_page_gap:
                proof_pdf_regions = []
                proof_line_regions = []

        proof_span_is_canonical = (
            proof_validation is not None
            and statement_location_is_canonical(proof_span, proof_validation)
        )
        canonical_proof_span = (
            proof_span
            if proof_span_is_canonical
            else LocatedSpan(source_span=None, document_span=None)
        )

        if (
            isinstance(proof_text, str)
            and proof_text.strip()
            and statement_span.best_effort_eligible != proof_span.best_effort_eligible
        ):
            statement_offsets = statement_span.document_span
            proof_offsets = proof_span.document_span
            direction = (
                "preceding"
                if statement_offsets is not None
                and proof_offsets is not None
                and proof_offsets[1] <= statement_offsets[0]
                else "following"
                if statement_offsets is not None
                and proof_offsets is not None
                and proof_offsets[0] >= statement_offsets[1]
                else "overlap"
                if statement_offsets is not None and proof_offsets is not None
                else "unanchored"
            )
            logger.warning(
                "Statement/proof location eligibility diverged during final geometry: "
                "statement_index=%d source_index=%d statement_method=%s "
                "proof_method=%s direction=%s statement_eligible=%s "
                "proof_eligible=%s proof_complete=%s proof_abstention=%s",
                statement_index,
                source_index,
                statement_span.location_method,
                proof_span.location_method,
                direction,
                statement_span.best_effort_eligible,
                proof_span.best_effort_eligible,
                proof_span_is_canonical,
                proof_span.anomalies[0] if proof_span.anomalies else "none",
            )

        carried_proof_atoms = (
            carried_statement_location.proof_atoms
            if trusted_proof_authority is None
            and carried_statement_location is not None
            and carried_statement_location.proof_text == proof_text
            else ()
        )
        final_proof_atom_decision = trusted_proof_authority is not None or (
            carried_statement_location is not None
            and carried_statement_location.proof_text == proof_text
            and carried_statement_location.proof_decision is not None
        )
        deferred_proof_attachments.append(
            _DeferredProofAttachment(
                statement=statement,
                proof_text=proof_text if isinstance(proof_text, str) else None,
                prepared_scope=(
                    carried_statement_location.prepared_scope
                    if carried_statement_location is not None
                    else _prepared_scope_for_part(
                        extraction_part=extraction_part,
                        document_markdown=document_markdown,
                        context=joint_search_context,
                    )
                ),
                statement_atoms=statement_atoms,
                proof_atoms=_publication_atoms(
                    carried_atoms=carried_proof_atoms,
                    source_kind="proof",
                    location=proof_span,
                    canonical=proof_span_is_canonical,
                    final_atom_decision=final_proof_atom_decision,
                ),
                proof_span=proof_span,
                canonical_proof_span=canonical_proof_span,
                proof_pdf_regions=proof_pdf_regions,
                proof_line_regions=proof_line_regions,
                proof_validation=proof_validation,
            )
        )

        if pdf_regions or line_regions or proof_pdf_regions or proof_line_regions:
            highlighted_count += 1

    _publish_final_proof_attachments(
        deferred_proof_attachments,
        document_markdown=document_markdown,
        layout_context=layout_context,
        config=config,
        search_context=joint_search_context,
    )

    return highlighted_count, span_counts, proof_span_counts


def run_structural_reconciliation_stage(
    extraction: ExtractionStageResult,
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None = None,
    reconciliation_policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
) -> StructuralReconciliationStageResult:
    """Own flattened parts through structural TeX/LLM/OCR reconciliation."""
    parts = extraction.parts
    statements, statement_part_contexts, parts_skipped = _flatten_extraction_parts(
        parts
    )
    statement_search_context = PreparedStatementSearchContext()
    llm_location_results = _pre_reconciliation_locations(
        statements,
        statement_part_contexts=statement_part_contexts,
        document_markdown=markdown_text,
        search_context=statement_search_context,
    )
    reconciliation_result = _reconcile_admitted_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations={
            index: result.canonical_location
            for index, result in llm_location_results.items()
        },
        llm_location_results=llm_location_results,
        policy=reconciliation_policy,
        collect_matcher_diagnostics=(collect_matcher_diagnostics),
    )
    reconciled_statements = tuple(deepcopy(reconciliation_result.statements))
    reconciled_part_contexts = _reconciled_part_contexts(
        list(reconciled_statements),
        parts=parts,
        reconciliation_result=reconciliation_result,
    )
    reconciled_location_results = _reconciled_location_results(
        statements,
        location_results=llm_location_results,
        reconciled_statements=reconciled_statements,
    )

    tex_mapping = dict(reconciliation_result.tex_to_final_index)
    provenance_by_final_index: dict[int, StatementBodyRepairDecision] = {}
    tex_index_by_id = {
        decision.tex_id: tex_index
        for tex_index, decision in enumerate(reconciliation_result.link_decisions)
    }
    for decision in reconciliation_result.body_repair_decisions:
        if decision.action != "replace_from_ocr":
            continue
        tex_index = tex_index_by_id[decision.tex_id]
        final_index = tex_mapping[tex_index]
        provenance_by_final_index[final_index] = decision

    return StructuralReconciliationStageResult(
        extraction=extraction,
        reconciliation=reconciliation_result,
        statements=reconciled_statements,
        statement_part_contexts=dict(reconciled_part_contexts),
        parts_processed=len(parts) - parts_skipped,
        parts_skipped=parts_skipped,
        provenance_by_final_index=provenance_by_final_index,
        statement_location_results=reconciled_location_results,
        statement_search_context=statement_search_context,
    )


def run_geometry_enrichment_stage(
    structural: StructuralReconciliationStageResult,
    *,
    markdown_text: str,
    layout_context: PdfBackedDocumentLayoutContext,
    config: EnrichmentConfig,
) -> GeometryEnrichmentStageResult:
    """Attach geometry to an owned copy of structurally reconciled statements."""

    reconciliation_result = structural.reconciliation
    statements = list(deepcopy(structural.statements))

    trusted_statement_locations = dict(reconciliation_result.statement_locations)
    trusted_proof_claims = {
        proof.owner_final_index: _TrustedProofClaim(
            span=TextSpan(
                proof.markdown_start_offset,
                proof.markdown_end_offset,
            ),
            geometry_method=_trusted_geometry_method(proof.location_method),
            source_location_method=proof.location_method,
            proof_text_origin=proof.proof_text_origin,
            decision=proof.decision,
        )
        for proof in reconciliation_result.proof_decisions
        if proof.owner_final_index is not None
        and proof.markdown_start_offset is not None
        and proof.markdown_end_offset is not None
        and proof.decision in {"attached", "already_complete"}
        and proof.location_method is not None
        and proof.proof_text_origin is not None
    }
    tex_origin_proof_indices = frozenset(
        proof.owner_final_index
        for proof in reconciliation_result.proof_decisions
        if proof.owner_final_index is not None
        and proof.decision == "attached"
        and proof.proof_text_origin == "tex"
    )
    region_statements = cast(list[RegionEnrichmentStatement], statements)
    (
        highlighted_statements,
        statement_span_counts,
        proof_span_counts,
    ) = _attach_statement_regions(
        region_statements,
        document_markdown=markdown_text,
        statement_part_contexts=dict(structural.statement_part_contexts),
        layout_context=layout_context,
        config=config,
        trusted_statement_locations=trusted_statement_locations,
        trusted_proof_claims=trusted_proof_claims,
        carried_statement_locations=structural.statement_location_results,
        suppressed_proof_locations=tex_origin_proof_indices,
        search_context=structural.statement_search_context,
    )

    return GeometryEnrichmentStageResult(
        structural=structural,
        statements=tuple(region_statements),
        highlighted_statements=highlighted_statements,
        statement_span_counts=dict(statement_span_counts),
        proof_span_counts=dict(proof_span_counts),
    )


def run_base_reference_graph_stage(
    geometry: GeometryEnrichmentStageResult,
    *,
    layout_context: PdfBackedDocumentLayoutContext,
    config: EnrichmentConfig,
    tex_result: TexExtractionResult | None,
) -> BaseReferenceGraphStageResult:
    """Resolve the untouched base graph before optional TeX statement edges."""

    reconciliation_result = geometry.structural.reconciliation
    region_statements = list(deepcopy(geometry.statements))
    tex_reference_view: PreparedTexReferenceView | None = None

    if tex_result is not None and tex_result.status in {"available", "partial"}:
        tex_reference_view = prepare_tex_reference_view(
            tex_result=tex_result,
            reconciliation=reconciliation_result,
        )
        project_reconciled_tex_equation_evidence(
            cast(list[dict[str, Any]], region_statements),
            tex_result=tex_result,
            reconciliation=reconciliation_result,
            prepared_view=tex_reference_view,
        )

    # Location evidence is application/audit data, not a reference-resolution
    # input. Keep it beside the resolver pass and restore it only on publication.
    location_evidence_by_index: dict[int, StatementLocationEvidencePair] = {
        _required_int_field(
            statement,
            position=position,
            field_name="index",
            context="region enrichment statement",
        ): cast(
            StatementLocationEvidencePair,
            (
                cast(dict[str, Any], statement).pop("statement_location", None),
                cast(dict[str, Any], statement).pop("proof_location", None),
            ),
        )
        for position, statement in enumerate(region_statements)
    }

    resolution_result = resolve_reference_graph(
        region_statements,
        bbox_index=layout_context.bbox_index,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
        bbox_page_meta=page_meta_by_index(
            layout_context.region_resolver.pdf_line_index
        ),
    )
    return BaseReferenceGraphStageResult(
        geometry=geometry,
        graph=resolution_result.graph,
        stats=resolution_result.stats,
        location_evidence_by_index=location_evidence_by_index,
        bbox_index_loaded=bool(layout_context.bbox_index),
        tex_reference_view=tex_reference_view,
    )


def run_tex_reference_projection_stage(
    base: BaseReferenceGraphStageResult,
    *,
    tex_result: TexExtractionResult | None,
) -> TexReferenceProjectionStageResult:
    """Project optional TeX edges while retaining the completed base graph."""

    if tex_result is not None and tex_result.status in {"available", "partial"}:
        publication_graph = base.graph.owned_copy()
        projection = project_reconciled_tex_statement_reference_graph(
            publication_graph,
            tex_result=tex_result,
            reconciliation=base.geometry.structural.reconciliation,
            prepared_view=base.tex_reference_view,
        )
        outcome = classify_tex_reference_projection_outcome(projection.decisions)
        return TexReferenceProjectionStageResult(
            base=base,
            publication_graph=(
                base.graph if outcome == "base_graph_fallback" else publication_graph
            ),
            decisions=projection.decisions,
            totals=projection.totals,
            outcome=outcome,
        )

    return TexReferenceProjectionStageResult(
        base=base,
        publication_graph=base.graph,
        decisions=(),
        totals=None,
        outcome="no_tex",
    )


def run_statement_publication_stage(
    projection: TexReferenceProjectionStageResult,
    *,
    document_id: str,
    include_diagnostic_details: bool = True,
    build_diagnostic_summary: bool = True,
) -> StatementPublicationStageResult:
    """Publish exactly one graph after every preceding stage has succeeded."""

    base = projection.base
    geometry = base.geometry
    structural = geometry.structural
    reconciliation_result = structural.reconciliation
    resolved_statements = projection.publication_graph.publish()
    for final_index, statement in enumerate(resolved_statements):
        published = cast(dict[str, Any], statement)
        statement_index = _required_int_field(
            published,
            position=final_index,
            field_name="index",
            context="resolved statement",
        )
        statement_location, proof_location = base.location_evidence_by_index[
            statement_index
        ]
        if statement_location is not None:
            published["statement_location"] = statement_location
        if proof_location is not None:
            published["proof_location"] = proof_location
        body_repair = structural.provenance_by_final_index.get(final_index)
        published["statement_text_origin"] = (
            reconciliation_result.statement_text_origins[final_index]
        )
        if body_repair is not None:
            published["body_repair"] = body_repair.to_ocr_provenance_payload()
    expected_outcome = classify_tex_reference_projection_outcome(
        projection.decisions if projection.totals is not None else None
    )
    if expected_outcome != projection.outcome:
        raise ValueError("publication outcome disagrees with projection decisions")
    reconciliation_summary = None
    if build_diagnostic_summary:
        projection_result = (
            TexReferenceProjectionResult(
                statements=tuple(resolved_statements),
                decisions=projection.decisions,
                totals=projection.totals,
            )
            if projection.totals is not None
            else None
        )
        reconciliation_summary = ReconciliationObservabilitySummary.from_results(
            reconciliation_result,
            projection=projection_result,
            include_details=include_diagnostic_details,
        )
    result = {
        "statements": resolved_statements,
        "summary": build_reference_resolution_summary(
            stats=base.stats,
            statements_total=len(resolved_statements),
            bbox_index_loaded=base.bbox_index_loaded,
            extra_fields={
                "document_id": document_id,
                "parts_processed": structural.parts_processed,
                "parts_skipped": structural.parts_skipped,
                "statement_span_counts": dict(geometry.statement_span_counts),
                "proof_span_counts": dict(geometry.proof_span_counts),
                "publication_outcome": projection.outcome,
            },
        ),
    }
    details = {
        "statements_total": len(result.get("statements", [])),
        "highlighted_statements": geometry.highlighted_statements,
        "statement_span_counts": dict(geometry.statement_span_counts),
        "proof_span_counts": dict(geometry.proof_span_counts),
        "publication_outcome": projection.outcome,
    }
    return StatementPublicationStageResult(
        resolved_statements=result,
        enrichment=details,
        reconciliation_summary=reconciliation_summary,
        outcome=projection.outcome,
    )
