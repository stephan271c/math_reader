"""Attach reference resolution and source regions to extracted statements.

Reference resolution owns statement-to-statement and equation target links. This
module coordinates that resolver with validation-gated statement offsets and
best-effort proof offsets/regions derived after a statement boundary is
accepted.
"""

from __future__ import annotations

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
    ReconciledStatementPayload,
)
from doc_processing.reconciliation.reconciler import _reconcile_admitted_statements
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.reconciliation.statement_body_repair import (
    StatementBodyRepairDecision,
)
from doc_processing.statement_location_contracts import STRUCTURAL_PAGE_GAP_ANOMALY
from doc_processing.statement_span_validation import (
    STATEMENT_SPAN_MATCH_KINDS,
    StatementSpanValidation,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import TexExtractionResult

from .contracts import EnrichmentConfig
from .extraction_runner import ExtractionPart, ExtractionStageResult
from .parts import FlattenedStatement, flatten_statement_payloads_strict
from .statement_location import (
    CanonicalStatementLocation,
    StatementLocationAuditPayload,
    StatementLocationRequest,
    StatementRowLocationResult,
    apply_statement_highlight_safety_guard,
    locate_statement_rows_joint,
    locate_statement_spans_joint,
    statement_location_audit_payload,
    statement_location_is_canonical,
)
from .prepared_statement_search import PreparedStatementSearchContext
from .statement_spans import (
    LocatedSpan,
    build_next_statement_boundary_index,
    build_previous_statement_boundary_index,
    locate_proof_span,
    locate_proof_span_from_occurrences,
    recover_partial_statement_span,
    statement_span_needs_recovery,
    validate_statement_span,
)

RegionEnrichmentStatement = InternalReferenceResolverStatementPayload
StatementSpanCounts = dict[str, int]
StatementPublicationOutcome = TexReferenceProjectionOutcome
StatementLocationEvidencePair = tuple[
    StatementLocationAuditPayload | None,
    StatementLocationAuditPayload | None,
]
_LARGE_STATEMENT_PAGE_RATIO = 0.50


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
    locations: dict[int, StatementRowLocationResult] = {}
    accepted_spans = [
        result.canonical_location.location
        if result.canonical_location is not None
        else LocatedSpan(source_span=None, document_span=None)
        for result in row_results
    ]
    boundary_payloads = [
        {"statement": statement.statement} for statement in statement_list
    ]
    next_boundaries = build_next_statement_boundary_index(
        statements=boundary_payloads,
        statement_spans=accepted_spans,
    )
    previous_boundaries = build_previous_statement_boundary_index(
        statements=boundary_payloads,
        statement_spans=accepted_spans,
    )
    for position, (statement, row_result) in enumerate(
        zip(statement_list, row_results, strict=True)
    ):
        statement_start = (
            row_result.canonical_location.span.start
            if row_result.canonical_location is not None
            else None
        )
        previous_end = previous_boundaries.before(
            position, start_at=statement_start
        ).end
        next_start = next_boundaries.after(position, start_at=statement_start).start
        proof_location = None
        part = statement_part_contexts.get(statement.index)
        if (
            part is not None
            and row_result.proof_text is not None
            and row_result.proof_text.strip()
        ):
            if row_result.canonical_location is None:
                proof_location = LocatedSpan(
                    source_span=None,
                    document_span=None,
                    anomalies=("proof_owner_unlocated",),
                )
            else:
                proof_location = locate_proof_span_from_occurrences(
                    prepared_scope=row_result.prepared_scope,
                    proof_text=row_result.proof_text,
                    statement_span=row_result.canonical_location.location,
                    occurrence_spans=row_result.proof_occurrence_spans,
                    preceding_statement_end=previous_end,
                    next_statement_start=next_start,
                    global_occurrence_count=row_result.proof_global_occurrence_count,
                )
        locations[statement.index] = replace(
            row_result,
            proof_location=proof_location,
            preceding_statement_end=previous_end,
            next_statement_start=next_start,
        )
    return locations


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
        if proof.decision == "attached" and proof.owner_final_index is not None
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
            statement_location_audit_payload(
                location_evidence_span or statement_span,
                validation,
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
        cast(dict[str, Any], statement)["proof_location"] = (
            statement_location_audit_payload(
                location_evidence_span or proof_span,
                validation,
                highlight_scope="proof",
            )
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


def _attach_statement_regions(
    statements: list[RegionEnrichmentStatement],
    *,
    document_markdown: str,
    statement_part_contexts: dict[int, ExtractionPart],
    layout_context: PdfBackedDocumentLayoutContext,
    config: EnrichmentConfig,
    trusted_statement_locations: Mapping[int, CanonicalStatementLocation] | None = None,
    trusted_proof_spans: Mapping[int, TextSpan] | None = None,
    carried_statement_locations: Mapping[int, StatementRowLocationResult] | None = None,
    search_context: PreparedStatementSearchContext | None = None,
) -> tuple[int, StatementSpanCounts, StatementSpanCounts]:
    highlighted_count = 0
    span_counts = _empty_span_counts()
    proof_span_counts = _empty_proof_span_counts()

    def locate_owned_proof(
        *,
        extraction_part: ExtractionPart | None,
        proof_text: str,
        statement_span: LocatedSpan,
        preceding_statement_end: int | None,
        next_statement_start: int | None,
        carried: StatementRowLocationResult | None,
    ) -> LocatedSpan:
        if (
            carried is not None
            and carried.proof_text == proof_text
            and carried.proof_location is not None
            and carried.canonical_location is not None
            and carried.canonical_location.location.document_span
            == statement_span.document_span
            and carried.preceding_statement_end == preceding_statement_end
            and carried.next_statement_start == next_statement_start
        ):
            return carried.proof_location
        if carried is not None and carried.proof_text == proof_text:
            return locate_proof_span_from_occurrences(
                prepared_scope=carried.prepared_scope,
                proof_text=proof_text,
                statement_span=statement_span,
                occurrence_spans=carried.proof_occurrence_spans,
                preceding_statement_end=preceding_statement_end,
                next_statement_start=next_statement_start,
                global_occurrence_count=carried.proof_global_occurrence_count,
            )
        return locate_proof_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            proof_text=proof_text,
            statement_span=statement_span,
            preceding_statement_end=preceding_statement_end,
            next_statement_start=next_statement_start,
            search_context=search_context,
        )

    joint_positions: list[int] = []
    joint_requests: list[StatementLocationRequest] = []
    trusted_locations = trusted_statement_locations or {}
    carried_locations = carried_statement_locations or {}
    admitted: list[
        tuple[
            int,
            ExtractionPart | None,
            str,
            CanonicalStatementLocation | None,
            StatementRowLocationResult | None,
        ]
    ] = []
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
        trusted_statement_location = trusted_locations.get(source_index)
        carried_statement_location = carried_locations.get(source_index)
        admitted.append(
            (
                source_index,
                extraction_part,
                statement_text,
                trusted_statement_location,
                carried_statement_location,
            )
        )
        if (
            trusted_statement_location is not None
            or carried_statement_location is not None
        ):
            continue
        proof_text = statement.get("proof")
        joint_positions.append(statement_index)
        joint_requests.append(
            StatementLocationRequest(
                statement_text=statement_text,
                extraction_part=extraction_part,
                proof_text=proof_text if isinstance(proof_text, str) else None,
            )
        )
    joint_locations = dict(
        zip(
            joint_positions,
            locate_statement_spans_joint(
                joint_requests,
                document_markdown=document_markdown,
                search_context=search_context,
            ),
            strict=True,
        )
    )

    prepared: list[
        tuple[
            int,
            ExtractionPart | None,
            str,
            CanonicalStatementLocation | None,
            LocatedSpan,
            StatementRowLocationResult | None,
        ]
    ] = []
    for statement_index, (
        source_index,
        extraction_part,
        statement_text,
        trusted_statement_location,
        carried_statement_location,
    ) in enumerate(admitted):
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
            else carried_statement_location.location
            if carried_statement_location is not None
            else joint_locations[statement_index]
        )
        prepared.append(
            (
                source_index,
                extraction_part,
                statement_text,
                trusted_statement_location,
                initial_statement_span,
                carried_statement_location,
            )
        )

    boundary_index = build_next_statement_boundary_index(
        statements=statements,
        statement_spans=[row[4] for row in prepared],
    )
    previous_boundary_index = build_previous_statement_boundary_index(
        statements=statements,
        statement_spans=[row[4] for row in prepared],
    )

    for statement_index, statement in enumerate(statements):
        (
            source_index,
            extraction_part,
            statement_text,
            trusted_statement_location,
            statement_span,
            carried_statement_location,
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
        statement_start_for_proof_bound = (
            statement_span.document_span[0]
            if statement_span.document_span is not None
            else None
        )
        preceding_statement_end = previous_boundary_index.before(
            statement_index,
            start_at=statement_start_for_proof_bound,
        ).end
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

        proof_text = statement.get("proof")
        trusted_proof_span = (trusted_proof_spans or {}).get(source_index)
        needs_statement_recovery = (
            trusted_statement_location is None
            and statement_span_needs_recovery(
                document_markdown=document_markdown,
                statement_text=statement_text,
                statement_span=statement_span,
            )
        )
        recovery_proof_span = (
            LocatedSpan(
                source_span=None,
                document_span=(trusted_proof_span.start, trusted_proof_span.end),
                location_method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
            )
            if trusted_proof_span is not None
            else locate_owned_proof(
                extraction_part=extraction_part,
                proof_text=proof_text,
                statement_span=statement_span,
                preceding_statement_end=preceding_statement_end,
                next_statement_start=next_statement_boundary.start,
                carried=carried_statement_location,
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
            and statement_span.end_evidence not in {"raw_exact", "whitespace_exact"}
        ):
            statement_span = replace(
                statement_span,
                location_method="bounded_one_sided",
                end_evidence="next_statement",
            )
        span_validation = (
            trusted_statement_location.validation
            if trusted_statement_location is not None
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
        statement_span_is_canonical = (
            trusted_statement_location is not None
            or statement_location_is_canonical(statement_span, span_validation)
        )
        canonical_statement_span = (
            statement_span
            if statement_span_is_canonical
            else LocatedSpan(source_span=None, document_span=None)
        )

        statement_span_is_best_effort = statement_span.best_effort_eligible

        # Proof lookup prefers the conventional following interval, then admits
        # only a strongly bounded preceding occurrence. Canonical proof fields
        # still come from an actual non-overlapping source occurrence.
        proof_span = LocatedSpan(source_span=None, document_span=None)
        if (
            statement_span_is_best_effort
            and isinstance(proof_text, str)
            and proof_text.strip()
        ):
            if trusted_proof_span is None and not needs_statement_recovery:
                recovery_proof_span = locate_owned_proof(
                    extraction_part=extraction_part,
                    proof_text=proof_text,
                    statement_span=statement_span,
                    preceding_statement_end=preceding_statement_end,
                    next_statement_start=next_statement_boundary.start,
                    carried=carried_statement_location,
                )
            proof_start = (
                recovery_proof_span.document_span[0]
                if recovery_proof_span.document_span is not None
                else None
            )
            statement_end = (
                statement_span.document_span[1]
                if statement_span.document_span is not None
                else None
            )
            proof_end = (
                recovery_proof_span.document_span[1]
                if recovery_proof_span.document_span is not None
                else None
            )
            statement_start = (
                statement_span.document_span[0]
                if statement_span.document_span is not None
                else None
            )
            if (
                proof_start is not None
                and proof_end is not None
                and statement_start is not None
                and statement_end is not None
                and (proof_start >= statement_end or proof_end <= statement_start)
            ):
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
            page_indices = sorted(
                {
                    int(region["page_index"])
                    for region in line_regions
                    if "page_index" in region
                }
            )
            structural_page_gap = any(
                right - left > 1 for left, right in zip(page_indices, page_indices[1:])
            )
            anomalies = set(statement_span.anomalies)
            if structural_page_gap:
                anomalies.add(STRUCTURAL_PAGE_GAP_ANOMALY)
            if not line_regions_within_page_ratio(
                pdf_line_index=layout_context.region_resolver.pdf_line_index,
                line_regions=line_regions,
                max_page_ratio=_LARGE_STATEMENT_PAGE_RATIO,
            ):
                anomalies.add("large_page_extent")
            statement_span = replace(statement_span, anomalies=tuple(sorted(anomalies)))
            if structural_page_gap:
                statement_span_is_best_effort = False
                pdf_regions = []
                line_regions = []
                proof_span = LocatedSpan(source_span=None, document_span=None)
                canonical_proof_span = proof_span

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
                # Extracted reference objects do not identify whether their text
                # came from the statement body or its optional proof. Once proof
                # ownership is rejected, retain no automatic LLM graph authority;
                # independently admitted TeX statement edges are projected later.
                statement["references"] = []

        attach_statement_location(
            statement,
            statement_span=canonical_statement_span,
            pdf_regions=pdf_regions,
            line_regions=line_regions,
            validation=span_validation,
            location_evidence_span=statement_span,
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

        attach_proof_location(
            statement,
            proof_span=canonical_proof_span,
            proof_pdf_regions=proof_pdf_regions,
            proof_line_regions=proof_line_regions,
            validation=proof_validation,
            location_evidence_span=proof_span,
        )

        if pdf_regions or line_regions:
            highlighted_count += 1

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
    trusted_proof_spans = {
        proof.owner_final_index: TextSpan(
            proof.markdown_start_offset,
            proof.markdown_end_offset,
        )
        for proof in reconciliation_result.proof_decisions
        if proof.owner_final_index is not None
        and proof.markdown_start_offset is not None
        and proof.markdown_end_offset is not None
        and proof.decision in {"attached", "already_complete"}
    }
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
        trusted_proof_spans=trusted_proof_spans,
        carried_statement_locations=structural.statement_location_results,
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
