"""Attach reference resolution and source regions to extracted statements.

Reference resolution owns statement-to-statement and equation target links. This
module coordinates that resolver with validation-gated statement offsets and
best-effort proof offsets/regions derived after a statement boundary is
accepted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    resolve_span_regions,
)
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.references.contracts import (
    InternalReferenceResolverStatementPayload,
)
from doc_processing.references.resolver import resolve_reference_graph
from doc_processing.references.summary import build_reference_resolution_summary
from doc_processing.references.tex_overlay import (
    TexReferenceProjectionResult,
    project_reconciled_tex_statement_reference_graph,
)
from doc_processing.reconciliation import ReconciliationPolicy, ReconciliationResult
from doc_processing.reconciliation.contracts import _CanonicalStatementLocation
from doc_processing.reconciliation.reconciler import _reconcile_admitted_statements
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.statement_span_validation import STATEMENT_SPAN_MATCH_KINDS
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import TexExtractionResult

from .contracts import EnrichmentConfig, FlattenedStatementPayload
from .extraction_runner import ExtractionPart
from .parts import FlattenedStatement, flatten_statement_payloads_strict
from .statement_spans import (
    LocatedSpan,
    build_next_statement_boundary_index,
    locate_proof_span,
    locate_statement_span,
    next_statement_boundary_after,
    recover_partial_statement_span,
    statement_span_needs_recovery,
    statement_span_has_canonical_offsets,
    validate_statement_span,
)

RegionEnrichmentStatement = InternalReferenceResolverStatementPayload
StatementSpanCounts = dict[str, int]


def _empty_span_counts() -> StatementSpanCounts:
    return {kind: 0 for kind in STATEMENT_SPAN_MATCH_KINDS}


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
    parts: list[ExtractionPart],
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
) -> dict[int, _CanonicalStatementLocation | None]:
    """Admit chunk-confined LLM locations before the union changes identities."""

    locations: dict[int, _CanonicalStatementLocation | None] = {}
    for statement in statements:
        source_index = statement.index
        statement_text = statement.statement
        located = locate_statement_span(
            extraction_part=statement_part_contexts.get(source_index),
            document_markdown=document_markdown,
            statement_text=statement_text,
        )
        validation = validate_statement_span(
            document_markdown=document_markdown,
            statement_text=statement_text,
            statement_span=located,
        )
        locations[source_index] = (
            _CanonicalStatementLocation(
                span=TextSpan(*located.document_span),
                validation=validation,
                source_span=(
                    TextSpan(*located.source_span)
                    if located.source_span is not None
                    else None
                ),
            )
            if not located.is_prefix_fallback
            and located.document_span is not None
            and statement_span_has_canonical_offsets(validation)
            else None
        )
    return locations


def _reconciled_part_contexts(
    statements: list[FlattenedStatementPayload],
    *,
    parts: list[ExtractionPart],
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


def attach_statement_location(
    statement: RegionEnrichmentStatement,
    *,
    statement_span: LocatedSpan,
    pdf_regions: list[PdfRegion],
    line_regions: list[LineRegion],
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


def attach_proof_location(
    statement: RegionEnrichmentStatement,
    *,
    proof_span: LocatedSpan,
    proof_pdf_regions: list[PdfRegion],
    proof_line_regions: list[LineRegion],
) -> None:
    statement["proof_markdown_start_offset"] = (
        proof_span.document_span[0] if proof_span.document_span is not None else None
    )
    statement["proof_markdown_end_offset"] = (
        proof_span.document_span[1] if proof_span.document_span is not None else None
    )
    statement["proof_pdf_regions"] = proof_pdf_regions
    statement["proof_line_regions"] = proof_line_regions


def _text_regions(
    *,
    layout_context: PdfBackedDocumentLayoutContext,
    span: tuple[int, int] | None,
    text: str,
    config: EnrichmentConfig,
    suppress_fallback: bool = False,
) -> tuple[list[PdfRegion], list[LineRegion]]:
    if not text.strip():
        return [], []
    if suppress_fallback and span is None:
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
    trusted_statement_locations: Mapping[int, _CanonicalStatementLocation]
    | None = None,
    trusted_proof_spans: Mapping[int, TextSpan] | None = None,
) -> tuple[int, StatementSpanCounts]:
    highlighted_count = 0
    span_counts = _empty_span_counts()

    prepared: list[
        tuple[
            int,
            ExtractionPart | None,
            str,
            _CanonicalStatementLocation | None,
            LocatedSpan,
        ]
    ] = []
    for statement_index, statement in enumerate(statements):
        source_index = _required_int_field(
            statement,
            position=statement_index,
            field_name="index",
            context="region enrichment statement",
        )
        extraction_part = statement_part_contexts.get(source_index)
        statement_text = _required_str_field(
            statement,
            position=statement_index,
            field_name="statement",
            context="region enrichment statement",
        )

        trusted_statement_location = (trusted_statement_locations or {}).get(
            source_index
        )
        trusted_statement_span = (
            trusted_statement_location.span
            if trusted_statement_location is not None
            else None
        )
        initial_statement_span = (
            LocatedSpan(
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
            )
            if trusted_statement_span is not None
            else locate_statement_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                statement_text=statement_text,
            )
        )
        prepared.append(
            (
                source_index,
                extraction_part,
                statement_text,
                trusted_statement_location,
                initial_statement_span,
            )
        )

    boundary_index = build_next_statement_boundary_index(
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
        ) = prepared[statement_index]
        trusted_statement_span = (
            trusted_statement_location.span
            if trusted_statement_location is not None
            else None
        )
        next_statement_boundary = next_statement_boundary_after(
            statements=statements,
            current_index=statement_index,
            document_markdown=document_markdown,
            start_at=(
                statement_span.document_span[1]
                if statement_span.document_span is not None
                else None
            ),
            boundary_index=boundary_index,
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
            )
            if trusted_proof_span is not None
            else locate_proof_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                proof_text=proof_text,
                statement_span=statement_span,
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
        span_validation = (
            trusted_statement_location.validation
            if trusted_statement_location is not None
            else validate_statement_span(
                document_markdown=document_markdown,
                statement_text=statement_text,
                statement_span=statement_span,
            )
        )
        span_counts[span_validation.kind] += 1
        statement_span_is_canonical = (
            trusted_statement_location is not None
            or statement_span_has_canonical_offsets(span_validation)
        )
        canonical_statement_span = (
            statement_span
            if statement_span_is_canonical
            else LocatedSpan(source_span=None, document_span=None)
        )

        # Proof and region lookup depend on accepted statement boundaries; a
        # recovered prefix alone is not stable enough for persisted locations.
        proof_span = LocatedSpan(source_span=None, document_span=None)
        if (
            statement_span_is_canonical
            and isinstance(proof_text, str)
            and proof_text.strip()
        ):
            if trusted_proof_span is None and not needs_statement_recovery:
                recovery_proof_span = locate_proof_span(
                    extraction_part=extraction_part,
                    document_markdown=document_markdown,
                    proof_text=proof_text,
                    statement_span=canonical_statement_span,
                )
            proof_start = (
                recovery_proof_span.document_span[0]
                if recovery_proof_span.document_span is not None
                else None
            )
            statement_end = (
                canonical_statement_span.document_span[1]
                if canonical_statement_span.document_span is not None
                else None
            )
            if (
                proof_start is not None
                and statement_end is not None
                and proof_start >= statement_end
            ):
                proof_span = recovery_proof_span

        if statement_span_is_canonical:
            pdf_regions, line_regions = _text_regions(
                layout_context=layout_context,
                span=canonical_statement_span.document_span,
                text=statement_text,
                config=config,
                suppress_fallback=canonical_statement_span.suppress_region_fallback,
            )
        else:
            pdf_regions = []
            line_regions = []

        attach_statement_location(
            statement,
            statement_span=canonical_statement_span,
            pdf_regions=pdf_regions,
            line_regions=line_regions,
        )

        if (
            statement_span_is_canonical
            and isinstance(proof_text, str)
            and proof_span.document_span is not None
        ):
            proof_pdf_regions, proof_line_regions = _text_regions(
                layout_context=layout_context,
                span=proof_span.document_span,
                text=proof_text,
                config=config,
                suppress_fallback=proof_span.suppress_region_fallback,
            )
        else:
            proof_pdf_regions = []
            proof_line_regions = []

        attach_proof_location(
            statement,
            proof_span=proof_span,
            proof_pdf_regions=proof_pdf_regions,
            proof_line_regions=proof_line_regions,
        )

        if pdf_regions or line_regions:
            highlighted_count += 1

    return highlighted_count, span_counts


def run_enrichment(
    *,
    document_id: str,
    markdown_text: str,
    layout_context: PdfBackedDocumentLayoutContext,
    parts: list[ExtractionPart],
    config: EnrichmentConfig,
    tex_result: TexExtractionResult | None = None,
    reconciliation_policy: ReconciliationPolicy | None = None,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    ReconciliationObservabilitySummary,
]:
    """Resolve references, canonical offsets, and regions for extraction parts."""

    statements, statement_part_contexts, parts_skipped = _flatten_extraction_parts(
        parts
    )
    llm_locations = _pre_reconciliation_locations(
        statements,
        statement_part_contexts=statement_part_contexts,
        document_markdown=markdown_text,
    )
    reconciliation_result = _reconcile_admitted_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=llm_locations,
        policy=reconciliation_policy,
    )
    statements = list(reconciliation_result.statements)
    statement_part_contexts = _reconciled_part_contexts(
        statements,
        parts=parts,
        reconciliation_result=reconciliation_result,
    )

    resolution_result = resolve_reference_graph(
        statements,
        bbox_index=layout_context.bbox_index,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
    )
    reference_graph = resolution_result.graph
    projection_result: TexReferenceProjectionResult | None = None
    if tex_result is not None and tex_result.status in {"available", "partial"}:
        projection = project_reconciled_tex_statement_reference_graph(
            reference_graph,
            tex_result=tex_result,
            reconciliation=reconciliation_result,
        )
        resolved_statements = reference_graph.publish()
        projection_result = TexReferenceProjectionResult(
            statements=tuple(resolved_statements),
            decisions=projection.decisions,
            totals=projection.totals,
        )
    else:
        resolved_statements = reference_graph.publish()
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
    highlighted_statements, statement_span_counts = _attach_statement_regions(
        resolved_statements,
        document_markdown=markdown_text,
        statement_part_contexts=statement_part_contexts,
        layout_context=layout_context,
        config=config,
        trusted_statement_locations=trusted_statement_locations,
        trusted_proof_spans=trusted_proof_spans,
    )
    reconciliation_summary = ReconciliationObservabilitySummary.from_results(
        reconciliation_result,
        projection=projection_result,
    )
    result = {
        "statements": resolved_statements,
        "summary": build_reference_resolution_summary(
            stats=resolution_result.stats,
            statements_total=len(resolved_statements),
            bbox_index_loaded=bool(layout_context.bbox_index),
            extra_fields={
                "document_id": document_id,
                "parts_processed": len(parts) - parts_skipped,
                "parts_skipped": parts_skipped,
                "statement_span_counts": statement_span_counts,
            },
        ),
    }
    details = {
        "statements_total": len(result.get("statements", [])),
        "highlighted_statements": highlighted_statements,
        "statement_span_counts": statement_span_counts,
    }
    return result, details, reconciliation_summary
