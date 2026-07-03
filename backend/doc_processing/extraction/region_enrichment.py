"""Attach reference resolution and source regions to extracted statements.

Reference resolution owns statement-to-statement and equation target links. This
module coordinates that resolver with canonical markdown offsets and PDF/line
regions for statement and proof text after span validation accepts the
underlying offsets.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    resolve_span_regions,
)
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.references.contracts import (
    InternalReferenceResolverStatementPayload,
)
from doc_processing.references.resolver import resolve_references
from doc_processing.references.summary import build_reference_resolution_summary
from doc_processing.statement_span_validation import STATEMENT_SPAN_MATCH_KINDS

from .contracts import EnrichmentConfig, FlattenedStatementPayload
from .extraction_runner import ExtractionPart
from .parts import flatten_statement_payloads_strict
from .statement_spans import (
    LocatedSpan,
    locate_proof_span,
    locate_statement_span,
    next_statement_boundary_after,
    recover_partial_statement_span,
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
) -> tuple[list[FlattenedStatementPayload], dict[int, ExtractionPart], int]:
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
        statement_index = _required_int_field(
            statement,
            position=position,
            field_name="index",
            context="flattened statement",
        )
        part_name = _required_str_field(
            statement,
            position=position,
            field_name="part_file",
            context="flattened statement",
        )
        _required_int_field(
            statement,
            position=position,
            field_name="part_statement_index",
            context="flattened statement",
        )
        if part_name not in part_sources:
            raise ValueError(
                f"flattened statement at position {position} field 'part_file' "
                f"references unknown extraction part {part_name!r}"
            )
        statement_part_contexts[statement_index] = part_sources[part_name]

    return flattened.statements, statement_part_contexts, flattened.skipped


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
) -> tuple[int, StatementSpanCounts]:
    highlighted_count = 0
    span_counts = _empty_span_counts()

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

        statement_span = locate_statement_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            statement_text=statement_text,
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
        )

        proof_text = statement.get("proof")
        recovery_proof_span = (
            locate_proof_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                proof_text=proof_text,
                statement_span=statement_span,
            )
            if isinstance(proof_text, str) and proof_text.strip()
            else LocatedSpan(source_span=None, document_span=None)
        )

        statement_span = recover_partial_statement_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            statement_text=statement_text,
            statement_span=statement_span,
            proof_span=recovery_proof_span,
            next_statement_boundary=next_statement_boundary,
            layout_context=layout_context,
        )
        span_validation = validate_statement_span(
            document_markdown=document_markdown,
            statement_text=statement_text,
            statement_span=statement_span,
        )
        span_counts[span_validation.kind] += 1
        canonical_statement_span = (
            statement_span
            if statement_span_has_canonical_offsets(span_validation)
            else LocatedSpan(source_span=None, document_span=None)
        )

        # Proof and region lookup depend on accepted statement boundaries; a
        # recovered prefix alone is not stable enough for persisted locations.
        statement_span_is_canonical = statement_span_has_canonical_offsets(
            span_validation
        )
        proof_span = LocatedSpan(source_span=None, document_span=None)
        if (
            statement_span_is_canonical
            and isinstance(proof_text, str)
            and proof_text.strip()
        ):
            proof_span = locate_proof_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                proof_text=proof_text,
                statement_span=canonical_statement_span,
            )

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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve references, canonical offsets, and regions for extraction parts."""

    statements, statement_part_contexts, parts_skipped = _flatten_extraction_parts(
        parts
    )

    resolution_result = resolve_references(
        statements,
        bbox_index=layout_context.bbox_index,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
    )
    resolved_statements = resolution_result.statements
    highlighted_statements, statement_span_counts = _attach_statement_regions(
        resolved_statements,
        document_markdown=markdown_text,
        statement_part_contexts=statement_part_contexts,
        layout_context=layout_context,
        config=config,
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
    return result, details
