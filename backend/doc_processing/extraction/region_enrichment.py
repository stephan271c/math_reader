from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from doc_processing.layout.document_layout import (
    DocumentLayoutContext,
    build_document_layout_context,
    resolve_span_regions,
)
from doc_processing.references.resolver import (
    ReferenceResolverStatementPayload,
    build_equation_statement_registry,
    build_statement_registry,
    resolve_references,
)
from doc_processing.references.summary import build_reference_resolution_summary

from .contracts import EnrichedStatementPayload, EnrichmentConfig, SourceOffsetPayload
from .extraction_runner import ExtractionPart
from .parts import flatten_statement_payloads
from .statement_spans import (
    LocatedSpan,
    _locate_proof_span,
    _locate_statement_span,
    _next_statement_boundary_after,
    _offset_dict,
    _optional_offset_dict,
    _recover_partial_statement_span,
)


class ReferenceResolvedEnrichedStatementPayload(
    ReferenceResolverStatementPayload,
    total=False,
):
    source_chunk: str | None
    source_offsets: SourceOffsetPayload
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    pdf_regions: list[dict[str, object]]
    line_regions: list[dict[str, object]]
    proof_source_offsets: SourceOffsetPayload | None
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_pdf_regions: list[dict[str, object]]
    proof_line_regions: list[dict[str, object]]


def _flatten_extraction_parts(
    parts: list[ExtractionPart],
) -> tuple[list[EnrichedStatementPayload], dict[str, ExtractionPart], int]:
    flattened = flatten_statement_payloads(
        (part.part_name, part.payload) for part in parts
    )
    parts_by_name = {part.part_name: part for part in parts}
    part_sources = {
        part_name: parts_by_name[part_name]
        for part_name in flattened.valid_part_names
        if part_name in parts_by_name
    }
    return flattened.statements, part_sources, flattened.skipped


def _build_reference_resolved_enriched_statements(
    statements: Sequence[ReferenceResolverStatementPayload],
) -> list[ReferenceResolvedEnrichedStatementPayload]:
    enriched_statements: list[ReferenceResolvedEnrichedStatementPayload] = []
    for statement in statements:
        enriched_statement: ReferenceResolvedEnrichedStatementPayload = {**statement}
        enriched_statements.append(enriched_statement)
    return enriched_statements


def attach_statement_location(
    statement: ReferenceResolvedEnrichedStatementPayload,
    *,
    part_file: str | None,
    statement_span: LocatedSpan,
    pdf_regions: list[dict[str, Any]],
    line_regions: list[dict[str, Any]],
) -> None:
    statement["source_chunk"] = (
        part_file.removesuffix(".json") if isinstance(part_file, str) else None
    )
    statement["source_offsets"] = _offset_dict(statement_span.source_span)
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
    statement: ReferenceResolvedEnrichedStatementPayload,
    *,
    proof_span: LocatedSpan,
    proof_pdf_regions: list[dict[str, Any]],
    proof_line_regions: list[dict[str, Any]],
) -> None:
    statement["proof_source_offsets"] = _optional_offset_dict(proof_span.source_span)
    statement["proof_markdown_start_offset"] = (
        proof_span.document_span[0] if proof_span.document_span is not None else None
    )
    statement["proof_markdown_end_offset"] = (
        proof_span.document_span[1] if proof_span.document_span is not None else None
    )
    statement["proof_pdf_regions"] = proof_pdf_regions
    statement["proof_line_regions"] = proof_line_regions


def _span_regions(
    *,
    layout_context: DocumentLayoutContext,
    span: tuple[int, int] | None,
    fallback_text: str,
    config: EnrichmentConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    start = span[0] if span is not None else None
    end = span[1] if span is not None else None
    return resolve_span_regions(
        layout_context,
        start=start,
        end=end,
        fallback_text=fallback_text,
        max_block_span=config.highlight_max_block_span,
        topk=config.highlight_window_topk,
    )


def _text_regions(
    *,
    layout_context: DocumentLayoutContext,
    span: tuple[int, int] | None,
    text: str,
    config: EnrichmentConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not text.strip():
        return [], []
    return _span_regions(
        layout_context=layout_context,
        span=span,
        fallback_text=text,
        config=config,
    )


def _attach_statement_regions(
    statements: list[ReferenceResolvedEnrichedStatementPayload],
    *,
    document_markdown: str,
    part_sources: dict[str, ExtractionPart],
    layout_context: DocumentLayoutContext,
    config: EnrichmentConfig,
) -> int:
    highlighted_count = 0

    for statement_index, statement in enumerate(statements):
        part_file = statement.get("part_file")
        extraction_part = (
            part_sources.get(part_file) if isinstance(part_file, str) else None
        )
        statement_text = (
            statement.get("statement", "")
            if isinstance(statement.get("statement"), str)
            else ""
        )

        statement_span = _locate_statement_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            statement_text=statement_text,
        )
        next_statement_boundary = _next_statement_boundary_after(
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
        proof_span = (
            _locate_proof_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                proof_text=proof_text,
                statement_span=statement_span,
            )
            if isinstance(proof_text, str) and proof_text.strip()
            else LocatedSpan(source_span=None, document_span=None)
        )

        statement_span = _recover_partial_statement_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            statement_text=statement_text,
            statement_span=statement_span,
            proof_span=proof_span,
            next_statement_boundary=next_statement_boundary,
            layout_context=layout_context,
        )

        if isinstance(proof_text, str) and proof_text.strip():
            proof_span = _locate_proof_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                proof_text=proof_text,
                statement_span=statement_span,
            )

        pdf_regions, line_regions = _text_regions(
            layout_context=layout_context,
            span=statement_span.document_span,
            text=statement_text,
            config=config,
        )

        attach_statement_location(
            statement,
            part_file=part_file if isinstance(part_file, str) else None,
            statement_span=statement_span,
            pdf_regions=pdf_regions,
            line_regions=line_regions,
        )

        if isinstance(proof_text, str):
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
            proof_span=proof_span,
            proof_pdf_regions=proof_pdf_regions,
            proof_line_regions=proof_line_regions,
        )

        if pdf_regions or line_regions:
            highlighted_count += 1

    return highlighted_count


def _run_enrichment(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
    parts: list[ExtractionPart],
    config: EnrichmentConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    statements, part_sources, parts_skipped = _flatten_extraction_parts(parts)
    registry = build_statement_registry(statements)
    equation_statement_registry = build_equation_statement_registry(statements)
    layout_context = build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )

    resolution_result = resolve_references(
        statements,
        registry,
        equation_statement_registry,
        bbox_index=layout_context.bbox_index,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
    )
    resolved_statements = _build_reference_resolved_enriched_statements(
        resolution_result.statements
    )
    highlighted_statements = _attach_statement_regions(
        resolved_statements,
        document_markdown=markdown_text,
        part_sources=part_sources,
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
            },
        ),
    }
    details = {
        "statements_total": len(result.get("statements", [])),
        "highlighted_statements": highlighted_statements,
    }
    return result, details
