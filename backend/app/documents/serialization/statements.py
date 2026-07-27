"""Statement serializers for document API response boundaries.

Statement-index read models already carry the canonical identity chosen by the
index layer; this module copies that identity and provenance into app-owned
response schemas.
"""

from __future__ import annotations

from uuid import UUID

from app.documents.schemas import (
    DocumentStatementCatalogItem,
    DocumentStatementDetailRead,
    DocumentStatementNameIdentifier,
    LineRegion,
    PdfRegion,
)
from app.documents.regions import line_regions_to_payload, pdf_regions_to_payload
from app.statement_index.context import statement_context
from app.statement_index.identifier_presentations import (
    statement_name_identifier_presentations,
)
from app.statement_index.schemas import (
    StatementCatalogRecord,
    StatementIndexRecord,
    statement_page_indices,
    statement_source_span_lines,
)


def serialize_statement_catalog_item(
    statement: StatementCatalogRecord,
    *,
    document_title: str,
) -> DocumentStatementCatalogItem:
    """Return the compact statement identity shape used by document catalogs."""

    return DocumentStatementCatalogItem(
        document_id=statement.document_id,
        document_title=document_title,
        statement_index=statement.statement_index,
        name=statement.name,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
        identifiers=[
            presentation.to_projection(DocumentStatementNameIdentifier)
            for presentation in statement.identifiers
        ],
        aliases=statement.aliases,
    )


def serialize_statement_detail(
    statement: StatementIndexRecord,
    *,
    document_title: str,
) -> DocumentStatementDetailRead:
    """Build a detail response while preserving statement-index provenance.

    Regions are re-instantiated as document schemas so callers receive the
    app-owned API shape, not mutable pipeline payloads.
    """

    context = statement_context(statement)
    pdf_regions = [
        PdfRegion(**payload)
        for payload in pdf_regions_to_payload(statement.pdf_regions)
    ]
    line_regions = [
        LineRegion(**payload)
        for payload in line_regions_to_payload(statement.line_regions)
    ]
    proof_pdf_regions = [
        PdfRegion(**payload)
        for payload in pdf_regions_to_payload(statement.proof_pdf_regions)
    ]
    proof_line_regions = [
        LineRegion(**payload)
        for payload in line_regions_to_payload(statement.proof_line_regions)
    ]
    identifier_presentations = statement_name_identifier_presentations(
        labels=statement.labels,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
    )
    markdown_start_line, markdown_end_line = statement_source_span_lines(
        statement.source_span
    )
    proof_markdown_start_line, proof_markdown_end_line = statement_source_span_lines(
        statement.proof_source_span
    )
    return DocumentStatementDetailRead(
        document_id=UUID(context["document_id"]),
        document_title=document_title,
        statement_index=context["statement_index"],
        name=context["name"],
        statement_type=context["statement_type"],
        author_label=context["author_label"],
        system_number=context["system_number"],
        identifiers=[
            presentation.to_projection(DocumentStatementNameIdentifier)
            for presentation in identifier_presentations
        ],
        aliases=context["aliases"],
        statement_text=statement.statement_text,
        statement_text_origin=statement.statement_text_origin,
        body_repair=statement.body_repair,
        proof_text=statement.proof_text,
        references=statement.references,
        used_by=statement.used_by,
        page_indices=statement_page_indices(statement.page_coverage),
        pdf_regions=pdf_regions,
        line_regions=line_regions,
        markdown_start_line=markdown_start_line,
        markdown_end_line=markdown_end_line,
        proof_page_indices=statement_page_indices(statement.proof_page_coverage),
        proof_pdf_regions=proof_pdf_regions,
        proof_line_regions=proof_line_regions,
        proof_markdown_start_line=proof_markdown_start_line,
        proof_markdown_end_line=proof_markdown_end_line,
    )
