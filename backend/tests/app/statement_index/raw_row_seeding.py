"""Explicit test-only support for seeding compact statement-index rows."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.builder import (
    StatementIndexInput,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.models import DocumentStatement, DocumentStatementEdge
from app.statement_index.repository import _document_statement_from_draft
from app.statement_index.sanitization import AppResolvedStatements


async def seed_statement_index_rows(
    session: AsyncSession,
    *,
    document_id: UUID,
    app_resolved_statements: AppResolvedStatements,
    ocr_markdown: str,
) -> None:
    """Seed final rows without exercising the production publication boundary.

    Read-path fixtures may intentionally omit accepted ranges or use partial OCR
    artifacts. Give those rows explicit synthetic compact ranges here rather than
    weakening the production writer.
    """

    await session.execute(
        delete(DocumentStatement).where(DocumentStatement.document_id == document_id)
    )
    payload = app_resolved_statements.as_dict()
    statements = payload.get("statements", [])
    next_offset = max(
        (
            value + 1
            for statement in statements
            for field_name in (
                "markdown_end_offset",
                "proof_markdown_end_offset",
            )
            if type(value := statement.get(field_name)) is int
        ),
        default=0,
    )
    for statement in statements:
        start = statement.get("markdown_start_offset")
        end = statement.get("markdown_end_offset")
        if type(start) is not int or type(end) is not int:
            start = next_offset
            end = start + 1
            statement["markdown_start_offset"] = start
            statement["markdown_end_offset"] = end
        next_offset = max(next_offset, end + 1)
        if statement.get("proof") is None:
            continue
        proof_start = statement.get("proof_markdown_start_offset")
        proof_end = statement.get("proof_markdown_end_offset")
        if type(proof_start) is not int or type(proof_end) is not int:
            proof_start = next_offset
            proof_end = proof_start + 1
            statement["proof_markdown_start_offset"] = proof_start
            statement["proof_markdown_end_offset"] = proof_end
        next_offset = max(next_offset, proof_end + 1)
    seed_markdown = ocr_markdown.ljust(next_offset)
    seed_projection = AppResolvedStatements.from_pipeline_payload(payload)
    drafts = link_statement_graph(
        build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements=seed_projection,
                ocr_markdown=seed_markdown,
            )
        )
    )
    rows = [
        _document_statement_from_draft(document_id=document_id, draft=draft)
        for draft in drafts
    ]
    session.add_all(rows)
    await session.flush()
    rows_by_index = {row.statement_index: row for row in rows}
    session.add_all(
        DocumentStatementEdge(
            source_statement_id=rows_by_index[draft.statement_index].id,
            target_statement_id=rows_by_index[target_index].id,
            ordinal=ordinal,
        )
        for draft in drafts
        for ordinal, target_index in enumerate(draft.references)
    )
    await session.flush()
