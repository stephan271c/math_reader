"""Mutation boundary for atomic statement-index replacement and deletion."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.builder import (
    StatementIndexInput,
    StatementRowDraft,
    build_statement_label_drafts,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.sanitization import AppResolvedStatements


def _document_statement_from_draft(
    *,
    document_id: UUID,
    draft: StatementRowDraft,
) -> DocumentStatement:
    statement = DocumentStatement(
        document_id=document_id,
        statement_index=draft.statement_index,
        statement_type=draft.statement_type,
        author_label=draft.author_label,
        system_number=draft.system_number,
        statement_text=draft.statement_text,
        statement_text_origin=draft.statement_text_origin,
        body_repair_json=None,
        proof_text=draft.proof_text,
        markdown_start_offset=draft.markdown_start_offset,
        markdown_end_offset=draft.markdown_end_offset,
        markdown_start_line=draft.markdown_start_line,
        markdown_end_line=draft.markdown_end_line,
        page_start_index=None,
        page_end_index=None,
        page_indices_json=[],
        pdf_regions_json=[],
        line_regions_json=[],
        statement_location_json=(
            {
                **draft.statement_location.to_payload(),
                "geometry_slices": [],
            }
            if draft.statement_location is not None
            else None
        ),
        proof_markdown_start_offset=draft.proof_markdown_start_offset,
        proof_markdown_end_offset=draft.proof_markdown_end_offset,
        proof_markdown_start_line=draft.proof_markdown_start_line,
        proof_markdown_end_line=draft.proof_markdown_end_line,
        proof_page_start_index=None,
        proof_page_end_index=None,
        proof_page_indices_json=[],
        proof_pdf_regions_json=[],
        proof_line_regions_json=[],
        proof_location_json=(
            {
                **draft.proof_location.to_payload(),
                "geometry_slices": [],
            }
            if draft.proof_location is not None
            else None
        ),
        equations=draft.equations,
        references=draft.references,
        used_by=draft.used_by,
    )
    statement.labels = [
        DocumentStatementLabel(
            document_id=document_id,
            label_kind=label.label_kind,
            normalized_type=label.normalized_type,
            normalized_label=label.normalized_label,
            statement=statement,
        )
        for label in build_statement_label_drafts(draft)
    ]
    return statement


class StatementIndexRepository:
    """Write persisted statement-index rows within the caller's transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def delete_for_document(self, *, document_id: UUID) -> None:
        await self.session.execute(
            delete(DocumentStatementLabel).where(
                DocumentStatementLabel.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        await self.session.flush()

    async def replace_for_document(
        self,
        *,
        document_id: UUID,
        app_resolved_statements: AppResolvedStatements,
        ocr_markdown: str,
    ) -> None:
        """Replace one document's statement index without owning commit/rollback."""

        drafts = build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements=app_resolved_statements,
                ocr_markdown=ocr_markdown,
            )
        )
        rows = [
            _document_statement_from_draft(document_id=document_id, draft=draft)
            for draft in link_statement_graph(drafts)
        ]

        await self.session.execute(
            delete(DocumentStatementLabel).where(
                DocumentStatementLabel.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        self.session.add_all(rows)
        await self.session.flush()
