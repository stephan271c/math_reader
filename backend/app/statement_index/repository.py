"""Mutation boundary for atomic statement-index replacement and deletion."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment.reader import (
    AlignmentIndexReader,
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.repositories.documents import DocumentsRepository
from app.statement_index.builder import (
    StatementIndexInput,
    StatementRowDraft,
    build_statement_label_drafts,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.contracts import StatementIndexAlignmentAdmissionError
from app.statement_index.models import (
    DocumentStatement,
    DocumentStatementEdge,
    DocumentStatementLabel,
)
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
        proof_text=draft.proof_text,
        markdown_start_offset=draft.markdown_start_offset,
        markdown_end_offset=draft.markdown_end_offset,
        proof_markdown_start_offset=draft.proof_markdown_start_offset,
        proof_markdown_end_offset=draft.proof_markdown_end_offset,
    )
    statement.labels = [
        DocumentStatementLabel(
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

        drafts = self._build_drafts(
            app_resolved_statements=app_resolved_statements,
            ocr_markdown=ocr_markdown,
        )
        await self._replace_drafts(document_id=document_id, drafts=drafts)

    async def publish_for_document(
        self,
        *,
        document_id: UUID,
        app_resolved_statements: AppResolvedStatements,
        ocr_markdown: str,
    ) -> None:
        """Admit citable spans, then atomically replace the published index."""

        drafts = self._build_drafts(
            app_resolved_statements=app_resolved_statements,
            ocr_markdown=ocr_markdown,
        )
        await self._require_current_alignment_admission(
            document_id=document_id,
            ocr_markdown=ocr_markdown,
            drafts=drafts,
        )
        await self._replace_drafts(document_id=document_id, drafts=drafts)

    @staticmethod
    def _build_drafts(
        *,
        app_resolved_statements: AppResolvedStatements,
        ocr_markdown: str,
    ) -> list[StatementRowDraft]:
        return build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements=app_resolved_statements,
                ocr_markdown=ocr_markdown,
            )
        )

    async def _replace_drafts(
        self,
        *,
        document_id: UUID,
        drafts: list[StatementRowDraft],
    ) -> None:
        rows = [
            _document_statement_from_draft(document_id=document_id, draft=draft)
            for draft in link_statement_graph(drafts)
        ]

        await self.session.execute(
            delete(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        self.session.add_all(rows)
        await self.session.flush()
        rows_by_index = {row.statement_index: row for row in rows}
        self.session.add_all(
            DocumentStatementEdge(
                source_statement_id=rows_by_index[draft.statement_index].id,
                target_statement_id=rows_by_index[target_index].id,
                ordinal=ordinal,
            )
            for draft in drafts
            for ordinal, target_index in enumerate(draft.references)
        )
        await self.session.flush()

    async def _require_current_alignment_admission(
        self,
        *,
        document_id: UUID,
        ocr_markdown: str,
        drafts: list[StatementRowDraft],
    ) -> None:
        """Reject uncitable rows before deleting the currently published index."""

        if not drafts:
            return
        try:
            source = await DocumentsRepository(self.session).get_alignment_read_source(
                document_id
            )
            if source is None or source.ocr_markdown != ocr_markdown:
                raise StatementIndexAlignmentAdmissionError(
                    "Statement publication requires the current OCR Markdown."
                )
            alignment = (
                await AlignmentIndexReader().require_current_document_alignment_index(
                    source=source,
                    session=self.session,
                )
            )
        except StatementIndexAlignmentAdmissionError:
            raise
        except (
            AlignmentInvariantError,
            AlignmentSourceOcrNotReadyError,
            AlignmentUnavailableError,
            TypeError,
            ValueError,
        ) as exc:
            raise StatementIndexAlignmentAdmissionError(
                "Statement publication requires complete current persisted alignment."
            ) from exc

        spans = [
            (draft.markdown_start_offset, draft.markdown_end_offset) for draft in drafts
        ]
        spans.extend(
            (draft.proof_markdown_start_offset, draft.proof_markdown_end_offset)
            for draft in drafts
            if draft.proof_markdown_start_offset is not None
            and draft.proof_markdown_end_offset is not None
        )
        resolved = alignment.resolve_markdown_spans(spans)
        if any(not item.pdf_regions or not item.line_regions for item in resolved):
            raise StatementIndexAlignmentAdmissionError(
                "Every accepted statement/proof range must resolve through current "
                "persisted alignment."
            )
