"""Document aggregate queries and source-loading shapes.

Specialized getters load only the artifact fields needed by downstream source
adapters, keeping OCR, alignment, and summary boundaries explicit instead of
relying on lazy relationship access during validation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only, selectinload

from app.arxiv.models import ArxivDocumentSource
from app.documents.alignment.sources import (
    AlignmentPageBuildSource,
    PageAlignmentSummaryReadSource,
    AlignmentReadSource,
    alignment_page_build_source_from_document,
    alignment_read_source_from_document,
    page_alignment_summary_read_source_from_document,
)
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
    DocumentStatementExtractionPart,
)
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel


@dataclass(frozen=True, slots=True)
class OcrLayoutSourceIdentityRow:
    """Scalar OCR/layout provenance used before hydrating large JSON artifacts."""

    document_id: UUID
    artifact_document_id: UUID | None
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None
    pdf_line_index_version: int | None
    pdf_line_index_source_pdf_sha256: str | None
    has_ocr_markdown: bool
    has_ocr_blocks: bool
    has_pdf_line_index: bool


class DocumentsRepository:
    """Persists document aggregate rows; callers own commit and rollback scope."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_document(
        self,
        *,
        document_id: UUID | None = None,
        pipeline_generation_id: UUID,
        title: str,
        original_filename: str,
        file_size: int,
        checksum_sha256: str,
        status: DocumentStatus,
    ) -> Document:
        document = Document(
            pipeline_generation_id=pipeline_generation_id,
            title=title,
            original_filename=original_filename,
            file_size=file_size,
            checksum_sha256=checksum_sha256,
            status=status,
        )
        if document_id is not None:
            document.id = document_id
        self.session.add(document)
        await self.session.flush()
        return document

    async def get(self, document_id: UUID) -> Document | None:
        result = await self.session.scalar(
            select(Document)
            .options(
                selectinload(Document.project_links), selectinload(Document.artifact)
            )
            .where(Document.id == document_id)
        )
        return result

    async def get_basic(self, document_id: UUID) -> Document | None:
        return await self.session.get(Document, document_id)

    async def get_for_read(self, document_id: UUID) -> Document | None:
        return await self.session.scalar(
            select(Document)
            .options(selectinload(Document.project_links))
            .where(Document.id == document_id)
        )

    async def get_for_ocr_source_load(self, document_id: UUID) -> Document | None:
        """Load source payloads and hashes needed to inspect OCR provenance."""

        return await self.session.scalar(
            select(Document)
            .options(
                load_only(Document.id, Document.file_size, raiseload=True),
                selectinload(Document.artifact).load_only(
                    DocumentArtifact.ocr_markdown,
                    DocumentArtifact.ocr_blocks_json,
                    DocumentArtifact.ocr_markdown_sha256,
                    DocumentArtifact.ocr_blocks_sha256,
                    DocumentArtifact.source_pdf_sha256,
                    DocumentArtifact.pdf_line_index_json,
                    DocumentArtifact.pdf_line_index_version,
                    DocumentArtifact.pdf_line_index_source_pdf_sha256,
                    raiseload=True,
                ),
            )
            .where(Document.id == document_id)
        )

    async def get_ocr_layout_source_identity(
        self,
        document_id: UUID,
    ) -> OcrLayoutSourceIdentityRow | None:
        """Read cache-key provenance without selecting OCR or geometry payloads."""

        result = await self.session.execute(
            select(
                Document.id,
                DocumentArtifact.document_id,
                DocumentArtifact.ocr_markdown_sha256,
                DocumentArtifact.ocr_blocks_sha256,
                DocumentArtifact.source_pdf_sha256,
                DocumentArtifact.pdf_line_index_version,
                DocumentArtifact.pdf_line_index_source_pdf_sha256,
                DocumentArtifact.ocr_markdown.is_not(None),
                DocumentArtifact.ocr_blocks_json.is_not(None),
                DocumentArtifact.pdf_line_index_json.is_not(None),
            )
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(Document.id == document_id)
        )
        row = result.one_or_none()
        if row is None:
            return None
        return OcrLayoutSourceIdentityRow(*row)

    async def _get_with_artifact_fields(
        self,
        document_id: UUID,
        *artifact_fields: Any,
    ) -> Document | None:
        """Load only the exact artifact columns a specialized reader expects."""

        if artifact_fields:
            artifact_option = selectinload(Document.artifact).load_only(
                *artifact_fields
            )
        else:
            artifact_option = selectinload(Document.artifact)
        return await self.session.scalar(
            select(Document).options(artifact_option).where(Document.id == document_id)
        )

    async def get_alignment_read_source(
        self,
        document_id: UUID,
    ) -> AlignmentReadSource | None:
        """Return OCR markdown plus hashes for alignment-backed selection reads."""

        document = await self._get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_markdown_sha256,
            DocumentArtifact.ocr_blocks_sha256,
            DocumentArtifact.source_pdf_sha256,
        )
        if document is None:
            return None
        return alignment_read_source_from_document(document)

    async def get_alignment_page_build_source(
        self,
        document_id: UUID,
    ) -> AlignmentPageBuildSource | None:
        """Return complete source material for building alignment page shards."""

        document = await self._get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_blocks_json,
            DocumentArtifact.source_pdf,
            DocumentArtifact.source_pdf_sha256,
            DocumentArtifact.pdf_line_index_json,
            DocumentArtifact.pdf_line_index_version,
            DocumentArtifact.pdf_line_index_source_pdf_sha256,
        )
        if document is None:
            return None
        return alignment_page_build_source_from_document(document)

    async def get_page_alignment_summary_read_source(
        self,
        document_id: UUID,
    ) -> PageAlignmentSummaryReadSource | None:
        """Return only current source hashes for page-summary freshness checks."""

        document = await self._get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown_sha256,
            DocumentArtifact.ocr_blocks_sha256,
            DocumentArtifact.source_pdf_sha256,
        )
        if document is None:
            return None
        return page_alignment_summary_read_source_from_document(document)

    async def get_for_markdown_read(self, document_id: UUID) -> Document | None:
        return await self._get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
        )

    async def get_for_pdf_read(self, document_id: UUID) -> Document | None:
        return await self._get_with_artifact_fields(
            document_id,
            DocumentArtifact.source_pdf,
            DocumentArtifact.annotated_pdf,
        )

    async def get_for_ocr_pdf_read(self, document_id: UUID) -> Document | None:
        """Load source bytes with the canonical original-PDF document digest."""

        return await self.session.scalar(
            select(Document)
            .options(
                load_only(Document.id, Document.checksum_sha256),
                selectinload(Document.artifact).load_only(
                    DocumentArtifact.source_pdf,
                ),
            )
            .where(Document.id == document_id)
        )

    async def list(self) -> list[Document]:
        result = await self.session.scalars(
            select(Document)
            .options(selectinload(Document.project_links))
            .order_by(Document.created_at.desc())
        )
        return list(result.all())

    async def get_many(self, document_ids: Sequence[UUID]) -> list[Document]:
        if not document_ids:
            return []
        result = await self.session.scalars(
            select(Document).where(Document.id.in_(list(document_ids)))
        )
        return list(result.all())

    async def list_project_ids(self, document_id: UUID) -> list[UUID]:
        result = await self.session.scalars(
            select(ProjectDocument.project_id).where(
                ProjectDocument.document_id == document_id
            )
        )
        return list(result.all())

    async def delete_orphaned_documents(
        self, document_ids: Sequence[UUID]
    ) -> list[UUID]:
        """Delete unlinked documents and their dependent rows in this transaction."""

        unique_document_ids = list(dict.fromkeys(document_ids))
        if not unique_document_ids:
            return []

        linked_result = await self.session.scalars(
            select(ProjectDocument.document_id).where(
                ProjectDocument.document_id.in_(unique_document_ids)
            )
        )
        linked_document_ids = set(linked_result)
        orphaned_document_ids = [
            document_id
            for document_id in unique_document_ids
            if document_id not in linked_document_ids
        ]
        if not orphaned_document_ids:
            return []

        # Bulk deletes bypass ORM cascades, so dependent rows are removed
        # explicitly before deleting the document rows.
        await self.session.execute(
            delete(ArxivDocumentSource).where(
                ArxivDocumentSource.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(DocumentStatementLabel).where(
                DocumentStatementLabel.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(DocumentStatement).where(
                DocumentStatement.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(DocumentAlignmentPage).where(
                DocumentAlignmentPage.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(DocumentStatementExtractionPart).where(
                DocumentStatementExtractionPart.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(DocumentChatAnchor).where(
                DocumentChatAnchor.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(DocumentArtifact).where(
                DocumentArtifact.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(ProjectDocument).where(
                ProjectDocument.document_id.in_(orphaned_document_ids)
            )
        )
        await self.session.execute(
            delete(Document).where(Document.id.in_(orphaned_document_ids))
        )
        await self.session.flush()
        return orphaned_document_ids
