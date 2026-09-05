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

from sqlalchemy import delete, func, select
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
    DocumentStatementExtractionCheckpoint,
    DocumentTexSourceCheckpoint,
)
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement


@dataclass(frozen=True, slots=True)
class OcrLayoutSourceIdentityRow:
    """Scalar OCR/layout provenance used before hydrating large JSON artifacts."""

    document_id: UUID
    pipeline_generation_id: UUID
    artifact_document_id: UUID | None
    ocr_revision: int | None
    pdf_line_index_version: int | None
    has_ocr_markdown: bool
    has_ocr_blocks: bool
    has_pdf_line_index: bool


@dataclass(frozen=True, slots=True)
class SourcePdfReadRow:
    """Scalar source-PDF response projection with no unrelated artifacts."""

    document_id: UUID
    filename: str
    media_type: str
    source_pdf: bytes | None


@dataclass(frozen=True, slots=True)
class DocumentTextReadRow:
    """Minimal authorized-document projection used to resolve readable text."""

    document_id: UUID
    title: str
    ocr_markdown: str | None
    source_pdf: bytes | None
    ocr_revision: int | None


@dataclass(frozen=True, slots=True)
class DocumentPdfPresenceRow:
    """Document state plus a source-presence flag, without loading PDF bytes."""

    document: Document
    has_source_pdf: bool


@dataclass(frozen=True, slots=True)
class OcrSourceDocumentRow:
    """OCR source metadata plus a derived byte count, without loading PDF bytes."""

    document: Document
    source_pdf_byte_count: int | None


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
        title_origin: str = "user",
        original_filename: str,
        media_type: str,
        status: DocumentStatus,
    ) -> Document:
        document = Document(
            pipeline_generation_id=pipeline_generation_id,
            title=title,
            title_origin=title_origin,
            original_filename=original_filename,
            media_type=media_type,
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

    async def get_id_by_project_filename(
        self, project_id: UUID, filename: str
    ) -> UUID | None:
        """Resolve an exact stored name within the authorized project collection."""

        result = await self.session.execute(
            select(Document.id)
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .where(
                ProjectDocument.project_id == project_id,
                Document.original_filename == filename,
            )
        )
        return result.scalar_one_or_none()

    async def lock_for_membership_removal(self, document_id: UUID) -> Document | None:
        """Serialize membership removals that may orphan this document."""

        return await self.session.scalar(
            select(Document).where(Document.id == document_id).with_for_update()
        )

    async def get_for_ocr_source_load(
        self, document_id: UUID
    ) -> OcrSourceDocumentRow | None:
        """Load source payloads and version metadata for the current generation."""

        result = await self.session.execute(
            select(Document, func.length(DocumentArtifact.source_pdf))
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .options(
                load_only(
                    Document.id,
                    Document.pipeline_generation_id,
                    raiseload=True,
                ),
                selectinload(Document.artifact).load_only(
                    DocumentArtifact.ocr_markdown,
                    DocumentArtifact.ocr_blocks_json,
                    DocumentArtifact.ocr_revision,
                    DocumentArtifact.pdf_line_index_json,
                    DocumentArtifact.pdf_line_index_version,
                    raiseload=True,
                ),
            )
            .where(Document.id == document_id)
        )
        row = result.one_or_none()
        if row is None:
            return None
        return OcrSourceDocumentRow(
            document=row[0],
            source_pdf_byte_count=row[1],
        )

    async def get_ocr_layout_source_identity(
        self,
        document_id: UUID,
    ) -> OcrLayoutSourceIdentityRow | None:
        """Read cache-key provenance without selecting OCR or geometry payloads."""

        result = await self.session.execute(
            select(
                Document.id,
                Document.pipeline_generation_id,
                DocumentArtifact.document_id,
                DocumentArtifact.ocr_revision,
                DocumentArtifact.pdf_line_index_version,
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

    async def _get_alignment_source_with_artifact_fields(
        self,
        document_id: UUID,
        *artifact_fields: Any,
    ) -> Document | None:
        """Load only document identity and artifacts consumed by alignment."""

        return await self.session.scalar(
            select(Document)
            .options(
                load_only(
                    Document.id,
                    Document.pipeline_generation_id,
                    raiseload=True,
                ),
                selectinload(Document.artifact).load_only(
                    *artifact_fields,
                    raiseload=True,
                ),
            )
            .where(Document.id == document_id)
        )

    async def get_alignment_read_source(
        self,
        document_id: UUID,
    ) -> AlignmentReadSource | None:
        """Return current-generation OCR Markdown for alignment-backed reads."""

        document = await self._get_alignment_source_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_revision,
            DocumentArtifact.pdf_line_index_json,
            DocumentArtifact.pdf_line_index_version,
        )
        if document is None:
            return None
        return alignment_read_source_from_document(document)

    async def get_alignment_page_build_source(
        self,
        document_id: UUID,
    ) -> AlignmentPageBuildSource | None:
        """Return only the OCR and line-index material consumed by alignment."""

        document = await self._get_alignment_source_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_blocks_json,
            DocumentArtifact.pdf_line_index_json,
            DocumentArtifact.pdf_line_index_version,
            DocumentArtifact.ocr_revision,
        )
        if document is None:
            return None
        return alignment_page_build_source_from_document(document)

    async def get_page_alignment_summary_read_source(
        self,
        document_id: UUID,
    ) -> PageAlignmentSummaryReadSource | None:
        """Return current generation for page-summary freshness checks."""

        document = await self._get_alignment_source_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_revision,
        )
        if document is None:
            return None
        return page_alignment_summary_read_source_from_document(document)

    async def get_for_text_read(self, document_id: UUID) -> DocumentTextReadRow | None:
        """Load only identity and source fields used by project source reading."""

        result = await self.session.execute(
            select(
                Document.id,
                Document.title,
                DocumentArtifact.ocr_markdown,
                DocumentArtifact.source_pdf,
                DocumentArtifact.ocr_revision,
            )
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(Document.id == document_id)
        )
        row = result.one_or_none()
        if row is None:
            return None
        return DocumentTextReadRow(*row)

    async def get_source_pdf_read(self, document_id: UUID) -> SourcePdfReadRow | None:
        """Select only identity, filename, and the immutable PDF bytes served."""

        result = await self.session.execute(
            select(
                Document.id,
                Document.original_filename,
                Document.media_type,
                DocumentArtifact.source_pdf,
            )
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(Document.id == document_id)
        )
        row = result.one_or_none()
        if row is None:
            return None
        return SourcePdfReadRow(*row)

    async def get_pdf_presence(
        self,
        document_id: UUID,
    ) -> DocumentPdfPresenceRow | None:
        """Read document state and source existence without selecting blob bytes."""

        result = await self.session.execute(
            select(Document, DocumentArtifact.source_pdf.is_not(None))
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(Document.id == document_id)
        )
        row = result.one_or_none()
        if row is None:
            return None
        return DocumentPdfPresenceRow(document=row[0], has_source_pdf=bool(row[1]))

    async def get_for_ocr_pdf_read(self, document_id: UUID) -> Document | None:
        """Load immutable source PDF bytes for OCR."""

        return await self.session.scalar(
            select(Document)
            .options(
                load_only(Document.id),
                selectinload(Document.artifact).load_only(
                    DocumentArtifact.source_pdf,
                ),
            )
            .where(Document.id == document_id)
        )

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
            delete(DocumentStatementExtractionCheckpoint).where(
                DocumentStatementExtractionCheckpoint.document_id.in_(
                    orphaned_document_ids
                )
            )
        )
        await self.session.execute(
            delete(DocumentTexSourceCheckpoint).where(
                DocumentTexSourceCheckpoint.document_id.in_(orphaned_document_ids)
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
