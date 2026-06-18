from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import delete, inspect, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only, selectinload

from app.documents.alignment.sources import (
    AlignmentSourceInvariantError,
    AlignmentSourceOcrNotReadyError,
    AlignmentPageBuildSource,
    PageAlignmentSummaryReadSource,
    SelectionAlignmentReadSource,
    page_alignment_summary_read_source_from_document,
    selection_alignment_source_from_document,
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
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot


class DocumentsRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_document(
        self,
        *,
        title: str,
        original_filename: str,
        content_type: str | None,
        file_size: int,
        checksum_sha256: str,
        status: DocumentStatus,
    ) -> Document:
        document = Document(
            title=title,
            original_filename=original_filename,
            content_type=content_type,
            file_size=file_size,
            checksum_sha256=checksum_sha256,
            status=status,
        )
        self.session.add(document)
        await self.session.flush()
        await self.session.refresh(document)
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

    async def _get_with_artifact_fields(
        self,
        document_id: UUID,
        *artifact_fields: Any,
    ) -> Document | None:
        options = [selectinload(Document.project_links)]
        if artifact_fields:
            options.append(selectinload(Document.artifact).load_only(*artifact_fields))
        else:
            options.append(selectinload(Document.artifact))
        return await self.session.scalar(
            select(Document).options(*options).where(Document.id == document_id)
        )

    async def get_selection_alignment_source(
        self,
        document_id: UUID,
    ) -> SelectionAlignmentReadSource | None:
        document = await self._get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_markdown_sha256,
            DocumentArtifact.ocr_blocks_sha256,
            DocumentArtifact.source_pdf_sha256,
        )
        if document is None:
            return None
        return selection_alignment_source_from_document(document)

    async def get_alignment_page_build_source(
        self,
        document_id: UUID,
    ) -> AlignmentPageBuildSource | None:
        document = await self._get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_blocks_json,
            DocumentArtifact.source_pdf,
        )
        if document is None:
            return None
        return _alignment_page_build_source_from_loaded_document(document)

    async def get_for_rag_indexing(self, document_id: UUID) -> Document | None:
        return await self.session.scalar(
            select(Document)
            .options(
                load_only(Document.id),
                selectinload(Document.artifact).load_only(
                    DocumentArtifact.ocr_markdown,
                    DocumentArtifact.ocr_blocks_json,
                    DocumentArtifact.source_pdf,
                    DocumentArtifact.ocr_markdown_sha256,
                    DocumentArtifact.ocr_blocks_sha256,
                    DocumentArtifact.source_pdf_sha256,
                ),
            )
            .where(Document.id == document_id)
        )

    async def get_page_alignment_summary_read_source(
        self,
        document_id: UUID,
    ) -> PageAlignmentSummaryReadSource | None:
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
            DocumentArtifact.annotated_pdf_sha256,
            DocumentArtifact.annotation_revision,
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
        return [UUID(str(project_id)) for project_id in result.all()]

    async def delete_orphaned_documents(
        self, document_ids: Sequence[UUID]
    ) -> list[UUID]:
        unique_document_ids = list(dict.fromkeys(document_ids))
        if not unique_document_ids:
            return []

        linked_result = await self.session.scalars(
            select(ProjectDocument.document_id).where(
                ProjectDocument.document_id.in_(unique_document_ids)
            )
        )
        linked_document_ids = {UUID(str(document_id)) for document_id in linked_result}
        orphaned_document_ids = [
            document_id
            for document_id in unique_document_ids
            if document_id not in linked_document_ids
        ]
        if not orphaned_document_ids:
            return []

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


def _alignment_page_build_source_from_loaded_document(
    document: Document,
) -> AlignmentPageBuildSource:
    context = "alignment page build source"
    state = inspect(document)
    if "artifact" in state.unloaded or "artifact" in state.expired_attributes:
        raise AlignmentSourceInvariantError(
            f"{context} requires the artifact relationship to be loaded"
        )
    artifact = state.attrs.artifact.value
    if artifact is None:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires a loaded document artifact"
        )

    artifact_state = inspect(artifact)
    unloaded = artifact_state.unloaded | artifact_state.expired_attributes
    fields = ("ocr_markdown", "ocr_blocks_json", "source_pdf")
    missing = [field for field in fields if field in unloaded]
    if missing:
        joined = ", ".join(f"artifact.{field}" for field in missing)
        raise AlignmentSourceInvariantError(
            f"{context} requires loaded fields: {joined}"
        )

    if document.id is None:
        raise AlignmentSourceInvariantError(f"{context} requires a document id")
    document_id = UUID(str(document.id))

    _require_selection_alignment_source_artifact(
        artifact,
        document_id=document_id,
        context=context,
    )

    assert isinstance(artifact.ocr_markdown, str)
    assert isinstance(artifact.ocr_blocks_json, list)
    assert isinstance(artifact.source_pdf, bytes)
    try:
        return AlignmentPageBuildSource(
            document_id=document_id,
            source=AlignmentSourceSnapshot(
                markdown_text=artifact.ocr_markdown,
                ocr_blocks=artifact.ocr_blocks_json,
                source_pdf=artifact.source_pdf,
            ),
        )
    except TypeError as exc:
        raise AlignmentSourceInvariantError(str(exc)) from exc
    except ValueError as exc:
        raise AlignmentSourceOcrNotReadyError(str(exc)) from exc


def _require_selection_alignment_source_artifact(
    artifact: DocumentArtifact,
    *,
    document_id: UUID,
    context: str,
) -> None:
    if not isinstance(artifact.ocr_markdown, str) or not artifact.ocr_markdown.strip():
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires non-empty OCR markdown for document {document_id}"
        )
    if not isinstance(artifact.ocr_blocks_json, list) or not artifact.ocr_blocks_json:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires OCR page blocks for document {document_id}"
        )
    if not isinstance(artifact.source_pdf, bytes) or not artifact.source_pdf:
        raise AlignmentSourceOcrNotReadyError(
            f"{context} requires source PDF bytes for document {document_id}"
        )
