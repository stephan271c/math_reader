from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.chat.models import ChatMessage, ChatThread
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
)
from app.documents.enums import DocumentStatus
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import sanitize_resolved_statements_for_app
from doc_processing.selection.alignment import SelectionAlignmentPageShard


def _sha256(data: bytes | str | None) -> str | None:
    if data is None:
        return None
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def artifact_source_hashes(
    artifact: DocumentArtifact | None,
) -> dict[str, str | None]:
    if artifact is None:
        return {
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
            "source_pdf_sha256": None,
        }
    return {
        "ocr_markdown_sha256": getattr(artifact, "ocr_markdown_sha256", None),
        "ocr_blocks_sha256": getattr(artifact, "ocr_blocks_sha256", None),
        "source_pdf_sha256": getattr(artifact, "source_pdf_sha256", None),
    }


def set_artifact_source_hashes(artifact: DocumentArtifact) -> None:
    artifact.ocr_markdown_sha256 = _sha256(artifact.ocr_markdown)
    artifact.ocr_blocks_sha256 = _canonical_json_sha256(artifact.ocr_blocks_json)
    artifact.source_pdf_sha256 = _sha256(artifact.source_pdf)


async def update_document_status(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        repository = DocumentsRepository(session)
        await repository.update_status(document_id, status)
        await session.commit()


def statement_extraction_progress(
    *,
    completed: int,
    total: int | None,
    message: str | None = None,
) -> dict[str, Any]:
    return {
        "phase": "statement_extraction",
        "completed": max(0, completed),
        "total": total if total is None else max(0, total),
        "unit": "parts",
        "message": message,
    }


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

    async def create_artifact(
        self,
        *,
        document_id: UUID,
        source_pdf: bytes | None = None,
        ocr_markdown: str | None = None,
        ocr_blocks_json: dict[str, Any] | list[Any] | None = None,
        rag_manifest_json: dict[str, Any] | None = None,
    ) -> DocumentArtifact:
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=ocr_markdown,
            ocr_blocks_json=ocr_blocks_json,
            rag_manifest_json=rag_manifest_json,
        )
        set_artifact_source_hashes(artifact)
        self.session.add(artifact)
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def get_artifact(self, document_id: UUID) -> DocumentArtifact | None:
        return await self.session.get(DocumentArtifact, document_id)

    async def get_or_create_artifact(self, document_id: UUID) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        if artifact is None:
            artifact = DocumentArtifact(document_id=document_id)
            self.session.add(artifact)
            await self.session.flush()
            await self.session.refresh(artifact)
        return artifact

    async def update_status(
        self, document_id: UUID, status: DocumentStatus
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")
        document.status = status
        if status != DocumentStatus.statement_failed:
            document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def update_processing_progress(
        self,
        *,
        document_id: UUID,
        progress: dict[str, Any] | None,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")
        document.processing_progress_json = progress
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def store_ocr_result(
        self,
        *,
        document_id: UUID,
        ocr_markdown: str,
        ocr_blocks_json: dict[str, Any] | list[Any],
        status: DocumentStatus,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        artifact = await self.get_or_create_artifact(document_id)
        artifact.ocr_markdown = ocr_markdown
        artifact.ocr_blocks_json = ocr_blocks_json
        artifact.rag_manifest_json = None
        set_artifact_source_hashes(artifact)
        document.status = status
        document.processing_progress_json = None
        await StatementIndexRepository(self.session).delete_for_document(
            document_id=document_id
        )
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        await self.delete_alignment_pages(document_id=document_id)
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def refresh_artifact_source_hashes(
        self,
        *,
        document_id: UUID,
    ) -> DocumentArtifact | None:
        artifact = await self.get_artifact(document_id)
        if artifact is None:
            return None
        set_artifact_source_hashes(artifact)
        await self.session.flush()
        return artifact

    async def replace_alignment_pages(
        self,
        *,
        document_id: UUID,
        shards: Sequence[SelectionAlignmentPageShard],
    ) -> list[DocumentAlignmentPage]:
        await self.delete_alignment_pages(document_id=document_id)
        pages: list[DocumentAlignmentPage] = []
        for shard in shards:
            source_hashes = shard.source_hashes
            page = DocumentAlignmentPage(
                document_id=document_id,
                page_index=shard.page_index,
                alignment_version=int(
                    shard.alignment_json.get("source_alignment_version", 0)
                ),
                source_ocr_markdown_sha256=source_hashes.get("ocr_markdown_sha256"),
                source_ocr_blocks_sha256=source_hashes.get("ocr_blocks_sha256"),
                source_pdf_sha256=source_hashes.get("source_pdf_sha256"),
                pdf_line_count=shard.pdf_line_count,
                mapped_line_count=shard.mapped_line_count,
                markdown_start_offset=shard.markdown_start_offset,
                markdown_end_offset=shard.markdown_end_offset,
                markdown_start_line=shard.markdown_start_line,
                markdown_end_line=shard.markdown_end_line,
                confidence=shard.confidence,
                alignment_json=shard.alignment_json,
            )
            self.session.add(page)
            pages.append(page)
        await self.session.flush()
        return pages

    async def add_alignment_page(
        self,
        *,
        document_id: UUID,
        shard: SelectionAlignmentPageShard,
    ) -> DocumentAlignmentPage:
        source_hashes = shard.source_hashes
        page = DocumentAlignmentPage(
            document_id=document_id,
            page_index=shard.page_index,
            alignment_version=int(
                shard.alignment_json.get("source_alignment_version", 0)
            ),
            source_ocr_markdown_sha256=source_hashes.get("ocr_markdown_sha256"),
            source_ocr_blocks_sha256=source_hashes.get("ocr_blocks_sha256"),
            source_pdf_sha256=source_hashes.get("source_pdf_sha256"),
            pdf_line_count=shard.pdf_line_count,
            mapped_line_count=shard.mapped_line_count,
            markdown_start_offset=shard.markdown_start_offset,
            markdown_end_offset=shard.markdown_end_offset,
            markdown_start_line=shard.markdown_start_line,
            markdown_end_line=shard.markdown_end_line,
            confidence=shard.confidence,
            alignment_json=shard.alignment_json,
        )
        self.session.add(page)
        return page

    async def delete_alignment_pages(self, *, document_id: UUID) -> None:
        await self.session.execute(
            delete(DocumentAlignmentPage).where(
                DocumentAlignmentPage.document_id == document_id
            )
        )

    async def list_alignment_pages(
        self,
        *,
        document_id: UUID,
        page_indices: Sequence[int] | None = None,
    ) -> list[DocumentAlignmentPage]:
        statement = select(DocumentAlignmentPage).where(
            DocumentAlignmentPage.document_id == document_id
        )
        if page_indices is not None:
            if not page_indices:
                return []
            statement = statement.where(
                DocumentAlignmentPage.page_index.in_(list(page_indices))
            )
        result = await self.session.scalars(
            statement.order_by(DocumentAlignmentPage.page_index.asc())
        )
        return list(result.all())

    async def get_alignment_page(
        self,
        *,
        document_id: UUID,
        page_index: int,
    ) -> DocumentAlignmentPage | None:
        return await self.session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": page_index},
        )

    async def store_annotated_pdf(
        self,
        *,
        document_id: UUID,
        annotated_pdf: bytes,
    ) -> DocumentArtifact:
        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = annotated_pdf
        artifact.annotated_pdf_sha256 = hashlib.sha256(annotated_pdf).hexdigest()
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def clear_annotated_pdf(self, *, document_id: UUID) -> DocumentArtifact:
        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = None
        artifact.annotated_pdf_sha256 = None
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def store_statement_pipeline_result(
        self,
        *,
        document_id: UUID,
        resolved_statements_json: dict[str, Any],
        status: DocumentStatus,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        sanitized_resolved_statements_json = sanitize_resolved_statements_for_app(
            resolved_statements_json
        )

        artifact = await self.get_or_create_artifact(document_id)
        await StatementIndexRepository(self.session).replace_for_document(
            document_id=document_id,
            resolved_statements_json=sanitized_resolved_statements_json,
            ocr_markdown=artifact.ocr_markdown,
        )
        document.status = status
        document.processing_progress_json = None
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

    async def get_with_artifact_fields(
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

    async def get_for_selection_resolution(self, document_id: UUID) -> Document | None:
        return await self.get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_markdown_sha256,
            DocumentArtifact.ocr_blocks_sha256,
            DocumentArtifact.source_pdf_sha256,
        )

    async def get_for_alignment_rebuild(self, document_id: UUID) -> Document | None:
        return await self.get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
            DocumentArtifact.ocr_blocks_json,
            DocumentArtifact.source_pdf,
            DocumentArtifact.ocr_markdown_sha256,
            DocumentArtifact.ocr_blocks_sha256,
            DocumentArtifact.source_pdf_sha256,
        )

    async def get_for_page_summary(self, document_id: UUID) -> Document | None:
        return await self.get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown_sha256,
            DocumentArtifact.ocr_blocks_sha256,
            DocumentArtifact.source_pdf_sha256,
        )

    async def get_for_markdown_read(self, document_id: UUID) -> Document | None:
        return await self.get_with_artifact_fields(
            document_id,
            DocumentArtifact.ocr_markdown,
        )

    async def get_for_pdf_read(self, document_id: UUID) -> Document | None:
        return await self.get_with_artifact_fields(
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
        return list(result.all())

    async def get_thread(self, thread_id: UUID) -> ChatThread | None:
        return await self.session.get(ChatThread, thread_id)

    async def get_thread_message(
        self, *, thread_id: UUID, message_id: UUID
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage).where(
                ChatMessage.id == message_id,
                ChatMessage.thread_id == thread_id,
            )
        )

    async def create_chat_anchor(
        self,
        *,
        document_id: UUID,
        thread_id: UUID,
        message_id: UUID | None,
        selected_text: str | None,
        pages_json: list[dict[str, Any]],
        source_offsets_json: dict[str, Any] | None,
        sentence_indices_json: list[int] | None,
    ) -> DocumentChatAnchor:
        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=message_id,
            selected_text=selected_text,
            pages_json=pages_json,
            source_offsets_json=source_offsets_json,
            sentence_indices_json=sentence_indices_json,
        )
        self.session.add(anchor)
        await self.session.flush()
        await self.session.refresh(anchor)
        return anchor

    async def list_chat_anchors(self, *, document_id: UUID) -> list[DocumentChatAnchor]:
        result = await self.session.scalars(
            select(DocumentChatAnchor)
            .where(DocumentChatAnchor.document_id == document_id)
            .order_by(DocumentChatAnchor.created_at.asc())
        )
        return list(result.all())

    async def get_chat_anchor(self, anchor_id: UUID) -> DocumentChatAnchor | None:
        return await self.session.get(DocumentChatAnchor, anchor_id)

    async def delete_chat_anchor(self, *, document_id: UUID, anchor_id: UUID) -> None:
        await self.session.execute(
            delete(DocumentChatAnchor).where(
                DocumentChatAnchor.id == anchor_id,
                DocumentChatAnchor.document_id == document_id,
            )
        )
        await self.session.flush()
