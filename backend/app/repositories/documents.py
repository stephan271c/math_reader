from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.document import Document, DocumentArtifact, DocumentChunk
from app.models.enums import DocumentStatus
from app.models.project import ProjectDocument
from app.services.embedding import embed_texts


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
        resolved_statements_json: dict[str, Any] | None = None,
        statement_highlights_json: list[dict[str, Any]] | None = None,
        rag_manifest_json: dict[str, Any] | None = None,
    ) -> DocumentArtifact:
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=ocr_markdown,
            ocr_blocks_json=ocr_blocks_json,
            resolved_statements_json=resolved_statements_json,
            statement_highlights_json=statement_highlights_json,
            rag_manifest_json=rag_manifest_json,
        )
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

    async def update_status(self, document_id: UUID, status: DocumentStatus) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")
        document.status = status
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
        selection_alignment_json: dict[str, Any] | None = None,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        artifact = await self.get_or_create_artifact(document_id)
        artifact.ocr_markdown = ocr_markdown
        artifact.ocr_blocks_json = ocr_blocks_json
        if selection_alignment_json is not None:
            artifact.selection_alignment_json = selection_alignment_json
        artifact.artifact_version += 1
        document.status = status
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def store_selection_alignment(
        self,
        *,
        document_id: UUID,
        selection_alignment_json: dict[str, Any],
    ) -> DocumentArtifact:
        artifact = await self.get_or_create_artifact(document_id)
        artifact.selection_alignment_json = selection_alignment_json
        artifact.artifact_version += 1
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

        artifact = await self.get_or_create_artifact(document_id)
        artifact.resolved_statements_json = resolved_statements_json
        artifact.statement_highlights_json = None
        artifact.artifact_version += 1
        document.status = status
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def replace_document_chunks(
        self,
        *,
        document_id: UUID,
        chunks: Sequence[dict[str, Any]],
    ) -> None:
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        texts = [str(chunk["text"]) for chunk in chunks]
        embeddings = await asyncio.to_thread(embed_texts, texts)
        for chunk, embedding in zip(chunks, embeddings):
            self.session.add(
                DocumentChunk(
                    document_id=document_id,
                    chunk_id=str(chunk["chunk_id"]),
                    text=str(chunk["text"]),
                    source_offsets=chunk.get("source_offsets"),
                    metadata_json=chunk.get("metadata_json"),
                    embedding=embedding,
                )
            )
        await self.session.flush()

    async def store_rag_result(
        self,
        *,
        document_id: UUID,
        rag_manifest_json: dict[str, Any],
        chunks: Sequence[dict[str, Any]],
        status: DocumentStatus,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        artifact = await self.get_or_create_artifact(document_id)
        artifact.rag_manifest_json = rag_manifest_json
        artifact.artifact_version += 1
        await self.replace_document_chunks(document_id=document_id, chunks=chunks)
        document.status = status
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def get(self, document_id: UUID) -> Document | None:
        result = await self.session.scalar(
            select(Document)
            .options(selectinload(Document.project_links), selectinload(Document.artifact))
            .where(Document.id == document_id)
        )
        return result

    async def list(self) -> list[Document]:
        result = await self.session.scalars(
            select(Document)
            .options(selectinload(Document.project_links), selectinload(Document.artifact))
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
            select(ProjectDocument.project_id).where(ProjectDocument.document_id == document_id)
        )
        return list(result.all())
