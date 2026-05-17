from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.models import Document
from app.documents.enums import DocumentStatus
from app.documents.repository import DocumentsRepository
from app.rag.models import DocumentChunk


class RAGRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_document_chunks(
        self,
        *,
        document_id: UUID,
        chunks: Sequence[dict[str, Any]],
        embeddings: Sequence[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match.")

        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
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
        embeddings: Sequence[list[float]],
        status: DocumentStatus,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        artifact = await DocumentsRepository(self.session).get_or_create_artifact(
            document_id
        )
        artifact.rag_manifest_json = rag_manifest_json
        artifact.artifact_version += 1
        await self.replace_document_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )
        document.status = status
        await self.session.flush()
        await self.session.refresh(document)
        return document
