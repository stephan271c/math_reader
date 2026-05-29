from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.artifact_repository import DocumentArtifactRepository
from app.documents.models import Document
from app.documents.enums import DocumentStatus
from app.rag.models import DocumentChunk
from app.region_geometry import (
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
)
from doc_processing.retrieval.search_normalization import normalize_search_text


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
            chunk_text = str(chunk["text"])
            self.session.add(
                DocumentChunk(
                    document_id=document_id,
                    chunk_id=str(chunk["chunk_id"]),
                    text=chunk_text,
                    search_text=str(
                        chunk.get("search_text") or normalize_search_text(chunk_text)
                    ),
                    source_offsets=chunk.get("source_offsets"),
                    markdown_start_offset=chunk.get("markdown_start_offset"),
                    markdown_end_offset=chunk.get("markdown_end_offset"),
                    markdown_start_line=chunk.get("markdown_start_line"),
                    markdown_end_line=chunk.get("markdown_end_line"),
                    page_start_index=chunk.get("page_start_index"),
                    page_end_index=chunk.get("page_end_index"),
                    page_indices_json=chunk.get("page_indices"),
                    pdf_regions_json=normalize_pdf_regions_for_app(
                        chunk.get("pdf_regions")
                    ),
                    line_regions_json=normalize_line_regions_for_app(
                        chunk.get("line_regions")
                    ),
                    statement_indices_json=chunk.get("statement_indices"),
                    math_spans_json=chunk.get("math_spans"),
                    is_oversized=bool(chunk.get("oversized", False)),
                    source_ocr_markdown_sha256=chunk.get("source_ocr_markdown_sha256"),
                    source_ocr_blocks_sha256=chunk.get("source_ocr_blocks_sha256"),
                    source_pdf_sha256=chunk.get("source_pdf_sha256"),
                    chunker_version=chunk.get("chunker_version"),
                    chunker_config_json=chunk.get("chunker_config"),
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

        artifact = await DocumentArtifactRepository(
            self.session
        ).get_or_create_artifact(document_id)
        artifact.rag_manifest_json = rag_manifest_json
        await self.replace_document_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )
        document.status = status
        document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document
