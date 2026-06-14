from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.artifact_repository import DocumentArtifactRepository
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagChunkDraft,
    RagIndexingDraft,
    rag_line_regions_to_payload,
    rag_pdf_regions_to_payload,
)
from app.rag.models import DocumentChunk
from doc_processing.retrieval.search_normalization import normalize_search_text


class RAGRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_document_chunks(
        self,
        *,
        document_id: UUID,
        chunks: Sequence[RagChunkDraft],
        embeddings: Sequence[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match.")

        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        for chunk, embedding in zip(chunks, embeddings):
            chunk_text = chunk.text
            self.session.add(
                DocumentChunk(
                    document_id=document_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk_text,
                    search_text=chunk.search_text or normalize_search_text(chunk_text),
                    source_offsets=(
                        chunk.source_offsets.model_dump(mode="json")
                        if chunk.source_offsets is not None
                        else None
                    ),
                    markdown_start_offset=chunk.markdown_start_offset,
                    markdown_end_offset=chunk.markdown_end_offset,
                    markdown_start_line=chunk.markdown_start_line,
                    markdown_end_line=chunk.markdown_end_line,
                    page_start_index=chunk.page_start_index,
                    page_end_index=chunk.page_end_index,
                    page_indices_json=chunk.page_indices,
                    pdf_regions_json=rag_pdf_regions_to_payload(chunk.pdf_regions),
                    line_regions_json=rag_line_regions_to_payload(chunk.line_regions),
                    statement_indices_json=chunk.statement_indices,
                    math_spans_json=chunk.math_spans,
                    is_oversized=chunk.oversized,
                    source_ocr_markdown_sha256=chunk.source_ocr_markdown_sha256,
                    source_ocr_blocks_sha256=chunk.source_ocr_blocks_sha256,
                    source_pdf_sha256=chunk.source_pdf_sha256,
                    chunker_version=chunk.chunker_version,
                    chunker_config_json=chunk.chunker_config,
                    embedding=embedding,
                )
            )
        await self.session.flush()

    async def store_rag_result(
        self,
        *,
        document_id: UUID,
        result: RagIndexingDraft,
        embeddings: Sequence[list[float]],
    ) -> DocumentArtifact:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )

        payload = result.to_persistence_payload()
        artifact = await DocumentArtifactRepository(self.session).get_artifact(
            document_id
        )
        if artifact is None:
            raise ValueError(
                f"Document {document_id} does not have an OCR artifact available."
            )
        artifact.rag_manifest_json = payload.rag_manifest
        await self.replace_document_chunks(
            document_id=document_id,
            chunks=payload.chunks,
            embeddings=embeddings,
        )
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact
