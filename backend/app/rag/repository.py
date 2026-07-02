"""Persistence boundary for RAG manifests and document chunks."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagEmbeddedChunk,
    RagEmbeddedIndexingDraft,
    rag_line_regions_to_payload,
    rag_pdf_regions_to_payload,
)
from app.rag.chunk_contracts import (
    require_non_blank_search_text,
    validate_chunk_location_spans,
)
from app.rag.models import DocumentChunk


class RAGRepository:
    """Writes validated RAG indexing output to document artifacts and chunks."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_document_chunks(
        self,
        *,
        document_id: UUID,
        embedded_chunks: Sequence[RagEmbeddedChunk],
    ) -> None:
        """Replace all stored chunks for one document with one embedded draft set."""

        _validate_persistable_chunks(embedded_chunks)
        # Reindexing is document-scoped: stale chunks are deleted before the new
        # manifest-compatible set is inserted in the same session transaction.
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        for chunk in embedded_chunks:
            chunk_payload = chunk.model_dump(mode="json")
            chunk_text = chunk.text
            self.session.add(
                DocumentChunk(
                    document_id=document_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk_text,
                    search_text=chunk.search_text,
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
                    page_indices_json=chunk_payload["page_indices"],
                    pdf_regions_json=rag_pdf_regions_to_payload(chunk.pdf_regions),
                    line_regions_json=rag_line_regions_to_payload(chunk.line_regions),
                    statement_indices_json=chunk_payload["statement_indices"],
                    math_spans_json=chunk_payload["math_spans"],
                    is_oversized=chunk.oversized,
                    source_ocr_markdown_sha256=chunk.source_ocr_markdown_sha256,
                    source_ocr_blocks_sha256=chunk.source_ocr_blocks_sha256,
                    source_pdf_sha256=chunk.source_pdf_sha256,
                    chunker_version=chunk.chunker_version,
                    chunker_config_json=chunk_payload["chunker_config"],
                    embedding=list(chunk.embedding),
                )
            )
        await self.session.flush()

    async def store_rag_result(
        self,
        *,
        document_id: UUID,
        result: RagEmbeddedIndexingDraft,
    ) -> DocumentArtifact:
        """Persist a complete embedded RAG result and its artifact manifest."""

        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )

        result = RagEmbeddedIndexingDraft.model_validate(result.model_dump(mode="json"))
        _validate_persistable_chunks(result.chunks)
        artifact = await DocumentArtifactRepository(
            self.session
        ).get_required_ocr_source_artifact(document_id)
        artifact.rag_manifest_json = result.model_dump(mode="json")["rag_manifest"]
        await self.replace_document_chunks(
            document_id=document_id,
            embedded_chunks=result.chunks,
        )
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact


def _validate_persistable_chunks(embedded_chunks: Sequence[RagEmbeddedChunk]) -> None:
    for chunk in embedded_chunks:
        require_non_blank_search_text(
            chunk.search_text,
            chunk_id=chunk.chunk_id,
            owner="RagEmbeddedChunk",
        )
        validate_chunk_location_spans(
            chunk_id=chunk.chunk_id,
            owner="RagEmbeddedChunk",
            markdown_start_offset=chunk.markdown_start_offset,
            markdown_end_offset=chunk.markdown_end_offset,
            markdown_start_line=chunk.markdown_start_line,
            markdown_end_line=chunk.markdown_end_line,
            page_start_index=chunk.page_start_index,
            page_end_index=chunk.page_end_index,
        )
