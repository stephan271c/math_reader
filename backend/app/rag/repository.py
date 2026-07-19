"""Persistence boundary for RAG manifests and document chunks."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagEmbeddedIndexingResult,
    rag_line_regions_to_payload,
    rag_pdf_regions_to_payload,
    rag_source_offsets_to_payload,
)
from app.rag.models import DocumentChunk


class RAGIndexingSourceStaleError(ValueError):
    """Raised when completed indexing output no longer matches current OCR."""


class RAGRepository:
    """Writes validated RAG indexing output to document artifacts and chunks."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def _replace_document_chunks(
        self,
        *,
        result: RagEmbeddedIndexingResult,
    ) -> None:
        """Replace stored chunks with the children owned by one embedded result."""

        # Reindexing is document-scoped: stale chunks are deleted before the new
        # manifest-compatible set is inserted in the same session transaction.
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == result.document_id)
        )
        for chunk in result.chunks:
            self.session.add(
                DocumentChunk(
                    document_id=result.document_id,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    search_text=chunk.search_text,
                    source_offsets=(
                        rag_source_offsets_to_payload(chunk.source_offsets)
                        if chunk.source_offsets is not None
                        else None
                    ),
                    markdown_start_offset=chunk.markdown_start_offset,
                    markdown_end_offset=chunk.markdown_end_offset,
                    markdown_start_line=chunk.markdown_start_line,
                    markdown_end_line=chunk.markdown_end_line,
                    page_start_index=chunk.page_start_index,
                    page_end_index=chunk.page_end_index,
                    page_indices_json=(
                        list(chunk.page_indices)
                        if chunk.page_indices is not None
                        else None
                    ),
                    pdf_regions_json=rag_pdf_regions_to_payload(chunk.pdf_regions),
                    line_regions_json=rag_line_regions_to_payload(chunk.line_regions),
                    statement_indices_json=(
                        list(chunk.statement_indices)
                        if chunk.statement_indices is not None
                        else None
                    ),
                    math_spans_json=(
                        list(chunk.math_spans) if chunk.math_spans is not None else None
                    ),
                    is_oversized=chunk.oversized,
                    embedding=list(chunk.embedding),
                )
            )
        await self.session.flush()

    async def store_rag_result(
        self,
        *,
        result: RagEmbeddedIndexingResult,
    ) -> DocumentArtifact:
        """Persist a complete embedded RAG result and its artifact manifest."""

        source_claimed = await self._claim_current_source_snapshot(
            result=result,
        )
        if not source_claimed:
            # Preserve the existing missing/incomplete-artifact errors when the
            # source row cannot be claimed. A complete artifact here means the
            # conditional claim lost ownership because its hashes changed.
            document = await self.session.get(Document, result.document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {result.document_id} was not found."
                )
            await DocumentArtifactRepository(
                self.session
            ).get_required_ocr_source_artifact(result.document_id)
            raise _source_stale_error(result.document_id)

        document = await self.session.get(Document, result.document_id)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {result.document_id} was not found."
            )

        artifact = await DocumentArtifactRepository(
            self.session
        ).get_required_ocr_source_artifact(result.document_id)
        _require_current_source_snapshot(
            result=result,
            artifact=artifact,
            document_id=result.document_id,
        )
        artifact.rag_manifest_json = result.to_manifest_metadata()
        await self._replace_document_chunks(result=result)
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def _claim_current_source_snapshot(
        self,
        *,
        result: RagEmbeddedIndexingResult,
    ) -> bool:
        """Atomically claim a matching OCR source row for this transaction.

        The conditional update is intentionally a semantic no-op. PostgreSQL
        holds its row lock, and SQLite holds its writer lock, until the caller
        commits or rolls back the surrounding manifest/chunk/status transaction.
        """

        expected = result.source
        markdown_matches = (
            DocumentArtifact.ocr_markdown_sha256.is_(None)
            if expected.ocr_markdown_sha256 is None
            else DocumentArtifact.ocr_markdown_sha256 == expected.ocr_markdown_sha256
        )
        blocks_match = (
            DocumentArtifact.ocr_blocks_sha256.is_(None)
            if expected.ocr_blocks_sha256 is None
            else DocumentArtifact.ocr_blocks_sha256 == expected.ocr_blocks_sha256
        )
        pdf_matches = (
            DocumentArtifact.source_pdf_sha256.is_(None)
            if expected.source_pdf_sha256 is None
            else DocumentArtifact.source_pdf_sha256 == expected.source_pdf_sha256
        )
        claim = await self.session.execute(
            update(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == result.document_id,
                markdown_matches,
                blocks_match,
                pdf_matches,
            )
            .values(updated_at=DocumentArtifact.updated_at)
        )
        return dml_rowcount(claim) == 1


def _require_current_source_snapshot(
    *,
    result: RagEmbeddedIndexingResult,
    artifact: DocumentArtifact,
    document_id: UUID,
) -> None:
    expected = result.source
    expected_hashes = (
        expected.ocr_markdown_sha256,
        expected.ocr_blocks_sha256,
        expected.source_pdf_sha256,
    )
    current_hashes = (
        artifact.ocr_markdown_sha256,
        artifact.ocr_blocks_sha256,
        artifact.source_pdf_sha256,
    )
    if expected_hashes != current_hashes:
        raise _source_stale_error(document_id)


def _source_stale_error(document_id: UUID) -> RAGIndexingSourceStaleError:
    return RAGIndexingSourceStaleError(
        f"RAG indexing output for document {document_id} does not match "
        "the current OCR source hashes."
    )
