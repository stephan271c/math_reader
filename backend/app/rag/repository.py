"""Persistence boundary for RAG manifests and document chunks."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import JSON, and_, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.document_pipeline.state import DocumentPipelineDocumentMissing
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
    ) -> None:
        """Persist a complete embedded RAG result and its artifact manifest."""

        source_claimed = await self._claim_current_source_snapshot(
            result=result,
        )
        if not source_claimed:
            # Preserve the existing missing/incomplete-artifact errors when the
            # source row cannot be claimed. A complete artifact here means the
            # conditional claim lost ownership because its hashes changed.
            await self._raise_source_claim_failure(result.document_id)
        await self._replace_document_chunks(result=result)

    async def _claim_current_source_snapshot(
        self,
        *,
        result: RagEmbeddedIndexingResult,
    ) -> bool:
        """Atomically store the manifest on the matching OCR source row."""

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
                func.length(DocumentArtifact.source_pdf) > 0,
                _non_blank_ocr_markdown(),
                DocumentArtifact.ocr_blocks_json.is_not(None),
                DocumentArtifact.ocr_blocks_json != JSON.NULL,
                markdown_matches,
                blocks_match,
                pdf_matches,
            )
            .values(rag_manifest_json=result.to_manifest_metadata())
        )
        return dml_rowcount(claim) == 1

    async def _raise_source_claim_failure(self, document_id: UUID) -> None:
        document_exists = await self.session.scalar(
            select(Document.id).where(Document.id == document_id)
        )
        if document_exists is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )
        source = (
            await self.session.execute(
                select(
                    _non_blank_ocr_markdown().label("has_ocr_markdown"),
                    and_(
                        DocumentArtifact.ocr_blocks_json.is_not(None),
                        DocumentArtifact.ocr_blocks_json != JSON.NULL,
                    ).label("has_ocr_blocks"),
                    (func.length(DocumentArtifact.source_pdf) > 0).label(
                        "has_source_pdf"
                    ),
                ).where(DocumentArtifact.document_id == document_id)
            )
        ).one_or_none()
        if source is None or not source.has_ocr_markdown:
            raise ValueError(
                f"Document {document_id} does not have an OCR artifact available "
                "with OCR markdown."
            )
        if not source.has_ocr_blocks:
            raise ValueError(
                f"Document {document_id} does not have OCR blocks available."
            )
        if not source.has_source_pdf:
            raise ValueError(
                f"Document {document_id} does not have source PDF bytes available."
            )
        raise _source_stale_error(document_id)


def _non_blank_ocr_markdown():
    without_line_whitespace = func.replace(
        func.replace(
            func.replace(DocumentArtifact.ocr_markdown, "\n", ""),
            "\r",
            "",
        ),
        "\t",
        "",
    )
    return func.length(func.trim(without_line_whitespace)) > 0


def _source_stale_error(document_id: UUID) -> RAGIndexingSourceStaleError:
    return RAGIndexingSourceStaleError(
        f"RAG indexing output for document {document_id} does not match "
        "the current OCR source hashes."
    )
