"""Persistence boundary for RAG manifests and document chunks."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import JSON, and_, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedIndexingResult,
    RagIndexingResult,
    rag_line_regions_to_payload,
    rag_pdf_regions_to_payload,
    rag_source_offsets_to_payload,
)
from app.rag.models import DocumentChunk
from app.rag.ownership import RAGExecutionFence, RAGLeasePolicy, RAGWorkRepository


class RAGIndexingSourceStaleError(ValueError):
    """Raised when completed indexing output no longer matches current OCR."""


class RAGIndexingCheckpointMismatchError(RuntimeError):
    """Raised when stored chunks cannot be resumed as one deterministic plan."""


@dataclass(frozen=True, slots=True)
class RAGCheckpointProgress:
    """Authoritative embedded/total counts for one persisted chunk plan."""

    completed: int
    total: int


class RAGCheckpointProgressReader:
    """Read checkpoint progress without acquiring mutation policy."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def progress_by_document_ids(
        self,
        document_ids: list[UUID],
    ) -> dict[UUID, RAGCheckpointProgress]:
        """Count completed vectors directly from resumable checkpoint rows."""

        if not document_ids:
            return {}
        rows = (
            await self.session.execute(
                select(
                    DocumentChunk.document_id,
                    func.count(DocumentChunk.id),
                    func.count(DocumentChunk.embedding),
                )
                .where(DocumentChunk.document_id.in_(document_ids))
                .group_by(DocumentChunk.document_id)
            )
        ).all()
        progress = {
            document_id: RAGCheckpointProgress(completed=0, total=0)
            for document_id in document_ids
        }
        progress.update(
            {
                document_id: RAGCheckpointProgress(
                    completed=int(completed),
                    total=int(total),
                )
                for document_id, total, completed in rows
            }
        )
        return progress


class RAGCheckpointRepository:
    """Persist checkpoint vectors under fenced RAG ownership."""

    def __init__(
        self,
        session: AsyncSession,
        lease_policy: RAGLeasePolicy,
    ) -> None:
        self.session = session
        self.lease_policy = lease_policy

    async def load_or_create_chunk_embeddings(
        self,
        *,
        result: RagIndexingResult,
        fence: RAGExecutionFence,
    ) -> dict[str, list[float] | None]:
        """Return resumable embeddings, creating null checkpoint rows if needed."""

        await RAGWorkRepository(
            self.session,
            self.lease_policy,
        ).heartbeat(fence=fence)
        rows = (
            await self.session.execute(
                select(DocumentChunk.chunk_id, DocumentChunk.embedding).where(
                    DocumentChunk.document_id == fence.document_id
                )
            )
        ).all()
        if not rows:
            for chunk in result.chunks:
                self.session.add(
                    _document_chunk_from_draft(
                        document_id=fence.document_id,
                        chunk=chunk,
                        embedding=None,
                    )
                )
            await self.session.flush()
            return {chunk.chunk_id: None for chunk in result.chunks}

        embeddings = {
            chunk_id: _checkpoint_embedding_to_list(embedding)
            for chunk_id, embedding in rows
        }
        planned_chunk_ids = {chunk.chunk_id for chunk in result.chunks}
        if embeddings.keys() != planned_chunk_ids:
            raise RAGIndexingCheckpointMismatchError(
                f"Stored chunk IDs for document {fence.document_id} do not match "
                "the current indexing plan."
            )
        return embeddings

    async def store_chunk_embeddings(
        self,
        *,
        embeddings: dict[str, list[float]],
        fence: RAGExecutionFence,
    ) -> None:
        """Commit-ready update of one completed embedding batch."""

        await RAGWorkRepository(
            self.session,
            self.lease_policy,
        ).heartbeat(fence=fence)
        updated = 0
        for chunk_id, embedding in embeddings.items():
            result = await self.session.execute(
                update(DocumentChunk)
                .where(
                    DocumentChunk.document_id == fence.document_id,
                    DocumentChunk.chunk_id == chunk_id,
                )
                .values(embedding=embedding)
            )
            updated += dml_rowcount(result)
        if updated != len(embeddings):
            raise RAGIndexingCheckpointMismatchError(
                f"Embedding checkpoint rows for document {fence.document_id} changed "
                "during indexing."
            )


def _checkpoint_embedding_to_list(value: object | None) -> list[float] | None:
    """Hydrate a driver-owned vector representation as an ordinary list."""

    if value is None:
        return None
    if isinstance(value, list):
        return list(value)
    to_list = getattr(value, "tolist", None)
    if not callable(to_list):
        raise TypeError("Unsupported persisted embedding representation.")
    hydrated = to_list()
    if not isinstance(hydrated, list):
        raise TypeError("Unsupported persisted embedding representation.")
    return hydrated  # type: ignore[no-any-return]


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
                _document_chunk_from_draft(
                    document_id=result.document_id,
                    chunk=chunk,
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


def _document_chunk_from_draft(
    *,
    document_id: UUID,
    chunk: RagChunkDraft,
    embedding: list[float] | None,
) -> DocumentChunk:
    return DocumentChunk(
        document_id=document_id,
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
            list(chunk.page_indices) if chunk.page_indices is not None else None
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
        embedding=embedding,
    )
