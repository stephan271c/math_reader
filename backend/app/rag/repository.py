"""Persistence boundary for RAG manifests and document chunks."""

from __future__ import annotations

import math
from uuid import UUID

from sqlalchemy import JSON, and_, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    embedding_progress,
)
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedIndexingResult,
    RagIndexingResult,
    rag_line_regions_to_payload,
    rag_pdf_regions_to_payload,
    rag_source_offsets_to_payload,
    rag_statement_part_memberships_to_payload,
)
from app.rag.models import DocumentChunk
from app.rag.ownership import RAGExecutionFence, RAGWorkRepository


class RAGIndexingSourceStaleError(ValueError):
    """Raised when completed indexing output no longer matches the OCR revision."""


class RAGIndexingCheckpointMismatchError(RuntimeError):
    """Raised when stored chunks cannot be resumed as one deterministic plan."""


class RAGCheckpointRepository:
    """Persist checkpoint vectors under fenced RAG ownership."""

    def __init__(
        self,
        session: AsyncSession,
    ) -> None:
        self.session = session

    async def load_or_create_chunk_embeddings(
        self,
        *,
        result: RagIndexingResult,
        fence: RAGExecutionFence,
    ) -> dict[str, list[float] | None]:
        """Return resumable embeddings, creating null checkpoint rows if needed."""

        document = await RAGWorkRepository(self.session).lock_active(fence=fence)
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
            embeddings: dict[str, list[float] | None] = {
                chunk.chunk_id: None for chunk in result.chunks
            }
            document.processing_progress_json = embedding_progress(
                completed=0,
                total=len(result.chunks),
            ).model_dump(mode="json")
            await self.session.flush()
            return embeddings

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
        completed: int,
        total: int,
        expected_dimensions: int,
    ) -> None:
        """Validate and save one vector batch and its X/Y progress together."""

        _validate_embedding_batch(
            embeddings,
            expected_dimensions=expected_dimensions,
        )
        if not 0 <= completed <= total:
            raise ValueError(
                "RAG checkpoint progress must satisfy 0 <= completed <= total."
            )
        document = await RAGWorkRepository(self.session).lock_active(fence=fence)
        updated = 0
        for chunk_id, embedding in embeddings.items():
            result = await self.session.execute(
                update(DocumentChunk)
                .where(
                    DocumentChunk.document_id == fence.document_id,
                    DocumentChunk.chunk_id == chunk_id,
                    DocumentChunk.embedding.is_(None),
                )
                .values(embedding=embedding)
            )
            updated += dml_rowcount(result)
        if updated != len(embeddings):
            # A broker redelivery may briefly overlap the original execution.
            # Treat vectors already committed by that same fenced run as a
            # completed checkpoint instead of failing the shared resumable run.
            stored_chunk_ids = set(
                await self.session.scalars(
                    select(DocumentChunk.chunk_id).where(
                        DocumentChunk.document_id == fence.document_id,
                        DocumentChunk.chunk_id.in_(tuple(embeddings)),
                        DocumentChunk.embedding.is_not(None),
                    )
                )
            )
            if stored_chunk_ids != set(embeddings):
                raise RAGIndexingCheckpointMismatchError(
                    f"Embedding checkpoint rows for document {fence.document_id} "
                    "changed during indexing."
                )
        durable_completed = await self.session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(
                DocumentChunk.document_id == fence.document_id,
                DocumentChunk.embedding.is_not(None),
            )
        )
        if durable_completed is None or not completed <= durable_completed <= total:
            raise RAGIndexingCheckpointMismatchError(
                f"Embedding checkpoint count for document {fence.document_id} "
                "does not match the current indexing plan."
            )
        document.processing_progress_json = embedding_progress(
            completed=durable_completed,
            total=total,
        ).model_dump(mode="json")
        await self.session.flush()


def _validate_embedding_batch(
    embeddings: dict[str, list[float]],
    *,
    expected_dimensions: int,
) -> None:
    if not embeddings:
        raise ValueError("RAG embedding checkpoint batch must not be empty.")
    for chunk_id, embedding in embeddings.items():
        if len(embedding) != expected_dimensions:
            raise ValueError(
                f"Embedding for chunk {chunk_id!r} has {len(embedding)} dimensions; "
                f"expected {expected_dimensions}."
            )
        if not all(math.isfinite(value) for value in embedding):
            raise ValueError(
                f"Embedding for chunk {chunk_id!r} contains non-finite values."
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

    async def _validate_document_chunks(
        self,
        *,
        result: RagEmbeddedIndexingResult,
    ) -> None:
        """Require final publication to match every durable checkpoint field."""

        rows = list(
            await self.session.scalars(
                select(DocumentChunk).where(
                    DocumentChunk.document_id == result.document_id
                )
            )
        )
        persisted = {row.chunk_id: row for row in rows}
        expected = {chunk.chunk_id: chunk for chunk in result.chunks}
        if persisted.keys() != expected.keys() or any(
            not _checkpoint_row_matches_chunk(persisted[chunk_id], chunk)
            for chunk_id, chunk in expected.items()
        ):
            raise RAGIndexingCheckpointMismatchError(
                f"Completed checkpoint rows for document {result.document_id} do not "
                "match the final indexing result."
            )

    async def store_rag_result(
        self,
        *,
        result: RagEmbeddedIndexingResult,
    ) -> None:
        """Persist a complete embedded RAG result and its artifact manifest."""

        await self._validate_document_chunks(result=result)
        source_claimed = await self._store_manifest_for_current_ocr_revision(
            result=result,
        )
        if not source_claimed:
            # Preserve the existing missing/incomplete-artifact errors when the
            # source row cannot be claimed. A complete artifact here means the
            # conditional write lost ownership because its OCR revision changed.
            await self._raise_source_claim_failure(result.document_id)

    async def _store_manifest_for_current_ocr_revision(
        self,
        *,
        result: RagEmbeddedIndexingResult,
    ) -> bool:
        """Atomically store the manifest on the matching OCR revision."""

        claim = await self.session.execute(
            update(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == result.document_id,
                func.length(DocumentArtifact.source_pdf) > 0,
                _non_blank_ocr_markdown(),
                DocumentArtifact.ocr_blocks_json.is_not(None),
                DocumentArtifact.ocr_blocks_json != JSON.NULL,
                DocumentArtifact.ocr_revision == result.ocr_revision,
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
        "the current OCR revision."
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
        statement_part_memberships_json=(
            rag_statement_part_memberships_to_payload(chunk.statement_part_memberships)
            if chunk.statement_part_memberships is not None
            else None
        ),
        math_spans_json=(
            list(chunk.math_spans) if chunk.math_spans is not None else None
        ),
        is_oversized=chunk.oversized,
        embedding=embedding,
    )


def _checkpoint_row_matches_chunk(
    row: DocumentChunk,
    chunk: RagChunkDraft,
) -> bool:
    """Compare one canonical checkpoint row with the final immutable chunk."""

    expected_source_offsets = (
        rag_source_offsets_to_payload(chunk.source_offsets)
        if chunk.source_offsets is not None
        else None
    )
    expected_embedding = getattr(chunk, "embedding", None)
    return (
        row.text == chunk.text
        and row.search_text == chunk.search_text
        and row.source_offsets == expected_source_offsets
        and row.markdown_start_offset == chunk.markdown_start_offset
        and row.markdown_end_offset == chunk.markdown_end_offset
        and row.markdown_start_line == chunk.markdown_start_line
        and row.markdown_end_line == chunk.markdown_end_line
        and row.page_start_index == chunk.page_start_index
        and row.page_end_index == chunk.page_end_index
        and row.page_indices_json
        == (list(chunk.page_indices) if chunk.page_indices is not None else None)
        and row.pdf_regions_json == rag_pdf_regions_to_payload(chunk.pdf_regions)
        and row.line_regions_json == rag_line_regions_to_payload(chunk.line_regions)
        and row.statement_indices_json
        == (
            list(chunk.statement_indices)
            if chunk.statement_indices is not None
            else None
        )
        and row.statement_part_memberships_json
        == (
            rag_statement_part_memberships_to_payload(chunk.statement_part_memberships)
            if chunk.statement_part_memberships is not None
            else None
        )
        and row.math_spans_json
        == (list(chunk.math_spans) if chunk.math_spans is not None else None)
        and row.is_oversized is chunk.oversized
        and expected_embedding is not None
        and _checkpoint_embedding_matches(row.embedding, expected_embedding)
    )


def _checkpoint_embedding_matches(
    stored: object | None,
    expected: object,
) -> bool:
    stored_values = _checkpoint_embedding_to_list(stored)
    if stored_values is None or not isinstance(expected, (list, tuple)):
        return False
    return len(stored_values) == len(expected) and all(
        math.isclose(stored_value, float(expected_value), rel_tol=1e-6, abs_tol=1e-7)
        for stored_value, expected_value in zip(stored_values, expected, strict=True)
    )
