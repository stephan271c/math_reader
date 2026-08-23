"""Retrieve persisted RAG chunks across the PostgreSQL/pgvector boundary.

Production retrieval uses pgvector semantic search, pg_textsearch BM25, and
reciprocal rank fusion.
"""

from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy import (
    Integer,
    any_,
    bindparam,
    cast,
    false,
    func,
    literal_column,
    select,
    text,
)
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import UnboundExecutionError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.alignment.resolver import (
    MarkdownGeometrySpan,
    resolve_geometry_for_markdown_spans,
)
from app.documents.models import Document, DocumentArtifact
from app.projects.models import ProjectDocument
from app.rag import retrieval_results
from app.rag.embeddings import EmbeddingRuntime
from app.rag.models import (
    DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME,
    DocumentChunk,
)
from app.rag.retrieval_config import normalize_hnsw_iterative_scan
from app.rag.retrieval_results import (
    retrieval_result_from_persisted_chunk,
)
from doc_processing.retrieval.search_normalization import normalize_bm25_query
from doc_processing.text_spans import half_open_span_line_numbers, line_start_offsets

RRF_K = 60
RRF_CANDIDATE_MULTIPLIER = 10
RRF_MIN_CANDIDATES = 50
MAX_RETRIEVAL_LIMIT = 20


async def resolve_current_retrieval_geometry(
    results: list[retrieval_results.RetrievalResult],
    *,
    session: AsyncSession,
) -> None:
    """Batch current alignment geometry onto response-only retrieval hits."""

    positions_by_document: dict[UUID, list[int]] = {}
    for position, result in enumerate(results):
        result.page_indices = []
        result.pdf_regions = []
        result.line_regions = []
        result.markdown_start_line = None
        result.markdown_end_line = None
        if result.markdown_start_offset is None or result.markdown_end_offset is None:
            continue
        positions_by_document.setdefault(result.document_id, []).append(position)
    for document_id, positions in positions_by_document.items():
        markdown = await session.scalar(
            select(DocumentArtifact.ocr_markdown).where(
                DocumentArtifact.document_id == document_id
            )
        )
        if not isinstance(markdown, str):
            raise ValueError(
                f"Document {document_id} does not have current OCR Markdown."
            )
        line_starts = line_start_offsets(markdown)
        spans: list[MarkdownGeometrySpan] = []
        for position in positions:
            start = results[position].markdown_start_offset
            end = results[position].markdown_end_offset
            assert start is not None and end is not None
            spans.append(MarkdownGeometrySpan(start, end))
        geometry = await resolve_geometry_for_markdown_spans(
            document_id,
            spans,
            session=session,
        )
        for position, resolved in zip(positions, geometry, strict=True):
            result = results[position]
            (
                result.markdown_start_line,
                result.markdown_end_line,
            ) = half_open_span_line_numbers(
                line_starts,
                start=resolved.span.start,
                end=resolved.span.end,
            )
            result.pdf_regions = list(resolved.pdf_regions)
            result.line_regions = list(resolved.line_regions)
            result.page_indices = sorted(
                {
                    region.page_index
                    for region in (*resolved.pdf_regions, *resolved.line_regions)
                }
            )


def _build_keyword_search(
    *,
    normalized_query: str,
    project_id: UUID,
    document_id: UUID | None,
    candidate_limit: int,
):
    if not normalized_query:
        return (
            select(
                DocumentChunk.id.label("chunk_pk"),
                cast(literal_column("NULL"), Integer).label("rank"),
            )
            .where(false())
            .cte("keyword_search")
        )

    bm25_query = func.to_bm25query(
        bindparam("normalized_query", normalized_query),
        literal_column(f"'{DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME}'"),
    )
    keyword_score = DocumentChunk.search_text.op("<@>")(bm25_query)
    authorized_document_ids = (
        select(ProjectDocument.document_id)
        .join(Document, Document.id == ProjectDocument.document_id)
        .where(
            ProjectDocument.project_id == project_id,
            Document.status == DocumentStatus.indexed,
        )
        .scalar_subquery()
    )
    keyword_candidate_base = select(
        DocumentChunk.id.label("chunk_pk"),
        keyword_score.label("score"),
    ).where(
        DocumentChunk.document_id == any_(func.array(authorized_document_ids)),
        DocumentChunk.embedding.is_not(None),
    )
    if document_id is not None:
        keyword_candidate_base = keyword_candidate_base.where(
            DocumentChunk.document_id == document_id
        )
    # pg_textsearch top-k retrieval is driven by an ascending score order.
    # Materializing the limited scan makes the subsequent signed-zero exclusion
    # operate only on those candidates instead of turning <@> into a broad score
    # predicate. The score-first inner order preserves the BM25 access path; the
    # UUID tie-break makes membership deterministic at the LIMIT cutoff.
    keyword_candidates = (
        keyword_candidate_base.order_by(keyword_score.asc(), DocumentChunk.id.asc())
        .limit(candidate_limit)
        .cte("keyword_candidates")
        .prefix_with("MATERIALIZED")
    )
    return (
        select(
            keyword_candidates.c.chunk_pk,
            func.row_number()
            .over(
                order_by=(
                    keyword_candidates.c.score.asc(),
                    keyword_candidates.c.chunk_pk.asc(),
                )
            )
            .label("rank"),
        )
        .where(keyword_candidates.c.score < literal_column("0.0"))
        .cte("keyword_search")
    )


class RetrievalDatabaseBoundaryError(RuntimeError):
    """Raised when retrieval cannot determine a supported database boundary."""


class RetrievalService:
    """Hybrid retrieval service backed by PostgreSQL and pgvector."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        settings: Settings,
        embedding_runtime: EmbeddingRuntime,
    ) -> None:
        if not isinstance(session, AsyncSession):
            raise TypeError(
                "RetrievalService requires sqlalchemy.ext.asyncio.AsyncSession; "
                f"got {type(session).__name__}."
            )
        self.session = session
        self.settings = settings
        self.embedding_runtime = embedding_runtime
        self._is_pg = _is_postgresql_session(session)

    async def retrieve(
        self,
        *,
        query: str,
        project_id: UUID,
        document_id: UUID | None = None,
        limit: int = 5,
    ) -> list[retrieval_results.RetrievalResult]:
        """Return ranked chunk read models for a project-scoped user query."""

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
            or limit > MAX_RETRIEVAL_LIMIT
        ):
            raise ValueError(
                f"Retrieval limit must be an integer from 1 to {MAX_RETRIEVAL_LIMIT}."
            )

        if not self._is_pg:
            raise RetrievalDatabaseBoundaryError(
                "RetrievalService requires PostgreSQL/pgvector."
            )

        if not query.strip():
            return []

        query_vec = await asyncio.to_thread(self.embedding_runtime.embed_query, query)

        return await self._retrieve_pg(query, query_vec, project_id, document_id, limit)

    async def _retrieve_pg(
        self,
        query: str,
        query_vec: list[float],
        project_id: UUID,
        document_id: UUID | None,
        limit: int,
    ) -> list[retrieval_results.RetrievalResult]:
        """Rank pgvector and BM25 candidates with reciprocal rank fusion."""

        await self._configure_hnsw_search()

        candidate_limit = _rrf_candidate_limit(limit)
        distance_col = DocumentChunk.embedding.max_inner_product(query_vec)
        semantic_base = (
            select(
                DocumentChunk.id.label("chunk_pk"),
                func.row_number()
                .over(order_by=(distance_col.asc(), DocumentChunk.id.asc()))
                .label("rank"),
            )
            .join(
                ProjectDocument,
                ProjectDocument.document_id == DocumentChunk.document_id,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                ProjectDocument.project_id == project_id,
                Document.status == DocumentStatus.indexed,
                DocumentChunk.embedding.is_not(None),
            )
        )
        if document_id is not None:
            semantic_base = semantic_base.where(
                DocumentChunk.document_id == document_id
            )
        semantic_search = (
            semantic_base.order_by(distance_col.asc(), DocumentChunk.id.asc())
            .limit(candidate_limit)
            .cte("semantic_search")
        )

        keyword_search = _build_keyword_search(
            normalized_query=normalize_bm25_query(query),
            project_id=project_id,
            document_id=document_id,
            candidate_limit=candidate_limit,
        )

        chunk_pk = func.coalesce(
            semantic_search.c.chunk_pk, keyword_search.c.chunk_pk
        ).label("chunk_pk")
        semantic_rank = semantic_search.c.rank.label("semantic_rank")
        keyword_rank = keyword_search.c.rank.label("keyword_rank")
        # RRF combines the independent semantic and keyword ranks without letting
        # either raw score scale dominate the other retrieval channel.
        score = (
            func.coalesce(1.0 / (RRF_K + semantic_search.c.rank), 0.0)
            + func.coalesce(1.0 / (RRF_K + keyword_search.c.rank), 0.0)
        ).label("score")
        fused_search = (
            select(chunk_pk, semantic_rank, keyword_rank, score)
            .select_from(
                semantic_search.join(
                    keyword_search,
                    semantic_search.c.chunk_pk == keyword_search.c.chunk_pk,
                    full=True,
                )
            )
            .cte("fused_search")
        )

        stmt = (
            select(DocumentChunk, fused_search.c.score)
            .join(fused_search, fused_search.c.chunk_pk == DocumentChunk.id)
            .order_by(
                fused_search.c.score.desc(),
                fused_search.c.semantic_rank.asc().nulls_last(),
                fused_search.c.keyword_rank.asc().nulls_last(),
                DocumentChunk.document_id.asc(),
                DocumentChunk.chunk_id.asc(),
            )
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).all()
        results = [
            retrieval_result_from_persisted_chunk(chunk, score=float(score))
            for chunk, score in rows
        ]
        await resolve_current_retrieval_geometry(results, session=self.session)
        return results

    async def _configure_hnsw_search(self) -> None:
        """Apply pgvector HNSW settings for the current transaction only."""

        ef_search = self.settings.rag_hnsw_ef_search
        if ef_search <= 0:
            raise ValueError("rag_hnsw_ef_search must be greater than zero.")
        await self.session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))

        iterative_scan = normalize_hnsw_iterative_scan(
            self.settings.rag_hnsw_iterative_scan
        )
        if iterative_scan is not None:
            await self.session.execute(
                text(f"SET LOCAL hnsw.iterative_scan = {iterative_scan}")
            )


def _rrf_candidate_limit(limit: int) -> int:
    return max(limit, 1) * RRF_CANDIDATE_MULTIPLIER + RRF_MIN_CANDIDATES


def _is_postgresql_session(session: AsyncSession) -> bool:
    try:
        bind = session.get_bind()
    except UnboundExecutionError as exc:
        raise RetrievalDatabaseBoundaryError(
            "RetrievalService requires an AsyncSession with a bound Engine "
            "or Connection."
        ) from exc

    if not isinstance(bind, Engine | Connection):
        raise RetrievalDatabaseBoundaryError(
            "RetrievalService expected AsyncSession.get_bind() to return "
            f"a SQLAlchemy Engine or Connection; got {type(bind).__name__}."
        )

    dialect_name = bind.dialect.name
    if not dialect_name:
        raise RetrievalDatabaseBoundaryError(
            "RetrievalService could not determine the SQLAlchemy dialect name "
            "from the session bind."
        )
    return dialect_name == "postgresql"
