"""Retrieve persisted RAG chunks across the PostgreSQL/pgvector boundary.

Production retrieval uses pgvector semantic search, PostgreSQL full-text search,
and reciprocal rank fusion. The in-process fallback is explicit test-only
behavior and must not silently replace the database-backed path.
"""

from __future__ import annotations

import asyncio
import re
from uuid import UUID

import numpy as np
from sqlalchemy import Integer, cast, false, func, literal_column, select, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import UnboundExecutionError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from app.core.config import get_settings
from app.documents.models import DocumentArtifact
from app.projects.models import ProjectDocument
from app.rag import retrieval_results
from app.rag.embeddings import embed_query
from app.rag.models import DocumentChunk
from app.rag.retrieval_config import normalize_hnsw_iterative_scan
from app.rag.retrieval_results import (
    retrieval_result_from_persisted_chunk,
)
from doc_processing.retrieval.search_normalization import (
    normalize_search_query,
    normalize_websearch_query,
)

RRF_K = 60
RRF_CANDIDATE_MULTIPLIER = 10
RRF_MIN_CANDIDATES = 50
TEXT_SEARCH_CONFIG = "simple"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class RetrievalDatabaseBoundaryError(RuntimeError):
    """Raised when retrieval cannot determine a supported database boundary."""


class RetrievalService:
    """Hybrid retrieval service with an explicit non-Postgres test fallback."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        allow_non_postgres_fallback: bool = False,
    ) -> None:
        if not isinstance(session, AsyncSession):
            raise TypeError(
                "RetrievalService requires sqlalchemy.ext.asyncio.AsyncSession; "
                f"got {type(session).__name__}."
            )
        self.session = session
        self._is_pg = _is_postgresql_session(session)
        self._allow_non_postgres_fallback = allow_non_postgres_fallback

    async def retrieve(
        self,
        *,
        query: str,
        project_id: UUID,
        document_id: UUID | None = None,
        limit: int = 5,
    ) -> list[retrieval_results.RetrievalResult]:
        """Return ranked chunk read models for a project-scoped user query."""

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("Retrieval limit must be a positive integer.")

        if not self._is_pg and not self._allow_non_postgres_fallback:
            raise RetrievalDatabaseBoundaryError(
                "RetrievalService requires PostgreSQL/pgvector unless "
                "non-Postgres fallback is explicitly enabled."
            )

        if not query.strip():
            return []

        query_vec = await asyncio.to_thread(embed_query, query)

        if self._is_pg:
            return await self._retrieve_pg(
                query, query_vec, project_id, document_id, limit
            )
        return await self._retrieve_fallback(
            query, query_vec, project_id, document_id, limit
        )

    async def _retrieve_pg(
        self,
        query: str,
        query_vec: list[float],
        project_id: UUID,
        document_id: UUID | None,
        limit: int,
    ) -> list[retrieval_results.RetrievalResult]:
        """Rank pgvector and full-text candidates with reciprocal rank fusion."""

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
            .join(
                DocumentArtifact,
                DocumentArtifact.document_id == DocumentChunk.document_id,
            )
            .where(
                ProjectDocument.project_id == project_id,
                DocumentChunk.embedding.is_not(None),
                *_current_source_predicates(),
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

        search_config = literal_column(f"'{TEXT_SEARCH_CONFIG}'")
        normalized_query = normalize_websearch_query(query)
        if normalized_query:
            search_vector = func.to_tsvector(search_config, DocumentChunk.search_text)
            search_query = func.websearch_to_tsquery(search_config, normalized_query)
            keyword_score = func.ts_rank_cd(search_vector, search_query)
            keyword_base = (
                select(
                    DocumentChunk.id.label("chunk_pk"),
                    func.row_number()
                    .over(order_by=(keyword_score.desc(), DocumentChunk.id.asc()))
                    .label("rank"),
                )
                .join(
                    ProjectDocument,
                    ProjectDocument.document_id == DocumentChunk.document_id,
                )
                .join(
                    DocumentArtifact,
                    DocumentArtifact.document_id == DocumentChunk.document_id,
                )
                .where(
                    ProjectDocument.project_id == project_id,
                    DocumentChunk.embedding.is_not(None),
                    *_current_source_predicates(),
                    DocumentChunk.search_text.is_not(None),
                    search_vector.op("@@")(search_query),
                )
            )
            if document_id is not None:
                keyword_base = keyword_base.where(
                    DocumentChunk.document_id == document_id
                )
            keyword_search = (
                keyword_base.order_by(keyword_score.desc(), DocumentChunk.id.asc())
                .limit(candidate_limit)
                .cte("keyword_search")
            )
        else:
            keyword_search = (
                select(
                    DocumentChunk.id.label("chunk_pk"),
                    cast(literal_column("NULL"), Integer).label("rank"),
                )
                .where(false())
                .cte("keyword_search")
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
        return [
            retrieval_result_from_persisted_chunk(chunk, score=float(score))
            for chunk, score in rows
        ]

    async def _retrieve_fallback(
        self,
        query: str,
        query_vec: list[float],
        project_id: UUID,
        document_id: UUID | None,
        limit: int,
    ) -> list[retrieval_results.RetrievalResult]:
        """Approximate hybrid ranking in memory for explicit non-Postgres tests."""

        stmt = (
            select(DocumentChunk)
            .join(
                ProjectDocument,
                ProjectDocument.document_id == DocumentChunk.document_id,
            )
            .join(
                DocumentArtifact,
                DocumentArtifact.document_id == DocumentChunk.document_id,
            )
            .where(
                ProjectDocument.project_id == project_id,
                DocumentChunk.embedding.is_not(None),
                *_current_source_predicates(),
            )
        )
        if document_id is not None:
            stmt = stmt.where(DocumentChunk.document_id == document_id)
        rows = await self.session.scalars(stmt)
        query_arr = np.asarray(query_vec, dtype=np.float32)
        chunks = list(rows)
        semantic_ranked: list[tuple[float, DocumentChunk]] = []
        for chunk in chunks:
            emb = np.asarray(chunk.embedding, dtype=np.float32)
            similarity = float(np.dot(query_arr, emb))
            semantic_ranked.append((similarity, chunk))
        semantic_ranked.sort(
            key=lambda pair: (-pair[0], str(pair[1].document_id), pair[1].chunk_id)
        )

        semantic_ranks = {
            chunk.id: rank
            for rank, (_score, chunk) in enumerate(semantic_ranked, start=1)
        }
        query_tokens = _token_counts(normalize_search_query(query))
        keyword_ranked = [
            (score, chunk)
            for chunk in chunks
            if (
                score := _keyword_overlap_score(
                    query_tokens,
                    chunk.search_text,
                )
            )
            > 0
        ]
        keyword_ranked.sort(
            key=lambda pair: (-pair[0], str(pair[1].document_id), pair[1].chunk_id)
        )
        keyword_ranks = {
            chunk.id: rank
            for rank, (_score, chunk) in enumerate(keyword_ranked, start=1)
        }

        fused_ranked = [
            (
                _rrf_score(semantic_ranks.get(chunk.id), keyword_ranks.get(chunk.id)),
                semantic_ranks.get(chunk.id),
                keyword_ranks.get(chunk.id),
                chunk,
            )
            for chunk in chunks
            if chunk.id in semantic_ranks or chunk.id in keyword_ranks
        ]
        fused_ranked.sort(
            key=lambda item: (
                -item[0],
                item[1] if item[1] is not None else len(chunks) + 1,
                item[2] if item[2] is not None else len(chunks) + 1,
                str(item[3].document_id),
                item[3].chunk_id,
            )
        )
        return [
            retrieval_result_from_persisted_chunk(chunk, score=score)
            for score, _semantic_rank, _keyword_rank, chunk in fused_ranked[:limit]
        ]

    async def _configure_hnsw_search(self) -> None:
        """Apply pgvector HNSW settings for the current transaction only."""

        settings = get_settings()
        ef_search = settings.rag_hnsw_ef_search
        if ef_search <= 0:
            raise ValueError("rag_hnsw_ef_search must be greater than zero.")
        await self.session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))

        iterative_scan = normalize_hnsw_iterative_scan(settings.rag_hnsw_iterative_scan)
        if iterative_scan is not None:
            await self.session.execute(
                text(f"SET LOCAL hnsw.iterative_scan = {iterative_scan}")
            )


def _rrf_candidate_limit(limit: int) -> int:
    return max(limit, 1) * RRF_CANDIDATE_MULTIPLIER + RRF_MIN_CANDIDATES


def _current_source_predicates() -> tuple[
    ColumnElement[bool],
    ColumnElement[bool],
    ColumnElement[bool],
]:
    return (
        DocumentChunk.source_ocr_markdown_sha256.is_not_distinct_from(
            DocumentArtifact.ocr_markdown_sha256
        ),
        DocumentChunk.source_ocr_blocks_sha256.is_not_distinct_from(
            DocumentArtifact.ocr_blocks_sha256
        ),
        DocumentChunk.source_pdf_sha256.is_not_distinct_from(
            DocumentArtifact.source_pdf_sha256
        ),
    )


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


def _rrf_score(semantic_rank: int | None, keyword_rank: int | None) -> float:
    score = 0.0
    if semantic_rank is not None:
        score += 1.0 / (RRF_K + semantic_rank)
    if keyword_rank is not None:
        score += 1.0 / (RRF_K + keyword_rank)
    return score


def _token_counts(text_value: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in _TOKEN_RE.findall(text_value.lower()):
        counts[token] = counts.get(token, 0) + 1
    return counts


def _keyword_overlap_score(query_tokens: dict[str, int], text_value: str) -> int:
    if not query_tokens:
        return 0
    chunk_tokens = _token_counts(text_value)
    return sum(
        min(query_count, chunk_tokens.get(token, 0))
        for token, query_count in query_tokens.items()
    )
