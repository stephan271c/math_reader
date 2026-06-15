from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
from uuid import UUID

import numpy as np
from sqlalchemy import Integer, cast, false, func, literal_column, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.embeddings import embed_query
from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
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


@dataclass(slots=True)
class RetrievalResult:
    document_id: UUID
    chunk_id: str
    score: float
    text: str
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_indices: list[int]
    pdf_regions: list[AppPdfRegion]
    line_regions: list[AppLineRegion]
    statement_indices: list[int]
    math_spans: list[str]


class RAGChunkContractError(ValueError):
    """Raised when persisted chunk data violates the retrieval contract."""


class RetrievalService:
    """Hybrid retrieval backed by pgvector and PostgreSQL full-text search."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self._is_pg = "postgresql" in str(session.bind.url) if session.bind else False

    async def retrieve(
        self,
        *,
        query: str,
        project_id: UUID,
        document_id: UUID | None = None,
        limit: int = 5,
    ) -> list[RetrievalResult]:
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
    ) -> list[RetrievalResult]:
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
            .where(
                ProjectDocument.project_id == project_id,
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
                .where(
                    ProjectDocument.project_id == project_id,
                    DocumentChunk.embedding.is_not(None),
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
            _retrieval_result_from_chunk(chunk, score=float(score))
            for chunk, score in rows
        ]

    async def _retrieve_fallback(
        self,
        query: str,
        query_vec: list[float],
        project_id: UUID,
        document_id: UUID | None,
        limit: int,
    ) -> list[RetrievalResult]:
        stmt = (
            select(DocumentChunk)
            .join(
                ProjectDocument,
                ProjectDocument.document_id == DocumentChunk.document_id,
            )
            .where(
                ProjectDocument.project_id == project_id,
                DocumentChunk.embedding.is_not(None),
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
        chunk_search_text = {chunk.id: _required_search_text(chunk) for chunk in chunks}
        keyword_ranked = [
            (score, chunk)
            for chunk in chunks
            if (
                score := _keyword_overlap_score(
                    query_tokens,
                    chunk_search_text[chunk.id],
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
            _retrieval_result_from_chunk(chunk, score=score)
            for score, _semantic_rank, _keyword_rank, chunk in fused_ranked[:limit]
        ]

    async def _configure_hnsw_search(self) -> None:
        settings = get_settings()
        ef_search = settings.rag_hnsw_ef_search
        if ef_search <= 0:
            raise ValueError("rag_hnsw_ef_search must be greater than zero.")
        await self.session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))

        iterative_scan = _normalize_hnsw_iterative_scan(
            settings.rag_hnsw_iterative_scan
        )
        if iterative_scan is not None:
            await self.session.execute(
                text(f"SET LOCAL hnsw.iterative_scan = {iterative_scan}")
            )


def _normalize_hnsw_iterative_scan(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "none", "off", "disabled", "false"}:
        return None
    if normalized not in {"strict_order", "relaxed_order"}:
        raise ValueError(
            "rag_hnsw_iterative_scan must be strict_order, relaxed_order, or disabled."
        )
    return normalized


def _rrf_candidate_limit(limit: int) -> int:
    return max(limit, 1) * RRF_CANDIDATE_MULTIPLIER + RRF_MIN_CANDIDATES


def _rrf_score(semantic_rank: int | None, keyword_rank: int | None) -> float:
    score = 0.0
    if semantic_rank is not None:
        score += 1.0 / (RRF_K + semantic_rank)
    if keyword_rank is not None:
        score += 1.0 / (RRF_K + keyword_rank)
    return score


def _required_search_text(chunk: DocumentChunk) -> str:
    if not chunk.search_text:
        raise RAGChunkContractError(
            "DocumentChunk search_text must be a non-empty persisted value "
            f"for chunk_id={chunk.chunk_id!r}."
        )
    return chunk.search_text


def _nullable_list(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[object]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise RAGChunkContractError(
            f"DocumentChunk {field_name} must be a list or None for "
            f"chunk_id={chunk.chunk_id!r}; got {type(value).__name__}."
        )
    return value


def _list_of_ints(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[int]:
    items = _nullable_list(value, field_name=field_name, chunk=chunk)
    result: list[int] = []
    for index, item in enumerate(items):
        if not isinstance(item, int) or isinstance(item, bool):
            raise RAGChunkContractError(
                f"DocumentChunk {field_name}[{index}] must be a strict integer "
                f"for chunk_id={chunk.chunk_id!r}; got {type(item).__name__}."
            )
        result.append(item)
    return result


def _list_of_strings(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[str]:
    items = _nullable_list(value, field_name=field_name, chunk=chunk)
    result: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, str):
            raise RAGChunkContractError(
                f"DocumentChunk {field_name}[{index}] must be a string "
                f"for chunk_id={chunk.chunk_id!r}; got {type(item).__name__}."
            )
        result.append(item)
    return result


def _pdf_regions_for_chunk(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[AppPdfRegion]:
    try:
        return normalize_pdf_regions_for_app(
            value,  # type: ignore[arg-type]
            field_name=field_name,
        )
    except RegionGeometryContractError as exc:
        raise RAGChunkContractError(
            f"DocumentChunk {field_name} violates the region geometry contract "
            f"for chunk_id={chunk.chunk_id!r}: {exc}"
        ) from exc


def _line_regions_for_chunk(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[AppLineRegion]:
    try:
        return normalize_line_regions_for_app(
            value,  # type: ignore[arg-type]
            field_name=field_name,
        )
    except RegionGeometryContractError as exc:
        raise RAGChunkContractError(
            f"DocumentChunk {field_name} violates the region geometry contract "
            f"for chunk_id={chunk.chunk_id!r}: {exc}"
        ) from exc


def _retrieval_result_from_chunk(
    chunk: DocumentChunk,
    *,
    score: float,
) -> RetrievalResult:
    return RetrievalResult(
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        score=score,
        text=chunk.text,
        markdown_start_offset=chunk.markdown_start_offset,
        markdown_end_offset=chunk.markdown_end_offset,
        markdown_start_line=chunk.markdown_start_line,
        markdown_end_line=chunk.markdown_end_line,
        page_indices=_list_of_ints(
            chunk.page_indices_json,
            field_name="page_indices_json",
            chunk=chunk,
        ),
        pdf_regions=_pdf_regions_for_chunk(
            chunk.pdf_regions_json,
            field_name="pdf_regions_json",
            chunk=chunk,
        ),
        line_regions=_line_regions_for_chunk(
            chunk.line_regions_json,
            field_name="line_regions_json",
            chunk=chunk,
        ),
        statement_indices=_list_of_ints(
            chunk.statement_indices_json,
            field_name="statement_indices_json",
            chunk=chunk,
        ),
        math_spans=_list_of_strings(
            chunk.math_spans_json,
            field_name="math_spans_json",
            chunk=chunk,
        ),
    )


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
