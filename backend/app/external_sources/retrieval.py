"""Exact-first, per-source PostgreSQL hybrid external-source retrieval."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import (
    Integer,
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
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.models import (
    EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME,
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
    normalize_external_sources,
)
from app.external_sources.contracts import ExternalSourceReference
from app.external_sources.repository import normalize_external_source_identity
from app.rag.embeddings import EmbeddingRuntime
from app.rag.retrieval import RRF_K, _rrf_candidate_limit
from app.rag.retrieval_config import normalize_hnsw_iterative_scan
from doc_processing.retrieval.search_normalization import normalize_bm25_query

MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE = 20
STACKS_TAG_URL = "https://stacks.math.columbia.edu/tag/"


class ExternalSourceMatchKind(StrEnum):
    EXACT_TAG = "exact_tag"
    EXACT_TITLE = "exact_title"
    BM25 = "bm25"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchResult:
    """Bounded citation-ready result with a rank meaningful only per source."""

    source: ExternalSource
    source_rank: int
    match_kind: ExternalSourceMatchKind
    source_key: str
    public_key: str
    section_tag: str | None
    title: str
    canonical_url: str
    chunk_key: str | None
    section_keys: tuple[str, ...]
    kind: str
    heading_path: tuple[str, ...]
    text: str
    canonical_text: str | None = None
    model_text: str | None = None
    references: tuple[ExternalSourceReference, ...] = ()

    def __post_init__(self) -> None:
        if self.model_text is None:
            object.__setattr__(self, "model_text", self.text)
        if self.canonical_text is None:
            object.__setattr__(self, "canonical_text", self.text)


class ExternalSourceRetrievalDatabaseBoundaryError(RuntimeError):
    """Raised when external-source retrieval is attempted without PostgreSQL."""


class ExternalSourceRetrievalService:
    """Search each selected corpus independently, exact matches before RRF."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        settings: Settings | None = None,
        embedding_runtime: EmbeddingRuntime | None = None,
    ) -> None:
        if not isinstance(session, AsyncSession):
            raise TypeError("ExternalSourceRetrievalService requires an AsyncSession.")
        if (settings is None) != (embedding_runtime is None):
            raise ValueError(
                "External-source hybrid retrieval requires both settings and an "
                "embedding runtime."
            )
        self.session = session
        self.settings = settings
        self.embedding_runtime = embedding_runtime
        if not _is_postgresql_session(session):
            raise ExternalSourceRetrievalDatabaseBoundaryError(
                "External-source retrieval requires PostgreSQL with pg_textsearch."
            )

    async def search(
        self,
        query: str,
        *,
        sources: tuple[ExternalSource | str, ...] | None = None,
        limit_per_source: int = 5,
    ) -> list[ExternalSourceSearchResult]:
        """Return source-labelled results without combining raw source scores."""

        if (
            not isinstance(limit_per_source, int)
            or isinstance(limit_per_source, bool)
            or not 1 <= limit_per_source <= MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE
        ):
            raise ValueError(
                "External-source limit_per_source must be an integer from 1 to "
                f"{MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE}."
            )
        if not query.strip():
            return []

        query_vec: list[float] | None = None
        embedding_runtime = getattr(self, "embedding_runtime", None)
        if embedding_runtime is not None:
            embedded_query: list[float] = await asyncio.to_thread(
                embedding_runtime.embed_query, query
            )
            settings = getattr(self, "settings", None)
            assert settings is not None
            if len(embedded_query) != settings.pgvector_dimensions:
                raise ValueError(
                    "External-source query embedding dimension does not match "
                    f"pgvector_dimensions ({len(embedded_query)} != "
                    f"{settings.pgvector_dimensions})."
                )
            query_vec = embedded_query

        results: list[ExternalSourceSearchResult] = []
        for source in normalize_external_sources(sources):
            source_results = await self._search_source(
                query=query,
                query_vec=query_vec,
                source=source,
                limit=limit_per_source,
            )
            results.extend(
                ExternalSourceSearchResult(
                    source=result.source,
                    source_rank=rank,
                    match_kind=result.match_kind,
                    source_key=result.source_key,
                    public_key=result.public_key,
                    section_tag=result.section_tag,
                    title=result.title,
                    canonical_url=result.canonical_url,
                    chunk_key=result.chunk_key,
                    section_keys=result.section_keys,
                    kind=result.kind,
                    heading_path=result.heading_path,
                    text=result.text,
                    canonical_text=result.canonical_text,
                    model_text=result.model_text,
                    references=result.references,
                )
                for rank, result in enumerate(source_results, start=1)
            )
        return results

    async def _search_source(
        self,
        *,
        query: str,
        query_vec: list[float] | None,
        source: ExternalSource,
        limit: int,
    ) -> list[ExternalSourceSearchResult]:
        exact: list[ExternalSourceSearchResult] = []
        if source is ExternalSource.STACKS:
            tagged = await self._exact_tag(query)
            if tagged is not None:
                exact.append(tagged)

        exact.extend(await self._exact_titles(query, source, limit - len(exact)))
        if len(exact) >= limit:
            return exact[:limit]

        remaining = limit - len(exact)
        excluded_document_keys = {result.source_key for result in exact}
        if query_vec is None:
            retrieved = await self._bm25(
                query=query,
                source=source,
                limit=remaining,
                excluded_document_keys=excluded_document_keys,
            )
        else:
            retrieved = await self._hybrid(
                query=query,
                query_vec=query_vec,
                source=source,
                limit=remaining,
                excluded_document_keys=excluded_document_keys,
            )
        return exact + retrieved

    async def _exact_tag(self, query: str) -> ExternalSourceSearchResult | None:
        tag = query.strip().upper()
        if len(tag) != 4 or not tag.isalnum():
            return None
        row = (
            await self.session.execute(
                select(ExternalSourceSection, ExternalSourceDocument)
                .join(ExternalSourceDocument)
                .where(
                    ExternalSourceSection.source == ExternalSource.STACKS.value,
                    ExternalSourceSection.tag == tag,
                )
                .options(selectinload(ExternalSourceDocument.chunks))
                .order_by(
                    ExternalSourceDocument.source_key, ExternalSourceSection.ordinal
                )
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        section, document = row
        chunk = next(
            (
                candidate
                for candidate in sorted(
                    document.chunks, key=lambda item: item.chunk_key
                )
                if section.section_key in candidate.represented_section_keys
            ),
            None,
        )
        return ExternalSourceSearchResult(
            source=ExternalSource.STACKS,
            source_rank=0,
            match_kind=ExternalSourceMatchKind.EXACT_TAG,
            source_key=document.source_key,
            public_key=tag,
            section_tag=tag,
            title=document.title,
            canonical_url=_stacks_tag_url(tag),
            chunk_key=chunk.chunk_key if chunk else None,
            section_keys=(
                tuple(chunk.represented_section_keys)
                if chunk
                else (section.section_key,)
            ),
            kind=chunk.kind if chunk else section.kind,
            heading_path=(
                tuple(chunk.heading_path) if chunk else tuple(section.heading_path)
            ),
            text=(chunk.model_text if chunk else section.content),
            canonical_text=(chunk.canonical_text if chunk else section.content),
            model_text=(chunk.model_text if chunk else section.content),
            references=_chunk_references(chunk) if chunk else (),
        )

    async def _exact_titles(
        self, query: str, source: ExternalSource, limit: int
    ) -> list[ExternalSourceSearchResult]:
        if limit <= 0:
            return []
        identity = normalize_external_source_identity(query)
        if not identity:
            return []
        documents = list(
            await self.session.scalars(
                select(ExternalSourceDocument)
                .where(
                    ExternalSourceDocument.source == source.value,
                    ExternalSourceDocument.normalized_title == identity,
                )
                .order_by(ExternalSourceDocument.source_key)
                .limit(limit)
            )
        )
        results: list[ExternalSourceSearchResult] = []
        for document in documents:
            chunk = await self.session.scalar(
                select(ExternalSourceSearchChunk)
                .where(ExternalSourceSearchChunk.document_id == document.id)
                .order_by(ExternalSourceSearchChunk.chunk_key)
                .limit(1)
            )
            results.append(
                ExternalSourceSearchResult(
                    source=source,
                    source_rank=0,
                    match_kind=ExternalSourceMatchKind.EXACT_TITLE,
                    source_key=document.source_key,
                    public_key=document.public_id,
                    section_tag=None,
                    title=document.title,
                    canonical_url=document.canonical_url,
                    chunk_key=chunk.chunk_key if chunk else None,
                    section_keys=(
                        tuple(chunk.represented_section_keys) if chunk else ()
                    ),
                    kind=chunk.kind if chunk else "document",
                    heading_path=tuple(chunk.heading_path) if chunk else (),
                    text=(
                        (chunk.model_text or chunk.canonical_text)
                        if chunk
                        else document.markdown
                    ),
                    canonical_text=(
                        chunk.canonical_text if chunk else document.markdown
                    ),
                    model_text=(
                        (chunk.model_text or chunk.canonical_text)
                        if chunk
                        else document.markdown
                    ),
                    references=_chunk_references(chunk) if chunk else (),
                )
            )
        return results

    async def _bm25(
        self,
        *,
        query: str,
        source: ExternalSource,
        limit: int,
        excluded_document_keys: set[str],
    ) -> list[ExternalSourceSearchResult]:
        normalized = normalize_bm25_query(query)
        if not normalized or limit <= 0:
            return []
        bm25_query = func.to_bm25query(
            bindparam("external_source_query", normalized),
            literal_column(f"'{EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME}'"),
        )
        score = ExternalSourceSearchChunk.search_text.op("<@>")(bm25_query)
        candidates = (
            select(
                ExternalSourceSearchChunk.id.label("chunk_id"),
                score.label("score"),
            )
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceSearchChunk.source == source.value,
                ExternalSourceDocument.source == source.value,
            )
        )
        if excluded_document_keys:
            candidates = candidates.where(
                ExternalSourceDocument.source_key.not_in(excluded_document_keys)
            )
        candidates = (
            candidates.order_by(
                score.asc(),
                ExternalSourceDocument.source_key.asc(),
                ExternalSourceSearchChunk.chunk_key.asc(),
            )
            .limit(_rrf_candidate_limit(limit))
            .cte("external_source_bm25_candidates")
            .prefix_with("MATERIALIZED")
        )
        rows = (
            await self.session.execute(
                select(ExternalSourceSearchChunk, ExternalSourceDocument)
                .join(candidates, candidates.c.chunk_id == ExternalSourceSearchChunk.id)
                .join(ExternalSourceDocument)
                .where(candidates.c.score < literal_column("0.0"))
                .options(selectinload(ExternalSourceDocument.sections))
                .order_by(
                    candidates.c.score,
                    ExternalSourceDocument.source_key,
                    ExternalSourceSearchChunk.chunk_key,
                )
                .limit(limit)
            )
        ).all()
        return [
            _project_bm25_result(source=source, chunk=chunk, document=document)
            for chunk, document in rows
        ]

    async def _hybrid(
        self,
        *,
        query: str,
        query_vec: list[float],
        source: ExternalSource,
        limit: int,
        excluded_document_keys: set[str],
    ) -> list[ExternalSourceSearchResult]:
        """Fuse independently source-filtered BM25 and vector candidate ranks."""

        if limit <= 0:
            return []
        assert self.settings is not None
        await self._configure_hnsw_search()

        candidate_limit = _rrf_candidate_limit(limit)
        semantic_distance = ExternalSourceSearchChunk.embedding.max_inner_product(
            query_vec
        )
        semantic_candidates = (
            select(
                ExternalSourceSearchChunk.id.label("chunk_id"),
                semantic_distance.label("distance"),
            )
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceSearchChunk.source == source.value,
                ExternalSourceDocument.source == source.value,
                ExternalSourceSearchChunk.embedding.is_not(None),
            )
        )
        if excluded_document_keys:
            semantic_candidates = semantic_candidates.where(
                ExternalSourceDocument.source_key.not_in(excluded_document_keys)
            )
        semantic_candidates = (
            semantic_candidates.order_by(
                semantic_distance.asc(),
                ExternalSourceSearchChunk.id.asc(),
            )
            .limit(candidate_limit)
            .cte("external_source_semantic_candidates")
            .prefix_with("MATERIALIZED")
        )
        semantic_search = select(
            semantic_candidates.c.chunk_id,
            func.row_number()
            .over(
                order_by=(
                    semantic_candidates.c.distance.asc(),
                    semantic_candidates.c.chunk_id.asc(),
                )
            )
            .label("rank"),
        ).cte("external_source_semantic_search")

        keyword_search = _build_keyword_search(
            normalized_query=normalize_bm25_query(query),
            source=source,
            candidate_limit=candidate_limit,
            excluded_document_keys=excluded_document_keys,
        )

        chunk_id = func.coalesce(
            semantic_search.c.chunk_id, keyword_search.c.chunk_id
        ).label("chunk_id")
        semantic_rank = semantic_search.c.rank.label("semantic_rank")
        keyword_rank = keyword_search.c.rank.label("keyword_rank")
        score = (
            func.coalesce(1.0 / (RRF_K + semantic_search.c.rank), 0.0)
            + func.coalesce(1.0 / (RRF_K + keyword_search.c.rank), 0.0)
        ).label("score")
        fused_search = (
            select(chunk_id, semantic_rank, keyword_rank, score)
            .select_from(
                semantic_search.join(
                    keyword_search,
                    semantic_search.c.chunk_id == keyword_search.c.chunk_id,
                    full=True,
                )
            )
            .cte("external_source_fused_search")
        )

        rows = (
            await self.session.execute(
                select(ExternalSourceSearchChunk, ExternalSourceDocument)
                .join(
                    fused_search,
                    fused_search.c.chunk_id == ExternalSourceSearchChunk.id,
                )
                .join(ExternalSourceDocument)
                .where(
                    ExternalSourceSearchChunk.source == source.value,
                    ExternalSourceDocument.source == source.value,
                )
                .options(selectinload(ExternalSourceDocument.sections))
                .order_by(
                    fused_search.c.score.desc(),
                    fused_search.c.semantic_rank.asc().nulls_last(),
                    fused_search.c.keyword_rank.asc().nulls_last(),
                    ExternalSourceDocument.source_key.asc(),
                    ExternalSourceSearchChunk.chunk_key.asc(),
                )
                .limit(limit)
            )
        ).all()
        return [
            _project_result(
                source=source,
                chunk=chunk,
                document=document,
                match_kind=ExternalSourceMatchKind.HYBRID,
            )
            for chunk, document in rows
        ]

    async def _configure_hnsw_search(self) -> None:
        assert self.settings is not None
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


def _build_keyword_search(
    *,
    normalized_query: str,
    source: ExternalSource,
    candidate_limit: int,
    excluded_document_keys: set[str],
):
    if not normalized_query:
        return (
            select(
                ExternalSourceSearchChunk.id.label("chunk_id"),
                cast(literal_column("NULL"), Integer).label("rank"),
            )
            .where(false())
            .cte("external_source_keyword_search")
        )

    bm25_query = func.to_bm25query(
        bindparam("external_source_query", normalized_query),
        literal_column(f"'{EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME}'"),
    )
    score = ExternalSourceSearchChunk.search_text.op("<@>")(bm25_query)
    candidates = (
        select(
            ExternalSourceSearchChunk.id.label("chunk_id"),
            score.label("score"),
        )
        .join(ExternalSourceDocument)
        .where(
            ExternalSourceSearchChunk.source == source.value,
            ExternalSourceDocument.source == source.value,
        )
    )
    if excluded_document_keys:
        candidates = candidates.where(
            ExternalSourceDocument.source_key.not_in(excluded_document_keys)
        )
    candidates = (
        candidates.order_by(
            score.asc(),
            ExternalSourceDocument.source_key.asc(),
            ExternalSourceSearchChunk.chunk_key.asc(),
        )
        .limit(candidate_limit)
        .cte("external_source_keyword_candidates")
        .prefix_with("MATERIALIZED")
    )
    return (
        select(
            candidates.c.chunk_id,
            func.row_number()
            .over(order_by=(candidates.c.score.asc(), candidates.c.chunk_id.asc()))
            .label("rank"),
        )
        .where(candidates.c.score < literal_column("0.0"))
        .cte("external_source_keyword_search")
    )


def _project_bm25_result(
    *,
    source: ExternalSource,
    chunk: ExternalSourceSearchChunk,
    document: ExternalSourceDocument,
) -> ExternalSourceSearchResult:
    return _project_result(
        source=source,
        chunk=chunk,
        document=document,
        match_kind=ExternalSourceMatchKind.BM25,
    )


def _project_result(
    *,
    source: ExternalSource,
    chunk: ExternalSourceSearchChunk,
    document: ExternalSourceDocument,
    match_kind: ExternalSourceMatchKind,
) -> ExternalSourceSearchResult:
    """Prefer a represented Stacks tag without changing the discovery chunk."""

    tagged_section = (
        _represented_tagged_section(chunk, document)
        if source is ExternalSource.STACKS
        else None
    )
    tag = tagged_section.tag if tagged_section is not None else None
    return ExternalSourceSearchResult(
        source=source,
        source_rank=0,
        match_kind=match_kind,
        source_key=document.source_key,
        public_key=tag or document.public_id,
        section_tag=tag,
        title=document.title,
        canonical_url=_stacks_tag_url(tag) if tag else document.canonical_url,
        chunk_key=chunk.chunk_key,
        section_keys=tuple(chunk.represented_section_keys),
        kind=chunk.kind,
        heading_path=tuple(chunk.heading_path),
        text=chunk.model_text or chunk.canonical_text,
        canonical_text=chunk.canonical_text,
        model_text=chunk.model_text or chunk.canonical_text,
        references=_chunk_references(chunk),
    )


def _chunk_references(
    chunk: ExternalSourceSearchChunk,
) -> tuple[ExternalSourceReference, ...]:
    references: list[ExternalSourceReference] = []
    for value in chunk.references_json or ():
        source = value.get("source")
        title = value.get("title")
        if source not in {"nlab", "stacks", "wikipedia"} or not title:
            continue
        references.append(
            ExternalSourceReference(
                source=source,  # type: ignore[arg-type]
                title=title,
                section_key=value.get("section_key"),
            )
        )
    return tuple(references)


def _represented_tagged_section(
    chunk: ExternalSourceSearchChunk,
    document: ExternalSourceDocument,
) -> ExternalSourceSection | None:
    sections_by_key = {section.section_key: section for section in document.sections}
    for section_key in chunk.represented_section_keys:
        section = sections_by_key.get(section_key)
        if section is not None and section.tag:
            return section
    # Proof chunks represent their own source span, but their explicit owner
    # link is the preferred tagged unit for default statement-plus-proof reads.
    for section_key in chunk.represented_section_keys:
        section = sections_by_key.get(section_key)
        if section is None:
            continue
        for linked_key in section.linked_section_keys:
            linked = sections_by_key.get(linked_key)
            if linked is not None and linked.tag:
                return linked
    return None


def _stacks_tag_url(tag: str) -> str:
    return STACKS_TAG_URL + tag.upper()


def _is_postgresql_session(session: AsyncSession) -> bool:
    try:
        bind = session.get_bind()
    except UnboundExecutionError as exc:
        raise ExternalSourceRetrievalDatabaseBoundaryError(
            "External-source retrieval requires a bound AsyncSession."
        ) from exc
    if not isinstance(bind, Engine | Connection):
        raise ExternalSourceRetrievalDatabaseBoundaryError(
            "External-source retrieval expected an Engine or Connection bind."
        )
    return bind.dialect.name == "postgresql"
