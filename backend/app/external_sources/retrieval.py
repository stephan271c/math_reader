"""Exact-first, per-source PostgreSQL hybrid external-source retrieval."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from enum import StrEnum
from uuid import UUID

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
from sqlalchemy.orm import joinedload, selectinload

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
from app.external_sources.errors import (
    ExternalSourceInvariantError,
    ExternalSourceUnavailableError,
)
from app.external_sources.repository import normalize_external_source_identity
from app.rag.embeddings import EmbeddingRuntime, EmbeddingTemporarilyUnavailableError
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
    section_tag: str | None
    title: str
    canonical_url: str
    chunk_key: str
    section_keys: tuple[str, ...]
    kind: str
    heading_path: tuple[str, ...]
    start_line: int
    canonical_text: str
    model_text: str
    display_markdown: str
    start_offset: int
    end_offset: int
    canonical_source_length: int
    references: tuple[ExternalSourceReference, ...] = ()
    document_id: UUID | None = None
    content_hash: str | None = None


class ExternalSourceRetrievalDatabaseBoundaryError(ExternalSourceInvariantError):
    """Raised when external-source retrieval is attempted without PostgreSQL."""


class ExternalSourceRetrievalInvariantError(ExternalSourceInvariantError):
    """Raised when an exact result has no atomically published search chunk."""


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
            try:
                embedded_query: list[float] = await asyncio.to_thread(
                    embedding_runtime.embed_query, query
                )
            except EmbeddingTemporarilyUnavailableError as exc:
                raise ExternalSourceUnavailableError(
                    "External-source query retrieval is temporarily unavailable."
                ) from exc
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
                replace(result, source_rank=rank)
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
        result = await self.session.execute(
            select(ExternalSourceSection, ExternalSourceDocument)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == ExternalSource.STACKS.value,
                ExternalSourceSection.tag == tag,
            )
            .options(
                joinedload(ExternalSourceDocument.chunks),
                selectinload(ExternalSourceDocument.reference_edges),
            )
            .order_by(ExternalSourceDocument.source_key, ExternalSourceSection.ordinal)
            .limit(1)
        )
        row = result.unique().one_or_none()
        if row is None:
            return None
        section, document = row
        # Represented parent tags can span several passages; derived keys encode
        # nested identities, not their source order.
        chunk = min(
            (
                candidate
                for candidate in document.chunks
                if section.section_key in candidate.represented_section_keys
            ),
            key=lambda item: (item.start_offset, item.chunk_key),
            default=None,
        )
        if chunk is None:
            raise ExternalSourceRetrievalInvariantError(
                "Exact Stacks tag retrieval requires its persisted search chunk."
            )
        return ExternalSourceSearchResult(
            source=ExternalSource.STACKS,
            source_rank=0,
            match_kind=ExternalSourceMatchKind.EXACT_TAG,
            source_key=document.source_key,
            section_tag=tag,
            title=document.title,
            canonical_url=stacks_tag_url(tag),
            chunk_key=chunk.chunk_key,
            section_keys=tuple(chunk.represented_section_keys),
            kind=chunk.kind,
            heading_path=tuple(chunk.heading_path),
            start_line=_markdown_start_line(
                document.markdown,
                section.start_offset,
            ),
            canonical_text=document.markdown[chunk.start_offset : chunk.end_offset],
            model_text=chunk.model_text,
            display_markdown=chunk.display_markdown,
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset,
            canonical_source_length=len(document.markdown),
            references=_document_references(document),
            document_id=document.id,
            content_hash=document.content_hash,
        )

    async def _exact_titles(
        self, query: str, source: ExternalSource, limit: int
    ) -> list[ExternalSourceSearchResult]:
        if limit <= 0:
            return []
        identity = normalize_external_source_identity(query)
        if not identity:
            return []
        result = await self.session.execute(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == source.value,
                ExternalSourceDocument.normalized_title == identity,
                ExternalSourceDocument.chunks.any(),
            )
            .options(
                joinedload(ExternalSourceDocument.chunks),
                selectinload(ExternalSourceDocument.reference_edges),
            )
            .order_by(ExternalSourceDocument.source_key)
            .limit(limit)
        )
        documents = result.unique().scalars()
        results: list[ExternalSourceSearchResult] = []
        for document in documents:
            chunk = min(
                document.chunks,
                key=lambda candidate: candidate.chunk_key,
                default=None,
            )
            if chunk is None:
                # The SQL predicate above excludes intentionally non-searchable
                # documents. Keep mocks and concurrent replacement equally safe.
                continue
            results.append(
                ExternalSourceSearchResult(
                    source=source,
                    source_rank=0,
                    match_kind=ExternalSourceMatchKind.EXACT_TITLE,
                    source_key=document.source_key,
                    section_tag=None,
                    title=document.title,
                    canonical_url=document.canonical_url,
                    chunk_key=chunk.chunk_key,
                    section_keys=tuple(chunk.represented_section_keys),
                    kind=chunk.kind,
                    heading_path=tuple(chunk.heading_path),
                    start_line=_markdown_start_line(
                        document.markdown,
                        chunk.start_offset,
                    ),
                    canonical_text=document.markdown[
                        chunk.start_offset : chunk.end_offset
                    ],
                    model_text=chunk.model_text,
                    display_markdown=chunk.display_markdown,
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                    canonical_source_length=len(document.markdown),
                    references=_document_references(document),
                    document_id=document.id,
                    content_hash=document.content_hash,
                )
            )
            if len(results) >= limit:
                break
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
                .options(
                    selectinload(ExternalSourceDocument.sections),
                    selectinload(ExternalSourceDocument.reference_edges),
                )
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
                    ExternalSourceDocument.source == source.value,
                )
                .options(
                    selectinload(ExternalSourceDocument.sections),
                    selectinload(ExternalSourceDocument.reference_edges),
                )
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
        select_stacks_tagged_section(
            document,
            section_keys=tuple(chunk.represented_section_keys),
            source_span=(chunk.start_offset, chunk.end_offset),
        )
        if source is ExternalSource.STACKS
        else None
    )
    tag = tagged_section.tag if tagged_section is not None else None
    return ExternalSourceSearchResult(
        source=source,
        source_rank=0,
        match_kind=match_kind,
        source_key=document.source_key,
        section_tag=tag,
        title=document.title,
        canonical_url=stacks_tag_url(tag) if tag else document.canonical_url,
        chunk_key=chunk.chunk_key,
        section_keys=tuple(chunk.represented_section_keys),
        kind=chunk.kind,
        heading_path=tuple(chunk.heading_path),
        start_line=_markdown_start_line(document.markdown, chunk.start_offset),
        canonical_text=document.markdown[chunk.start_offset : chunk.end_offset],
        model_text=chunk.model_text,
        display_markdown=chunk.display_markdown,
        start_offset=chunk.start_offset,
        end_offset=chunk.end_offset,
        canonical_source_length=len(document.markdown),
        references=_document_references(document),
        document_id=document.id,
        content_hash=document.content_hash,
    )


def _document_references(
    document: ExternalSourceDocument,
) -> tuple[ExternalSourceReference, ...]:
    return tuple(
        ExternalSourceReference(
            source=edge.target_source,  # type: ignore[arg-type]
            article=edge.target_source_key,
            # Persisted edges deliberately do not copy mutable target titles.
            title=edge.target_source_key,
            section_key=edge.target_section_key,
        )
        for edge in document.reference_edges
    )


def _markdown_start_line(markdown: str, character_offset: int) -> int:
    """Translate a stored zero-based character boundary to a one-based line."""

    return markdown.count("\n", 0, character_offset) + 1


def select_stacks_tagged_section(
    document: ExternalSourceDocument,
    *,
    section_keys: tuple[str, ...] = (),
    source_span: tuple[int, int] | None = None,
) -> ExternalSourceSection | None:
    """Return the one persisted Stacks tag represented by keys or a source span."""

    sections_by_key = {section.section_key: section for section in document.sections}
    represented = [
        section
        for section_key in section_keys
        if (section := sections_by_key.get(section_key)) is not None
    ]
    if source_span is not None:
        start_offset, end_offset = source_span
        represented.extend(
            section
            for section in document.sections
            if section.start_offset < end_offset
            and start_offset < section.end_offset
            and (section.tag or section.linked_section_keys)
        )

    projections: list[tuple[ExternalSourceSection, ExternalSourceSection]] = []
    for section in represented:
        candidate = _stacks_tagged_owner(section, sections_by_key)
        if candidate is not None:
            projections.append((section, candidate))
    if not projections:
        return None

    if source_span is None:
        anchor = projections[0][1]
    else:
        start_offset, _end_offset = source_span
        anchored = [
            projection
            for projection in projections
            if projection[0].start_offset <= start_offset < projection[0].end_offset
        ]
        if not anchored:
            return None
        anchored.sort(
            key=lambda projection: (
                projection[0].end_offset - projection[0].start_offset,
                projection[0].ordinal,
                projection[0].section_key,
            )
        )
        if (
            len(anchored) > 1
            and anchored[0][0].end_offset - anchored[0][0].start_offset
            == anchored[1][0].end_offset - anchored[1][0].start_offset
            and anchored[0][1].section_key != anchored[1][1].section_key
        ):
            return None
        anchor = anchored[0][1]

    candidates = {
        candidate.section_key: candidate for _represented, candidate in projections
    }
    candidate_values = tuple(candidates.values())
    if any(
        not _nested_source_spans(left, right)
        for index, left in enumerate(candidate_values)
        for right in candidate_values[index + 1 :]
    ):
        return None
    return anchor


def _stacks_tagged_owner(
    section: ExternalSourceSection,
    sections_by_key: dict[str, ExternalSourceSection],
) -> ExternalSourceSection | None:
    if section.tag:
        return section
    linked_tagged = {
        linked.section_key: linked
        for linked_key in section.linked_section_keys
        if (linked := sections_by_key.get(linked_key)) is not None and linked.tag
    }
    return next(iter(linked_tagged.values())) if len(linked_tagged) == 1 else None


def _nested_source_spans(
    left: ExternalSourceSection,
    right: ExternalSourceSection,
) -> bool:
    return (
        left.start_offset <= right.start_offset and right.end_offset <= left.end_offset
    ) or (
        right.start_offset <= left.start_offset and left.end_offset <= right.end_offset
    )


def stacks_tag_url(tag: str) -> str:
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
