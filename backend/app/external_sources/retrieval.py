"""Exact-first, per-source PostgreSQL BM25 external-source retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import bindparam, func, literal_column, select
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import UnboundExecutionError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.external_sources.models import (
    EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME,
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
    normalize_external_sources,
)
from app.external_sources.repository import normalize_external_source_identity
from doc_processing.retrieval.search_normalization import normalize_bm25_query

MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE = 20
BM25_CANDIDATE_MULTIPLIER = 5
STACKS_TAG_URL = "https://stacks.math.columbia.edu/tag/"


class ExternalSourceMatchKind(StrEnum):
    EXACT_TAG = "exact_tag"
    EXACT_TITLE = "exact_title"
    BM25 = "bm25"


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


class ExternalSourceRetrievalDatabaseBoundaryError(RuntimeError):
    """Raised when external-source retrieval is attempted without PostgreSQL."""


class ExternalSourceRetrievalService:
    """Search each selected corpus independently, exact matches before BM25."""

    def __init__(self, session: AsyncSession) -> None:
        if not isinstance(session, AsyncSession):
            raise TypeError("ExternalSourceRetrievalService requires an AsyncSession.")
        self.session = session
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

        results: list[ExternalSourceSearchResult] = []
        for source in normalize_external_sources(sources):
            source_results = await self._search_source(
                query=query,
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
                )
                for rank, result in enumerate(source_results, start=1)
            )
        return results

    async def _search_source(
        self, *, query: str, source: ExternalSource, limit: int
    ) -> list[ExternalSourceSearchResult]:
        exact: list[ExternalSourceSearchResult] = []
        if source is ExternalSource.STACKS:
            tagged = await self._exact_tag(query)
            if tagged is not None:
                exact.append(tagged)

        exact.extend(await self._exact_titles(query, source, limit - len(exact)))
        if len(exact) >= limit:
            return exact[:limit]

        bm25 = await self._bm25(
            query=query,
            source=source,
            limit=limit - len(exact),
            excluded_document_keys={result.source_key for result in exact},
        )
        return exact + bm25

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
                .order_by(
                    ExternalSourceDocument.source_key, ExternalSourceSection.ordinal
                )
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        section, document = row
        return ExternalSourceSearchResult(
            source=ExternalSource.STACKS,
            source_rank=0,
            match_kind=ExternalSourceMatchKind.EXACT_TAG,
            source_key=document.source_key,
            public_key=tag,
            section_tag=tag,
            title=document.title,
            canonical_url=_stacks_tag_url(tag),
            chunk_key=None,
            section_keys=(section.section_key,),
            kind=section.kind,
            heading_path=tuple(section.heading_path),
            text=section.content,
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
                    text=chunk.canonical_text if chunk else document.markdown,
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
            .where(ExternalSourceSearchChunk.source == source.value)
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
            .limit(limit * BM25_CANDIDATE_MULTIPLIER)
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


def _project_bm25_result(
    *,
    source: ExternalSource,
    chunk: ExternalSourceSearchChunk,
    document: ExternalSourceDocument,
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
        match_kind=ExternalSourceMatchKind.BM25,
        source_key=document.source_key,
        public_key=tag or document.public_id,
        section_tag=tag,
        title=document.title,
        canonical_url=_stacks_tag_url(tag) if tag else document.canonical_url,
        chunk_key=chunk.chunk_key,
        section_keys=tuple(chunk.represented_section_keys),
        kind=chunk.kind,
        heading_path=tuple(chunk.heading_path),
        text=chunk.canonical_text,
    )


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
