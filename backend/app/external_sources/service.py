"""Chat-facing adapter over local external-source retrieval and line reading.

Model-visible reads use stable source-native article keys and line offsets.
Opaque artifact identities and retrieval diagnostics stay behind this boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.contracts import (
    ExternalSourceEvidence,
    ExternalSourceReadReference,
    ExternalSourceReference,
)
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSource,
)
from app.external_sources.retrieval import (
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
)
from app.external_sources.read_limits import (
    EXTERNAL_SOURCE_READ_DEFAULT_LIMIT,
    EXTERNAL_SOURCE_READ_MAX_LIMIT,
)
from app.external_sources.wikipedia import required_wikipedia_article_path
from app.line_window import LineWindow, render_line_window
from app.rag.embeddings import EmbeddingRuntime


EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS = 10_000
_OPAQUE_PUBLIC_ID = re.compile(r"[A-Za-z0-9_-]{43}\Z")
ExternalSourceServiceSource = Literal["nlab", "stacks", "wikipedia"]


class ExternalSourceHandleError(ValueError):
    """Raised when a model supplies a non-application external-source handle."""


class ExternalSourceNotFoundError(LookupError):
    """Raised when an admitted handle no longer resolves in the local corpus."""


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchItem:
    reference: ExternalSourceReadReference
    title: str
    chunk: str
    references: tuple[ExternalSourceReadReference, ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchGroup:
    source: ExternalSourceServiceSource
    status: Literal["success", "no_results", "error"]
    results: tuple[ExternalSourceSearchItem, ...]


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchResponse:
    groups: tuple[ExternalSourceSearchGroup, ...]
    evidence: tuple[ExternalSourceEvidence, ...]


@dataclass(frozen=True, slots=True)
class ExternalSourceFetchResponse:
    source: ExternalSourceServiceSource
    article: str
    title: str
    offset: int
    limit: int
    total_lines: int
    start_line: int
    end_line: int
    has_more: bool
    next_offset: int | None
    truncated_by: Literal["line_limit", "total_chars"] | None
    text: str
    evidence: ExternalSourceEvidence


async def search_external_sources(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ExternalSourceServiceSource, ...],
    limit_per_source: int,
    settings: Settings | None = None,
    embedding_runtime: EmbeddingRuntime | None = None,
) -> ExternalSourceSearchResponse:
    """Search sources in isolated sessions so one source failure stays local."""

    groups: list[ExternalSourceSearchGroup] = []
    evidence: list[ExternalSourceEvidence] = []
    for source_name in sources:
        try:
            async with session_factory() as session:
                raw_results = await ExternalSourceRetrievalService(
                    session,
                    settings=settings,
                    embedding_runtime=embedding_runtime,
                ).search(
                    query,
                    sources=(ExternalSource(source_name),),
                    limit_per_source=limit_per_source,
                )
                items = await _search_items(session, raw_results)
        except Exception:
            groups.append(
                ExternalSourceSearchGroup(
                    source=source_name,
                    status="error",
                    results=(),
                )
            )
            continue
        groups.append(
            ExternalSourceSearchGroup(
                source=source_name,
                status="success" if items else "no_results",
                results=items,
            )
        )
        evidence.extend(_search_evidence(result) for result in raw_results)
    return ExternalSourceSearchResponse(groups=tuple(groups), evidence=tuple(evidence))


async def fetch_external_source(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    source: ExternalSourceServiceSource,
    article: str,
    offset: int = 1,
    limit: int = EXTERNAL_SOURCE_READ_DEFAULT_LIMIT,
) -> ExternalSourceFetchResponse:
    """Read a one-indexed line window from one locally stored article."""

    if not article.strip():
        raise ExternalSourceHandleError("External-source article must not be blank.")
    if type(offset) is not int or offset < 1:
        raise ExternalSourceHandleError("External-source offset must be at least 1.")
    if type(limit) is not int or not 1 <= limit <= EXTERNAL_SOURCE_READ_MAX_LIMIT:
        raise ExternalSourceHandleError(
            f"External-source limit must be between 1 and {EXTERNAL_SOURCE_READ_MAX_LIMIT}."
        )

    source_value = ExternalSource(source)
    async with session_factory() as session:
        documents = list(
            await session.scalars(
                select(ExternalSourceDocument)
                .where(
                    ExternalSourceDocument.source == source_value.value,
                    (
                        ExternalSourceDocument.title == article
                        if source_value is ExternalSource.NLAB
                        else ExternalSourceDocument.source_key == article
                    ),
                )
                .order_by(ExternalSourceDocument.source_key)
                .limit(2)
            )
        )
        if len(documents) != 1:
            raise ExternalSourceNotFoundError("External-source article was not found.")
        document = documents[0]

        window = _read_markdown_lines(document.markdown, offset=offset, limit=limit)
        public_key = (
            document.source_key
            if source_value is ExternalSource.WIKIPEDIA
            else document.public_id
        )
        evidence = ExternalSourceEvidence(
            source=source_value.value,  # type: ignore[arg-type]
            article_id=encode_article_id(source_value, public_key),
            upstream_source_key=document.source_key,
            title=document.title,
            canonical_url=document.canonical_url,
            section_label_or_tag=None,
            exact_model_visible_text=window.text,
            canonical_text=window.canonical_text,
            result_kind="fetch",
        )
        return ExternalSourceFetchResponse(
            source=source_value.value,  # type: ignore[arg-type]
            article=_read_article_key(document),
            title=document.title,
            offset=offset,
            limit=limit,
            total_lines=window.total_lines,
            start_line=offset,
            end_line=window.end_line,
            has_more=window.has_more,
            next_offset=window.next_offset,
            truncated_by=window.truncated_by,
            text=window.text,
            evidence=evidence,
        )


def encode_article_id(source: ExternalSource | str, public_key: str) -> str:
    source_value = ExternalSource(source)
    source_name = source_value.value
    if source_value is ExternalSource.WIKIPEDIA:
        try:
            public_key = required_wikipedia_article_path(public_key)
        except ValueError as exc:
            raise ExternalSourceHandleError(
                "External-source public identity is invalid."
            ) from exc
    elif not _valid_public_key(source_value, public_key):
        raise ExternalSourceHandleError("External-source public identity is invalid.")
    return f"{source_name}:{quote(public_key, safe='-._~')}"


async def _search_items(
    session: AsyncSession,
    results: list[ExternalSourceSearchResult],
) -> tuple[ExternalSourceSearchItem, ...]:
    """Project graph targets to directly readable article line locations."""

    internal_references = tuple(
        dict.fromkeys(
            reference for result in results for reference in result.references
        )
    )
    reference_locations = await _read_reference_locations(
        session,
        internal_references,
    )
    return tuple(
        ExternalSourceSearchItem(
            reference=ExternalSourceReadReference(
                source=result.source.value,  # type: ignore[arg-type]
                article=(
                    result.title
                    if result.source is ExternalSource.NLAB
                    else result.source_key
                ),
                offset=result.offset,
            ),
            title=result.title,
            chunk=result.model_text[:EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS],
            references=tuple(
                dict.fromkeys(
                    location
                    for reference in result.references
                    if (location := reference_locations.get(reference)) is not None
                )
            ),
        )
        for result in results
    )


def _search_evidence(result: ExternalSourceSearchResult) -> ExternalSourceEvidence:
    public_key = (
        result.source_key
        if result.source is ExternalSource.WIKIPEDIA
        else result.public_key
    )
    return ExternalSourceEvidence(
        source=result.source.value,  # type: ignore[arg-type]
        article_id=encode_article_id(result.source, public_key),
        upstream_source_key=result.source_key,
        title=result.title,
        canonical_url=result.canonical_url,
        section_label_or_tag=result.section_tag,
        exact_model_visible_text=result.model_text[
            :EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS
        ],
        canonical_text=result.canonical_text[:EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS],
        result_kind="search",
    )


async def _read_reference_locations(
    session: AsyncSession,
    references: tuple[ExternalSourceReference, ...],
) -> dict[ExternalSourceReference, ExternalSourceReadReference]:
    if not references:
        return {}
    sources = {reference.source for reference in references}
    articles = {reference.article for reference in references}
    documents = list(
        await session.scalars(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source.in_(sources),
                ExternalSourceDocument.source_key.in_(articles),
            )
            .options(selectinload(ExternalSourceDocument.sections))
        )
    )
    documents_by_key = {
        (document.source, document.source_key): document for document in documents
    }
    locations: dict[ExternalSourceReference, ExternalSourceReadReference] = {}
    for reference in references:
        document = documents_by_key.get((reference.source, reference.article))
        if document is None:
            continue
        character_offset = 0
        if reference.section_key is not None:
            section = next(
                (
                    item
                    for item in document.sections
                    if item.section_key == reference.section_key
                ),
                None,
            )
            if section is None:
                continue
            character_offset = section.start_offset
        locations[reference] = ExternalSourceReadReference(
            source=reference.source,
            article=_read_article_key(document),
            offset=_markdown_line_offset(document.markdown, character_offset),
        )
    return locations


def _markdown_line_offset(markdown: str, character_offset: int) -> int:
    return markdown.count("\n", 0, character_offset) + 1


def _read_article_key(document: ExternalSourceDocument) -> str:
    return document.title if document.source == "nlab" else document.source_key


def _read_markdown_lines(markdown: str, *, offset: int, limit: int) -> LineWindow:
    lines = markdown.splitlines()
    total_lines = len(lines)
    if offset > total_lines:
        raise ExternalSourceHandleError(
            f"External-source offset {offset} is beyond the article "
            f"({total_lines} lines total)."
        )

    return render_line_window(lines, offset=offset, limit=limit)


def _looks_like_stacks_tag(value: str) -> bool:
    return len(value) == 4 and value.isalnum()


def _valid_public_key(source: ExternalSource, value: str) -> bool:
    if source is ExternalSource.STACKS and _looks_like_stacks_tag(value):
        return True
    return _OPAQUE_PUBLIC_ID.fullmatch(value) is not None


__all__ = [
    "ExternalSourceFetchResponse",
    "ExternalSourceHandleError",
    "ExternalSourceNotFoundError",
    "ExternalSourceSearchResponse",
    "encode_article_id",
    "fetch_external_source",
    "search_external_sources",
]
