"""Chat-facing adapter over local external-source retrieval and reading.

This module deliberately owns application handles and pagination. Persistence
rows and retrieval diagnostics never cross its public result boundary.
"""

from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass
import json
from typing import Literal
from urllib.parse import quote, unquote, unquote_to_bytes
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.contracts import (
    ExternalSourceEvidence,
    ExternalSourceReference,
)
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceSection,
    ExternalSource,
)
from app.external_sources.retrieval import (
    STACKS_TAG_URL,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
)
from app.external_sources.wikipedia import (
    WIKIPEDIA_ARTICLE_ID_MAX_ENCODED_CHARS,
    required_wikipedia_article_path,
)
from app.rag.embeddings import EmbeddingRuntime


EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS = 10_000
EXTERNAL_SOURCE_TOC_MAX_SECTIONS = 64
_OPAQUE_PUBLIC_ID = re.compile(r"[A-Za-z0-9_-]{43}\Z")
ExternalSourceServiceSource = Literal["nlab", "stacks", "wikipedia"]


class ExternalSourceHandleError(ValueError):
    """Raised when a model supplies a non-application external-source handle."""


class ExternalSourceNotFoundError(LookupError):
    """Raised when an admitted handle no longer resolves in the local corpus."""


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchItem:
    article_id: str
    title: str
    chunk: str
    references: tuple[ExternalSourceReference, ...] = ()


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
class ExternalSourceNavigationSection:
    section_id: str
    title: str


@dataclass(frozen=True, slots=True)
class ExternalSourceFetchResponse:
    article_id: str
    title: str
    content: str
    next_cursor: str | None
    next_navigation_cursor: str | None
    sections: tuple[ExternalSourceNavigationSection, ...]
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
            items = tuple(_search_item(result) for result in raw_results)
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
    article_id: str | None = None,
    section_id: str | None = None,
    cursor: str | None = None,
    navigation_cursor: str | None = None,
    max_chars: int = EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS,
    reference: ExternalSourceReference | None = None,
) -> ExternalSourceFetchResponse:
    """Resolve and page an article or structural section from stored authority."""

    if reference is not None:
        if article_id is not None or section_id is not None:
            raise ExternalSourceHandleError(
                "A minimal external-source reference cannot be mixed with opaque handles."
            )
        article_id, section_id = await _reference_handles(
            session_factory,
            reference,
        )
    if article_id is None:
        raise ExternalSourceHandleError("External-source article identity is required.")
    source, public_key = decode_article_id(article_id)
    cursor_offset = 0
    if cursor is not None:
        cursor_payload = _decode_token(cursor, token_kind="cursor")
        if cursor_payload.get("article_id") != article_id:
            raise ExternalSourceHandleError(
                "External-source cursor belongs to another article."
            )
        if cursor_payload.get("section_id") != section_id:
            raise ExternalSourceHandleError(
                "External-source cursor belongs to another section."
            )
        offset = cursor_payload.get("offset")
        if type(offset) is not int or offset < 0:
            raise ExternalSourceHandleError("External-source cursor offset is invalid.")
        cursor_offset = offset
    navigation_offset = 0
    if navigation_cursor is not None:
        navigation_payload = _decode_token(
            navigation_cursor,
            token_kind="navigation_cursor",
        )
        if navigation_payload.get("article_id") != article_id:
            raise ExternalSourceHandleError(
                "External-source navigation cursor belongs to another article."
            )
        offset = navigation_payload.get("offset")
        if type(offset) is not int or offset < 0:
            raise ExternalSourceHandleError(
                "External-source navigation cursor offset is invalid."
            )
        navigation_offset = offset

    async with session_factory() as session:
        document, default_section = await _resolve_document(
            session,
            source=source,
            public_key=public_key,
        )
        selected_section = default_section
        if section_id is not None:
            section_payload = _decode_token(section_id, token_kind="section")
            if section_payload.get("article_id") != article_id:
                raise ExternalSourceHandleError(
                    "External-source section belongs to another article."
                )
            section_key = section_payload.get("section_key")
            if not isinstance(section_key, str) or not section_key:
                raise ExternalSourceHandleError(
                    "External-source section identity is invalid."
                )
            selected_section = next(
                (
                    section
                    for section in document.sections
                    if section.section_key == section_key
                ),
                None,
            )
            if selected_section is None:
                raise ExternalSourceNotFoundError(
                    "External-source section was not found."
                )

        complete_text = (
            _section_read_text(document, selected_section)
            if selected_section is not None
            else document.markdown
        )
        if cursor_offset > len(complete_text):
            raise ExternalSourceHandleError(
                "External-source cursor is past the content end."
            )
        end_offset = min(len(complete_text), cursor_offset + max_chars)
        content = complete_text[cursor_offset:end_offset]
        next_cursor = (
            _encode_token(
                {
                    "kind": "cursor",
                    "article_id": article_id,
                    "section_id": section_id,
                    "offset": end_offset,
                }
            )
            if end_offset < len(complete_text)
            else None
        )
        ordered_sections = sorted(document.sections, key=lambda item: item.ordinal)
        if navigation_offset > len(ordered_sections):
            raise ExternalSourceHandleError(
                "External-source navigation cursor is past the section list end."
            )
        navigation_end = min(
            len(ordered_sections),
            navigation_offset + EXTERNAL_SOURCE_TOC_MAX_SECTIONS,
        )
        navigation = tuple(
            ExternalSourceNavigationSection(
                section_id=_encode_token(
                    {
                        "kind": "section",
                        "article_id": article_id,
                        "section_key": section.section_key,
                    }
                ),
                title=_section_title(section),
            )
            for section in ordered_sections[navigation_offset:navigation_end]
        )
        next_navigation_cursor = (
            _encode_token(
                {
                    "kind": "navigation_cursor",
                    "article_id": article_id,
                    "offset": navigation_end,
                }
            )
            if navigation_end < len(ordered_sections)
            else None
        )
        section_label = (
            selected_section.tag or selected_section.title
            if selected_section is not None
            else None
        )
        source_name = ExternalSource(source).value
        evidence = ExternalSourceEvidence(
            source=source_name,  # type: ignore[arg-type]
            article_id=article_id,
            upstream_source_key=document.source_key,
            title=document.title,
            canonical_url=_fetch_canonical_url(
                source=source,
                public_key=public_key,
                document=document,
                selected_section=selected_section,
            ),
            section_label_or_tag=section_label,
            exact_model_visible_text=content,
            result_kind="fetch",
        )
        return ExternalSourceFetchResponse(
            article_id=article_id,
            title=document.title,
            content=content,
            next_cursor=next_cursor,
            next_navigation_cursor=next_navigation_cursor,
            sections=navigation,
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


def decode_article_id(article_id: str) -> tuple[ExternalSource, str]:
    if not article_id or "://" in article_id or "\x00" in article_id:
        raise ExternalSourceHandleError("External-source article identity is invalid.")
    source_text, separator, encoded_key = article_id.partition(":")
    if not separator or not encoded_key:
        raise ExternalSourceHandleError("External-source article identity is invalid.")
    try:
        source = ExternalSource(source_text)
    except ValueError as exc:
        raise ExternalSourceHandleError("External source is unsupported.") from exc
    if source is ExternalSource.WIKIPEDIA:
        if len(encoded_key) > WIKIPEDIA_ARTICLE_ID_MAX_ENCODED_CHARS:
            raise ExternalSourceHandleError(
                "External-source article identity is invalid."
            )
        try:
            public_key = required_wikipedia_article_path(
                unquote_to_bytes(encoded_key).decode("utf-8")
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise ExternalSourceHandleError(
                "External-source article identity is invalid."
            ) from exc
    else:
        public_key = unquote(encoded_key)
        if not _valid_public_key(source, public_key):
            raise ExternalSourceHandleError(
                "External-source article identity is invalid."
            )
    if encode_article_id(source, public_key) != article_id:
        raise ExternalSourceHandleError(
            "External-source article identity is not canonical."
        )
    return source, public_key


def _search_item(result: ExternalSourceSearchResult) -> ExternalSourceSearchItem:
    public_key = (
        result.source_key
        if result.source is ExternalSource.WIKIPEDIA
        else result.public_key
    )
    return ExternalSourceSearchItem(
        article_id=encode_article_id(result.source, public_key),
        title=result.title,
        chunk=result.text[:EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS],
        references=result.references,
    )


def _search_evidence(result: ExternalSourceSearchResult) -> ExternalSourceEvidence:
    item = _search_item(result)
    return ExternalSourceEvidence(
        source=result.source.value,  # type: ignore[arg-type]
        article_id=item.article_id,
        upstream_source_key=result.source_key,
        title=result.title,
        canonical_url=result.canonical_url,
        section_label_or_tag=result.section_tag,
        exact_model_visible_text=result.text[:EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS],
        result_kind="search",
    )


async def _reference_handles(
    session_factory: async_sessionmaker[AsyncSession],
    reference: ExternalSourceReference,
) -> tuple[str, str | None]:
    source = ExternalSource(reference.source)
    async with session_factory() as session:
        documents = list(
            await session.scalars(
                select(ExternalSourceDocument)
                .where(
                    ExternalSourceDocument.source == source.value,
                    (
                        (ExternalSourceDocument.title == reference.title)
                        | (ExternalSourceDocument.source_key == reference.title)
                    ),
                )
                .options(selectinload(ExternalSourceDocument.sections))
                .order_by(ExternalSourceDocument.source_key)
                .limit(2)
            )
        )
    if len(documents) != 1:
        raise ExternalSourceNotFoundError(
            "External-source reference did not resolve uniquely in local storage."
        )
    document = documents[0]
    public_key = (
        document.source_key
        if source is ExternalSource.WIKIPEDIA
        else document.public_id
    )
    article_id = encode_article_id(source, public_key)
    if reference.section_key is None:
        return article_id, None
    if not any(
        section.section_key == reference.section_key for section in document.sections
    ):
        raise ExternalSourceNotFoundError("External-source section was not found.")
    return article_id, _encode_token(
        {
            "kind": "section",
            "article_id": article_id,
            "section_key": reference.section_key,
        }
    )


async def _resolve_document(
    session: AsyncSession,
    *,
    source: ExternalSource,
    public_key: str,
) -> tuple[ExternalSourceDocument, ExternalSourceSection | None]:
    if source is ExternalSource.STACKS and _looks_like_stacks_tag(public_key):
        row = (
            await session.execute(
                select(ExternalSourceDocument, ExternalSourceSection)
                .join(ExternalSourceSection)
                .where(
                    ExternalSourceDocument.source == ExternalSource.STACKS.value,
                    ExternalSourceSection.tag == public_key.upper(),
                )
                .options(selectinload(ExternalSourceDocument.sections))
                .order_by(
                    ExternalSourceDocument.source_key, ExternalSourceSection.ordinal
                )
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            raise ExternalSourceNotFoundError("External-source article was not found.")
        return row[0], row[1]

    if source is ExternalSource.WIKIPEDIA:
        document = await session.scalar(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == source.value,
                ExternalSourceDocument.source_key == public_key,
            )
            .options(selectinload(ExternalSourceDocument.sections))
        )
        if document is None and public_key.startswith("A/"):
            document = await session.scalar(
                select(ExternalSourceDocument)
                .where(
                    ExternalSourceDocument.source == source.value,
                    ExternalSourceDocument.source_key == public_key[2:],
                )
                .options(selectinload(ExternalSourceDocument.sections))
            )
        if document is None:
            raise ExternalSourceNotFoundError("External-source article was not found.")
        return document, None

    document = await session.scalar(
        select(ExternalSourceDocument)
        .where(
            ExternalSourceDocument.source == source.value,
            ExternalSourceDocument.public_id == public_key,
        )
        .options(selectinload(ExternalSourceDocument.sections))
    )
    if document is None:
        raise ExternalSourceNotFoundError("External-source article was not found.")
    return document, None


def _section_read_text(
    document: ExternalSourceDocument,
    section: ExternalSourceSection,
) -> str:
    sections_by_key = {item.section_key: item for item in document.sections}
    linked = [
        sections_by_key[key]
        for key in section.linked_section_keys
        if key in sections_by_key
    ]
    selected = [section, *linked]
    selected.sort(key=lambda item: item.ordinal)
    return "\n\n".join(item.content for item in selected)


def _section_title(section: ExternalSourceSection) -> str:
    if section.tag:
        return f"{section.title or section.kind} ({section.tag})"
    return section.title or " / ".join(section.heading_path) or section.kind


def _looks_like_stacks_tag(value: str) -> bool:
    return len(value) == 4 and value.isalnum()


def _fetch_canonical_url(
    *,
    source: ExternalSource,
    public_key: str,
    document: ExternalSourceDocument,
    selected_section: ExternalSourceSection | None,
) -> str:
    if source is not ExternalSource.STACKS:
        return document.canonical_url
    tag = selected_section.tag if selected_section is not None else None
    if tag is None and _looks_like_stacks_tag(public_key):
        tag = public_key
    return STACKS_TAG_URL + tag.upper() if tag else document.canonical_url


def _valid_public_key(source: ExternalSource, value: str) -> bool:
    if source is ExternalSource.STACKS and _looks_like_stacks_tag(value):
        return True
    return _OPAQUE_PUBLIC_ID.fullmatch(value) is not None


def _encode_token(payload: dict[str, object]) -> str:
    encoded = urlsafe_b64encode(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()
    ).decode()
    return f"v1.{encoded.rstrip('=')}"


def _decode_token(token: str, *, token_kind: str) -> dict[str, object]:
    prefix, separator, encoded = token.partition(".")
    if prefix != "v1" or not separator or not encoded:
        raise ExternalSourceHandleError(
            f"External-source {token_kind} handle is invalid."
        )
    try:
        padding = "=" * (-len(encoded) % 4)
        raw = urlsafe_b64decode(encoded + padding)
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExternalSourceHandleError(
            f"External-source {token_kind} handle is invalid."
        ) from exc
    if not isinstance(payload, dict) or payload.get("kind") != token_kind:
        raise ExternalSourceHandleError(
            f"External-source {token_kind} handle is invalid."
        )
    if _encode_token(payload) != token:
        raise ExternalSourceHandleError(
            f"External-source {token_kind} handle is not canonical."
        )
    return payload


__all__ = [
    "ExternalSourceFetchResponse",
    "ExternalSourceHandleError",
    "ExternalSourceNotFoundError",
    "ExternalSourceSearchResponse",
    "decode_article_id",
    "encode_article_id",
    "fetch_external_source",
    "search_external_sources",
]
