"""Chat-facing adapter over local reference retrieval and reading.

This module deliberately owns application handles and pagination. Persistence
rows and retrieval diagnostics never cross its public result boundary.
"""

from __future__ import annotations

import asyncio
from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass
import json
from typing import Literal
from urllib.parse import quote, unquote
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.references.models import (
    ReferenceDocument,
    ReferenceSection,
    ReferenceSource,
)
from app.references.retrieval import (
    STACKS_TAG_URL,
    ReferenceRetrievalService,
    ReferenceSearchResult,
)
from app.references.wikipedia import WikipediaReferenceAdapter


REFERENCE_SEARCH_RESULT_MAX_CHARS = 10_000
REFERENCE_TOC_MAX_SECTIONS = 64
_OPAQUE_PUBLIC_ID = re.compile(r"[A-Za-z0-9_-]{43}\Z")
ReferenceServiceSource = Literal["nlab", "stacks", "wikipedia"]


class ReferenceHandleError(ValueError):
    """Raised when a model supplies a non-application reference handle."""


class ReferenceNotFoundError(LookupError):
    """Raised when an admitted handle no longer resolves in the local corpus."""


@dataclass(frozen=True, slots=True)
class ReferenceEvidence:
    source: ReferenceServiceSource
    article_id: str
    upstream_source_key: str
    title: str
    canonical_url: str
    section_label_or_tag: str | None
    exact_model_visible_text: str
    result_kind: Literal["search", "fetch"]


@dataclass(frozen=True, slots=True)
class ReferenceSearchItem:
    article_id: str
    title: str
    chunk: str


@dataclass(frozen=True, slots=True)
class ReferenceSearchGroup:
    source: ReferenceServiceSource
    status: Literal["success", "no_results", "error"]
    results: tuple[ReferenceSearchItem, ...]


@dataclass(frozen=True, slots=True)
class ReferenceSearchResponse:
    groups: tuple[ReferenceSearchGroup, ...]
    evidence: tuple[ReferenceEvidence, ...]


@dataclass(frozen=True, slots=True)
class ReferenceNavigationSection:
    section_id: str
    title: str


@dataclass(frozen=True, slots=True)
class ReferenceFetchResponse:
    article_id: str
    title: str
    content: str
    next_cursor: str | None
    next_navigation_cursor: str | None
    sections: tuple[ReferenceNavigationSection, ...]
    evidence: ReferenceEvidence


async def search_references(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ReferenceServiceSource, ...],
    limit_per_source: int,
    wikipedia_adapter: WikipediaReferenceAdapter | None = None,
) -> ReferenceSearchResponse:
    """Search sources in isolated sessions so one source failure stays local."""

    groups: list[ReferenceSearchGroup] = []
    evidence: list[ReferenceEvidence] = []
    for source_name in sources:
        try:
            if source_name == "wikipedia":
                if wikipedia_adapter is None:
                    raise RuntimeError("Local Wikipedia is not configured.")
                wikipedia_results = await asyncio.to_thread(
                    wikipedia_adapter.search,
                    query,
                    limit=limit_per_source,
                )
                items = tuple(
                    ReferenceSearchItem(
                        article_id=result.article_id,
                        title=result.title,
                        chunk=result.chunk,
                    )
                    for result in wikipedia_results
                )
                wikipedia_evidence = tuple(
                    ReferenceEvidence(
                        source="wikipedia",
                        article_id=result.article_id,
                        upstream_source_key=result.article_path,
                        title=result.title,
                        canonical_url=result.canonical_url,
                        section_label_or_tag=None,
                        exact_model_visible_text=result.chunk,
                        result_kind="search",
                    )
                    for result in wikipedia_results
                )
            else:
                async with session_factory() as session:
                    raw_results = await ReferenceRetrievalService(session).search(
                        query,
                        sources=(ReferenceSource(source_name),),
                        limit_per_source=limit_per_source,
                    )
                items = tuple(_search_item(result) for result in raw_results)
                wikipedia_evidence = ()
        except Exception:
            groups.append(
                ReferenceSearchGroup(
                    source=source_name,
                    status="error",
                    results=(),
                )
            )
            continue
        groups.append(
            ReferenceSearchGroup(
                source=source_name,
                status="success" if items else "no_results",
                results=items,
            )
        )
        if source_name == "wikipedia":
            evidence.extend(wikipedia_evidence)
        else:
            evidence.extend(_search_evidence(result) for result in raw_results)
    return ReferenceSearchResponse(groups=tuple(groups), evidence=tuple(evidence))


async def fetch_reference(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    article_id: str,
    section_id: str | None,
    cursor: str | None,
    navigation_cursor: str | None,
    max_chars: int,
    wikipedia_adapter: WikipediaReferenceAdapter | None = None,
) -> ReferenceFetchResponse:
    """Resolve and page an article or structural section from stored authority."""

    if article_id.startswith("wikipedia:"):
        if navigation_cursor is not None:
            raise ReferenceHandleError(
                "Reference navigation cursor is unsupported for Wikipedia."
            )
        if wikipedia_adapter is None:
            raise ReferenceNotFoundError("Local Wikipedia is not configured.")
        result = await asyncio.to_thread(
            wikipedia_adapter.fetch,
            article_id,
            section_id=section_id,
            cursor=cursor,
            max_chars=max_chars,
        )
        section_label = next(
            (
                section.title
                for section in result.sections
                if section.section_id == section_id
            ),
            None,
        )
        return ReferenceFetchResponse(
            article_id=result.article_id,
            title=result.title,
            content=result.content,
            next_cursor=result.next_cursor,
            next_navigation_cursor=None,
            sections=tuple(
                ReferenceNavigationSection(
                    section_id=section.section_id,
                    title=section.title,
                )
                for section in result.sections
            ),
            evidence=ReferenceEvidence(
                source="wikipedia",
                article_id=result.article_id,
                upstream_source_key=result.article_path,
                title=result.title,
                canonical_url=result.canonical_url,
                section_label_or_tag=section_label,
                exact_model_visible_text=result.content,
                result_kind="fetch",
            ),
        )

    source, public_key = decode_article_id(article_id)
    cursor_offset = 0
    if cursor is not None:
        cursor_payload = _decode_token(cursor, token_kind="cursor")
        if cursor_payload.get("article_id") != article_id:
            raise ReferenceHandleError("Reference cursor belongs to another article.")
        if cursor_payload.get("section_id") != section_id:
            raise ReferenceHandleError("Reference cursor belongs to another section.")
        offset = cursor_payload.get("offset")
        if type(offset) is not int or offset < 0:
            raise ReferenceHandleError("Reference cursor offset is invalid.")
        cursor_offset = offset
    navigation_offset = 0
    if navigation_cursor is not None:
        navigation_payload = _decode_token(
            navigation_cursor,
            token_kind="navigation_cursor",
        )
        if navigation_payload.get("article_id") != article_id:
            raise ReferenceHandleError(
                "Reference navigation cursor belongs to another article."
            )
        offset = navigation_payload.get("offset")
        if type(offset) is not int or offset < 0:
            raise ReferenceHandleError("Reference navigation cursor offset is invalid.")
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
                raise ReferenceHandleError(
                    "Reference section belongs to another article."
                )
            section_key = section_payload.get("section_key")
            if not isinstance(section_key, str) or not section_key:
                raise ReferenceHandleError("Reference section identity is invalid.")
            selected_section = next(
                (
                    section
                    for section in document.sections
                    if section.section_key == section_key
                ),
                None,
            )
            if selected_section is None:
                raise ReferenceNotFoundError("Reference section was not found.")

        complete_text = (
            _section_read_text(document, selected_section)
            if selected_section is not None
            else document.markdown
        )
        if cursor_offset > len(complete_text):
            raise ReferenceHandleError("Reference cursor is past the content end.")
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
            raise ReferenceHandleError(
                "Reference navigation cursor is past the section list end."
            )
        navigation_end = min(
            len(ordered_sections),
            navigation_offset + REFERENCE_TOC_MAX_SECTIONS,
        )
        navigation = tuple(
            ReferenceNavigationSection(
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
        source_name = ReferenceSource(source).value
        evidence = ReferenceEvidence(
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
        return ReferenceFetchResponse(
            article_id=article_id,
            title=document.title,
            content=content,
            next_cursor=next_cursor,
            next_navigation_cursor=next_navigation_cursor,
            sections=navigation,
            evidence=evidence,
        )


def encode_article_id(source: ReferenceSource | str, public_key: str) -> str:
    source_name = ReferenceSource(source).value
    if not _valid_public_key(ReferenceSource(source), public_key):
        raise ReferenceHandleError("Reference public identity is invalid.")
    return f"{source_name}:{quote(public_key, safe='-._~')}"


def decode_article_id(article_id: str) -> tuple[ReferenceSource, str]:
    if not article_id or "://" in article_id or "\x00" in article_id:
        raise ReferenceHandleError("Reference article identity is invalid.")
    source_text, separator, encoded_key = article_id.partition(":")
    if not separator or not encoded_key:
        raise ReferenceHandleError("Reference article identity is invalid.")
    try:
        source = ReferenceSource(source_text)
    except ValueError as exc:
        raise ReferenceHandleError("Reference source is unsupported.") from exc
    public_key = unquote(encoded_key)
    if not _valid_public_key(source, public_key):
        raise ReferenceHandleError("Reference article identity is invalid.")
    if encode_article_id(source, public_key) != article_id:
        raise ReferenceHandleError("Reference article identity is not canonical.")
    return source, public_key


def _search_item(result: ReferenceSearchResult) -> ReferenceSearchItem:
    exact_text = result.text[:REFERENCE_SEARCH_RESULT_MAX_CHARS]
    return ReferenceSearchItem(
        article_id=encode_article_id(result.source, result.public_key),
        title=result.title,
        chunk=exact_text,
    )


def _search_evidence(result: ReferenceSearchResult) -> ReferenceEvidence:
    item = _search_item(result)
    return ReferenceEvidence(
        source=result.source.value,  # type: ignore[arg-type]
        article_id=item.article_id,
        upstream_source_key=result.source_key,
        title=result.title,
        canonical_url=result.canonical_url,
        section_label_or_tag=result.section_tag,
        exact_model_visible_text=item.chunk,
        result_kind="search",
    )


async def _resolve_document(
    session: AsyncSession,
    *,
    source: ReferenceSource,
    public_key: str,
) -> tuple[ReferenceDocument, ReferenceSection | None]:
    if source is ReferenceSource.STACKS and _looks_like_stacks_tag(public_key):
        row = (
            await session.execute(
                select(ReferenceDocument, ReferenceSection)
                .join(ReferenceSection)
                .where(
                    ReferenceDocument.source == ReferenceSource.STACKS.value,
                    ReferenceSection.tag == public_key.upper(),
                )
                .options(selectinload(ReferenceDocument.sections))
                .order_by(ReferenceDocument.source_key, ReferenceSection.ordinal)
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            raise ReferenceNotFoundError("Reference article was not found.")
        return row[0], row[1]

    document = await session.scalar(
        select(ReferenceDocument)
        .where(
            ReferenceDocument.source == source.value,
            ReferenceDocument.public_id == public_key,
        )
        .options(selectinload(ReferenceDocument.sections))
    )
    if document is None:
        raise ReferenceNotFoundError("Reference article was not found.")
    return document, None


def _section_read_text(
    document: ReferenceDocument,
    section: ReferenceSection,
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


def _section_title(section: ReferenceSection) -> str:
    if section.tag:
        return f"{section.title or section.kind} ({section.tag})"
    return section.title or " / ".join(section.heading_path) or section.kind


def _looks_like_stacks_tag(value: str) -> bool:
    return len(value) == 4 and value.isalnum()


def _fetch_canonical_url(
    *,
    source: ReferenceSource,
    public_key: str,
    document: ReferenceDocument,
    selected_section: ReferenceSection | None,
) -> str:
    if source is not ReferenceSource.STACKS:
        return document.canonical_url
    tag = public_key if _looks_like_stacks_tag(public_key) else None
    if tag is None and selected_section is not None:
        tag = selected_section.tag
    return STACKS_TAG_URL + tag.upper() if tag else document.canonical_url


def _valid_public_key(source: ReferenceSource, value: str) -> bool:
    if source is ReferenceSource.STACKS and _looks_like_stacks_tag(value):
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
        raise ReferenceHandleError(f"Reference {token_kind} handle is invalid.")
    try:
        padding = "=" * (-len(encoded) % 4)
        raw = urlsafe_b64decode(encoded + padding)
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReferenceHandleError(
            f"Reference {token_kind} handle is invalid."
        ) from exc
    if not isinstance(payload, dict) or payload.get("kind") != token_kind:
        raise ReferenceHandleError(f"Reference {token_kind} handle is invalid.")
    if _encode_token(payload) != token:
        raise ReferenceHandleError(f"Reference {token_kind} handle is not canonical.")
    return payload


__all__ = [
    "ReferenceFetchResponse",
    "ReferenceHandleError",
    "ReferenceNotFoundError",
    "ReferenceSearchResponse",
    "decode_article_id",
    "encode_article_id",
    "fetch_reference",
    "search_references",
]
