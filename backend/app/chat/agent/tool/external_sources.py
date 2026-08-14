"""Direct external-source tools for the main PDF chat agent."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import (
    ExternalSourceSearchSourceName,
    ExternalSourceFetchModelContent,
    ExternalSourceFetchModelSection,
    ExternalSourceSearchModelContent,
    ExternalSourceSearchModelResult,
    ExternalSourceSearchModelSource,
    ExternalSourceToolArtifact,
    external_source_artifact_entry,
)
from app.external_sources.service import fetch_external_source, search_external_sources
from app.external_sources.wikipedia import WikipediaExternalSourceAdapter


async def external_source_search_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ExternalSourceSearchSourceName, ...],
    limit_per_source: int,
    wikipedia_adapter: WikipediaExternalSourceAdapter | None = None,
) -> tuple[ExternalSourceSearchModelContent, ExternalSourceToolArtifact]:
    response = await search_external_sources(
        session_factory=session_factory,
        query=query,
        sources=sources,
        limit_per_source=limit_per_source,
        wikipedia_adapter=wikipedia_adapter,
    )
    model_content: ExternalSourceSearchModelContent = {
        "sources": [
            ExternalSourceSearchModelSource(
                source=group.source,
                status=group.status,
                results=[
                    ExternalSourceSearchModelResult(
                        article_id=item.article_id,
                        title=item.title,
                        chunk=item.chunk,
                    )
                    for item in group.results
                ],
            )
            for group in response.groups
        ]
    }
    return model_content, {
        "entries": [external_source_artifact_entry(item) for item in response.evidence]
    }


async def external_source_fetch_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    article_id: str,
    section_id: str | None,
    cursor: str | None,
    max_chars: int,
    navigation_cursor: str | None = None,
    wikipedia_adapter: WikipediaExternalSourceAdapter | None = None,
) -> tuple[ExternalSourceFetchModelContent, ExternalSourceToolArtifact]:
    response = await fetch_external_source(
        session_factory=session_factory,
        article_id=article_id,
        section_id=section_id,
        cursor=cursor,
        navigation_cursor=navigation_cursor,
        max_chars=max_chars,
        wikipedia_adapter=wikipedia_adapter,
    )
    model_content: ExternalSourceFetchModelContent = {
        "article_id": response.article_id,
        "title": response.title,
        "content": response.content,
        "next_cursor": response.next_cursor,
        "next_navigation_cursor": response.next_navigation_cursor,
        "sections": [
            ExternalSourceFetchModelSection(
                section_id=section.section_id,
                title=section.title,
            )
            for section in response.sections
        ],
    }
    item = response.evidence
    return model_content, {"entries": [external_source_artifact_entry(item)]}


__all__ = ["external_source_fetch_impl", "external_source_search_impl"]
