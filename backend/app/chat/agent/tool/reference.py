"""Direct local-reference tools for the main PDF chat agent."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import (
    ReferenceCorpusSourceName,
    ReferenceFetchModelContent,
    ReferenceFetchModelSection,
    ReferenceSearchModelContent,
    ReferenceSearchModelResult,
    ReferenceSearchModelSource,
    ReferenceToolArtifact,
    reference_artifact_entry,
)
from app.references.service import fetch_reference, search_references
from app.references.wikipedia import WikipediaReferenceAdapter


async def reference_search_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ReferenceCorpusSourceName, ...],
    limit_per_source: int,
    wikipedia_adapter: WikipediaReferenceAdapter | None = None,
) -> tuple[ReferenceSearchModelContent, ReferenceToolArtifact]:
    response = await search_references(
        session_factory=session_factory,
        query=query,
        sources=sources,
        limit_per_source=limit_per_source,
        wikipedia_adapter=wikipedia_adapter,
    )
    model_content: ReferenceSearchModelContent = {
        "sources": [
            ReferenceSearchModelSource(
                source=group.source,
                status=group.status,
                results=[
                    ReferenceSearchModelResult(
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
        "entries": [
            reference_artifact_entry(
                source=item.source,
                article_id=item.article_id,
                upstream_source_key=item.upstream_source_key,
                title=item.title,
                canonical_url=item.canonical_url,
                section_label_or_tag=item.section_label_or_tag,
                exact_model_visible_text=item.exact_model_visible_text,
                result_kind=item.result_kind,
            )
            for item in response.evidence
        ]
    }


async def reference_fetch_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    article_id: str,
    section_id: str | None,
    cursor: str | None,
    max_chars: int,
    navigation_cursor: str | None = None,
    wikipedia_adapter: WikipediaReferenceAdapter | None = None,
) -> tuple[ReferenceFetchModelContent, ReferenceToolArtifact]:
    response = await fetch_reference(
        session_factory=session_factory,
        article_id=article_id,
        section_id=section_id,
        cursor=cursor,
        navigation_cursor=navigation_cursor,
        max_chars=max_chars,
        wikipedia_adapter=wikipedia_adapter,
    )
    model_content: ReferenceFetchModelContent = {
        "article_id": response.article_id,
        "title": response.title,
        "content": response.content,
        "next_cursor": response.next_cursor,
        "next_navigation_cursor": response.next_navigation_cursor,
        "sections": [
            ReferenceFetchModelSection(
                section_id=section.section_id,
                title=section.title,
            )
            for section in response.sections
        ],
    }
    item = response.evidence
    return model_content, {
        "entries": [
            reference_artifact_entry(
                source=item.source,
                article_id=item.article_id,
                upstream_source_key=item.upstream_source_key,
                title=item.title,
                canonical_url=item.canonical_url,
                section_label_or_tag=item.section_label_or_tag,
                exact_model_visible_text=item.exact_model_visible_text,
                result_kind=item.result_kind,
            )
        ]
    }


__all__ = ["reference_fetch_impl", "reference_search_impl"]
