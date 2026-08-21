"""Direct external-source tools for the main PDF chat agent."""

from __future__ import annotations

from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import (
    ExternalSourceSearchSourceName,
    ExternalSourceFetchModelContent,
    ExternalSourceFetchModelSection,
    ExternalSourceSearchModelContent,
    ExternalSourceSearchModelResult,
    ExternalSourceReferenceModel,
    ExternalSourceSearchModelSource,
    ExternalSourceToolArtifact,
    external_source_artifact_entry,
)
from app.external_sources.service import fetch_external_source, search_external_sources
from app.external_sources.contracts import ExternalSourceReference
from app.external_sources.references import occurrence_reference_dict
from app.core.config import Settings
from app.rag.embeddings import EmbeddingRuntime


_MAX_MODEL_REFERENCES_PER_RESULT = 25


async def external_source_search_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ExternalSourceSearchSourceName, ...],
    limit_per_source: int,
    settings: Settings | None = None,
    embedding_runtime: EmbeddingRuntime | None = None,
) -> tuple[ExternalSourceSearchModelContent, ExternalSourceToolArtifact]:
    response = await search_external_sources(
        session_factory=session_factory,
        query=query,
        sources=sources,
        limit_per_source=limit_per_source,
        settings=settings,
        embedding_runtime=embedding_runtime,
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
                        references=cast(
                            list[ExternalSourceReferenceModel],
                            [
                                occurrence_reference_dict(reference)
                                for reference in getattr(item, "references", ())[
                                    :_MAX_MODEL_REFERENCES_PER_RESULT
                                ]
                            ],
                        ),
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
    article_id: str | None = None,
    section_id: str | None = None,
    cursor: str | None = None,
    max_chars: int = 10_000,
    navigation_cursor: str | None = None,
    reference: ExternalSourceReference | None = None,
) -> tuple[ExternalSourceFetchModelContent, ExternalSourceToolArtifact]:
    response = await fetch_external_source(
        session_factory=session_factory,
        article_id=article_id,
        section_id=section_id,
        cursor=cursor,
        navigation_cursor=navigation_cursor,
        max_chars=max_chars,
        reference=reference,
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
