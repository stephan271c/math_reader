"""Direct external-source tools for the main PDF chat agent."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import (
    ExternalSourceSearchSourceName,
    ExternalSourceFetchModelContent,
    ExternalSourceSearchModelContent,
    ExternalSourceSearchModelResult,
    ExternalSourceSearchModelSource,
    ExternalSourceToolArtifact,
    external_source_artifact_entry,
)
from app.external_sources.service import fetch_external_source, search_external_sources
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
                        reference={
                            "source": item.reference.source,
                            "article": item.reference.article,
                            "offset": item.reference.offset,
                        },
                        title=item.title,
                        chunk=item.chunk,
                        references=[
                            {
                                "source": reference.source,
                                "article": reference.article,
                                "offset": reference.offset,
                            }
                            for reference in item.references[
                                :_MAX_MODEL_REFERENCES_PER_RESULT
                            ]
                        ],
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
    source: ExternalSourceSearchSourceName,
    article: str,
    offset: int = 1,
    limit: int = 200,
) -> tuple[ExternalSourceFetchModelContent, ExternalSourceToolArtifact]:
    response = await fetch_external_source(
        session_factory=session_factory,
        source=source,
        article=article,
        offset=offset,
        limit=limit,
    )
    model_content: ExternalSourceFetchModelContent = {
        "source": response.source,
        "article": response.article,
        "title": response.title,
        "content_type": "external_source_markdown",
        "line_numbering": "1-indexed",
        "offset": response.offset,
        "limit": response.limit,
        "total_lines": response.total_lines,
        "start_line": response.start_line,
        "end_line": response.end_line,
        "has_more": response.has_more,
        "next_offset": response.next_offset,
        "truncated_by": response.truncated_by,
        "text": response.text,
    }
    item = response.evidence
    return model_content, {"entries": [external_source_artifact_entry(item)]}


__all__ = ["external_source_fetch_impl", "external_source_search_impl"]
