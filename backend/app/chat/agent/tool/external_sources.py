"""Direct external-source tools for the main PDF chat agent."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import (
    ExternalSourceSearchSourceName,
    ExternalReadFileToolArtifact,
    ReadFileModelContent,
    ExternalSourceSearchModelContent,
    ExternalSourceSearchModelResult,
    ExternalSourceSearchModelSource,
    ExternalSourceToolArtifact,
    external_source_artifact_entry,
)
from app.external_sources.service import (
    ExternalSourceDiagnosticContext,
    ExternalSourceSearchGroup,
    fetch_external_source,
    search_external_sources,
)
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.external_sources.read_limits import EXTERNAL_SOURCE_READ_DEFAULT_LIMIT
from app.chat.virtual_paths import external_virtual_path
from app.core.config import Settings
from app.rag.embeddings import EmbeddingRuntime


_MAX_MODEL_REFERENCES_PER_RESULT = 25


async def search_external_sources_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ExternalSourceSearchSourceName, ...],
    settings: Settings | None = None,
    embedding_runtime: EmbeddingRuntime | None = None,
    diagnostic_context: ExternalSourceDiagnosticContext | None = None,
    source_ref_allocator: ExternalSourceCitationRefAllocator | None = None,
) -> tuple[ExternalSourceSearchModelContent, ExternalSourceToolArtifact]:
    response = await search_external_sources(
        session_factory=session_factory,
        query=query,
        sources=sources,
        limit_per_source=5,
        settings=settings,
        embedding_runtime=embedding_runtime,
        diagnostic_context=diagnostic_context,
        source_ref_allocator=source_ref_allocator,
    )
    model_content: ExternalSourceSearchModelContent = {
        "sources": [_search_group_model_source(group) for group in response.groups]
    }
    return model_content, {
        "entries": [external_source_artifact_entry(item) for item in response.evidence]
    }


async def external_source_read_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    source: ExternalSourceSearchSourceName,
    reference: str,
    start_line: int = 1,
    settings: Settings | None = None,
    limit: int = EXTERNAL_SOURCE_READ_DEFAULT_LIMIT,
    diagnostic_context: ExternalSourceDiagnosticContext | None = None,
    source_ref_allocator: ExternalSourceCitationRefAllocator | None = None,
) -> tuple[ReadFileModelContent, ExternalReadFileToolArtifact]:
    response = await fetch_external_source(
        session_factory=session_factory,
        source=source,
        reference=reference,
        start_line=start_line,
        limit=limit,
        diagnostic_context=diagnostic_context,
        source_ref_allocator=source_ref_allocator,
    )
    model_content: ReadFileModelContent = {
        "source": response.source,
        "title": response.title,
        "text": response.text,
        "next_line": response.next_line,
    }
    if response.source_ref is not None:
        model_content["source_ref"] = response.source_ref
    item = response.evidence
    return model_content, {
        "kind": "external",
        "entries": [external_source_artifact_entry(item)],
    }


def _search_group_model_source(
    group: ExternalSourceSearchGroup,
) -> ExternalSourceSearchModelSource:
    return ExternalSourceSearchModelSource(
        source=group.source,
        status=group.status,
        results=[
            ExternalSourceSearchModelResult(
                title=item.title,
                text=item.text,
                source=item.reference.source,
                reference=item.reference.reference,
                file_path=external_virtual_path(
                    item.reference.source, item.reference.reference
                ),
                start_line=item.reference.start_line,
                linked_articles=[
                    {
                        "title": linked.title,
                        "source": linked.reference.source,
                        "reference": linked.reference.reference,
                        "file_path": external_virtual_path(
                            linked.reference.source, linked.reference.reference
                        ),
                        "start_line": linked.reference.start_line,
                    }
                    for linked in item.linked_articles[
                        :_MAX_MODEL_REFERENCES_PER_RESULT
                    ]
                ],
                **(
                    {"source_ref": item.source_ref}
                    if item.source_ref is not None
                    else {}
                ),
            )
            for item in group.results
        ],
    )


__all__ = ["external_source_read_impl", "search_external_sources_impl"]
