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
from app.external_sources.service import (
    ExternalSourceDiagnosticContext,
    ExternalSourceSearchGroup,
    fetch_external_source,
    search_external_sources,
)
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.external_sources.read_refs import ExternalSourceReadRefCodec
from app.external_sources.read_limits import EXTERNAL_SOURCE_READ_DEFAULT_LIMIT
from app.core.config import Settings, get_settings
from app.rag.embeddings import EmbeddingRuntime


_MAX_MODEL_REFERENCES_PER_RESULT = 25


async def external_source_search_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ExternalSourceSearchSourceName, ...],
    settings: Settings | None = None,
    embedding_runtime: EmbeddingRuntime | None = None,
    diagnostic_context: ExternalSourceDiagnosticContext | None = None,
    source_ref_allocator: ExternalSourceCitationRefAllocator | None = None,
) -> tuple[ExternalSourceSearchModelContent, ExternalSourceToolArtifact]:
    resolved_settings = settings or get_settings()
    read_refs = ExternalSourceReadRefCodec(resolved_settings.llm_secret_encryption_key)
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
        "sources": [
            _search_group_model_source(group, read_refs=read_refs)
            for group in response.groups
        ]
    }
    return model_content, {
        "entries": [external_source_artifact_entry(item) for item in response.evidence]
    }


async def external_source_fetch_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    read_ref: str,
    settings: Settings | None = None,
    limit: int = EXTERNAL_SOURCE_READ_DEFAULT_LIMIT,
    diagnostic_context: ExternalSourceDiagnosticContext | None = None,
    source_ref_allocator: ExternalSourceCitationRefAllocator | None = None,
) -> tuple[ExternalSourceFetchModelContent, ExternalSourceToolArtifact]:
    resolved_settings = settings or get_settings()
    read_refs = ExternalSourceReadRefCodec(resolved_settings.llm_secret_encryption_key)
    response = await fetch_external_source(
        session_factory=session_factory,
        reference=read_refs.open(read_ref),
        limit=limit,
        diagnostic_context=diagnostic_context,
        source_ref_allocator=source_ref_allocator,
    )
    model_content: ExternalSourceFetchModelContent = {
        "title": response.title,
        "text": response.text,
        "next_read_ref": (
            read_refs.seal(response.next_reference)
            if response.next_reference is not None
            else None
        ),
    }
    if response.source_ref is not None:
        model_content["source_ref"] = response.source_ref
    item = response.evidence
    return model_content, {"entries": [external_source_artifact_entry(item)]}


def _search_group_model_source(
    group: ExternalSourceSearchGroup,
    *,
    read_refs: ExternalSourceReadRefCodec,
) -> ExternalSourceSearchModelSource:
    return ExternalSourceSearchModelSource(
        source=group.source,
        status=group.status,
        results=[
            ExternalSourceSearchModelResult(
                title=item.title,
                text=item.text,
                read_ref=read_refs.seal(item.reference),
                linked_articles=[
                    {
                        "title": linked.title,
                        "read_ref": read_refs.seal(linked.reference),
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


__all__ = ["external_source_fetch_impl", "external_source_search_impl"]
