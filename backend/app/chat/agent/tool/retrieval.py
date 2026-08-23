"""Project-scoped retrieval implementation behind the model-visible tool."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.artifacts import (
    retrieval_citation_refs,
    retrieval_model_result,
    retrieval_source_artifact,
)
from app.chat.agent.tool.document_access import require_project_document
from app.chat.agent.tool.types import (
    RetrievalModelResult,
    RetrievalSourceArtifact,
)
from app.core.config import Settings
from app.documents.models import Document
from app.rag.embeddings import EmbeddingRuntime
from app.rag.retrieval import RetrievalService
from app.rag.retrieval_results import RetrievalResult
from app.statement_index.context import (
    statement_companions_for_retrieval_results,
    statement_metadata_for_retrieval_results,
)
from app.statement_index.queries import StatementIndexQueries


async def retrieve_project_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    project_id: UUID,
    query: str,
    document_id: str | None = None,
    limit: int = 5,
) -> tuple[list[RetrievalModelResult], RetrievalSourceArtifact]:
    """Run project-authorized retrieval and return model JSON plus UI sources."""

    scoped_document_id = None
    async with session_factory() as session:
        if document_id is not None:
            scoped_document_id = await require_project_document(
                session,
                project_id=project_id,
                document_id=document_id,
            )
        retrieval_results = await RetrievalService(
            session,
            settings=settings,
            embedding_runtime=embedding_runtime,
        ).retrieve(
            query=query,
            project_id=project_id,
            document_id=scoped_document_id,
            limit=limit,
        )
        document_titles = await _document_titles_for_retrieval_results(
            session=session,
            results=retrieval_results,
        )
        statement_queries = StatementIndexQueries(session)
        statement_contexts = await statement_metadata_for_retrieval_results(
            queries=statement_queries,
            results=retrieval_results,
        )
        companions = await statement_companions_for_retrieval_results(
            queries=statement_queries,
            results=retrieval_results,
        )
        # Statement context enriches retrieved chunks for follow-up lookup; it
        # does not affect ranking, chunk identity, or citation ids.
        citation_refs = retrieval_citation_refs(retrieval_results)
        model_result = [
            retrieval_model_result(
                item,
                document_title=document_titles.get(item.document_id, "Untitled"),
                citation_ref=citation_refs[(item.document_id, item.chunk_id)],
                statements=statement_contexts.get(
                    (item.document_id, item.chunk_id),
                    [],
                ),
                companions=companions.get(
                    (item.document_id, item.chunk_id),
                    [],
                ),
            )
            for item in retrieval_results
        ]
        artifact = retrieval_source_artifact(
            retrieval_results,
            document_titles=document_titles,
            citation_refs=citation_refs,
            companions_by_result=companions,
        )
        return model_result, artifact


async def _document_titles_for_retrieval_results(
    *,
    session: AsyncSession,
    results: list[RetrievalResult],
) -> dict[UUID, str]:
    """Load display titles for already project-scoped retrieval results."""

    document_ids = list(dict.fromkeys(item.document_id for item in results))
    if not document_ids:
        return {}
    rows = await session.execute(
        select(Document.id, Document.title).where(Document.id.in_(document_ids))
    )
    return {document_id: title for document_id, title in rows.all()}
