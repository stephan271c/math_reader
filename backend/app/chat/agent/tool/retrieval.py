"""Project-scoped retrieval implementation behind the model-visible tool."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.project_scope import ProjectScope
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
from app.documents.models import Document
from app.rag.retrieval import RetrievalService
from app.rag.retrieval_results import RetrievalResult
from app.statement_index.context import statement_contexts_for_retrieval_results
from app.statement_index.service import StatementIndexService


async def retrieve_project_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ProjectScope,
    query: str,
    document_id: str | None = None,
    limit: int = 5,
    tool_call_id: str | None = None,
    allow_non_postgres_fallback: bool = False,
) -> tuple[list[RetrievalModelResult], RetrievalSourceArtifact]:
    """Run project-authorized retrieval and return model JSON plus UI sources."""

    scoped_document_id = None
    async with session_factory() as session:
        if document_id is not None:
            scoped_document_id = await require_project_document(
                session,
                project_id=scope.project_id,
                document_id=document_id,
            )
        retrieval_results = await RetrievalService(
            session,
            allow_non_postgres_fallback=allow_non_postgres_fallback,
        ).retrieve(
            query=query,
            project_id=scope.project_id,
            document_id=scoped_document_id,
            limit=limit,
        )
        document_titles = await _document_titles_for_retrieval_results(
            session=session,
            results=retrieval_results,
        )
        statement_contexts = await statement_contexts_for_retrieval_results(
            service=StatementIndexService(session),
            results=retrieval_results,
            document_titles=document_titles,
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
            )
            for item in retrieval_results
        ]
        artifact = retrieval_source_artifact(
            retrieval_results,
            document_titles=document_titles,
            citation_refs=citation_refs,
            tool_call_id=tool_call_id,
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
    return {UUID(str(document_id)): title for document_id, title in rows.all()}
