from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.scope import ChatScope
from app.chat.agent.tool.artifacts import (
    retrieval_model_result,
    retrieval_source_artifact,
)
from app.chat.agent.tool.types import (
    RetrievalModelResult,
    RetrievalSourceArtifact,
)
from app.documents.models import Document
from app.projects.repository import ProjectsRepository
from app.rag.retrieval import RetrievalResult, RetrievalService
from app.statement_index.context import statement_context
from app.statement_index.schemas import StatementCatalogRecord
from app.statement_index.service import StatementIndexService
from app.statement_index.types import StatementContextResult


async def retrieve_project_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    query: str,
    document_id: str | None = None,
    limit: int = 5,
    tool_call_id: str | None = None,
) -> tuple[list[RetrievalModelResult], RetrievalSourceArtifact]:
    scoped_document_id = UUID(document_id) if document_id else None
    async with session_factory() as session:
        if scoped_document_id is not None:
            if not await ProjectsRepository(session).has_document(
                scope.project_id, scoped_document_id
            ):
                raise ValueError(
                    "Requested retrieval document is not linked to the configured project."
                )
        retrieval_results = await RetrievalService(session).retrieve(
            query=query,
            project_id=scope.project_id,
            document_id=scoped_document_id,
            limit=limit,
        )
        document_titles = await _document_titles_for_retrieval_results(
            session=session,
            results=retrieval_results,
        )
        statement_contexts = await _statement_contexts_for_retrieval_results(
            session=session,
            results=retrieval_results,
            document_titles=document_titles,
        )
        model_result = [
            retrieval_model_result(
                item,
                document_title=document_titles.get(item.document_id, "Untitled"),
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
            tool_call_id=tool_call_id,
        )
        return model_result, artifact


async def _statement_contexts_for_retrieval_results(
    *,
    session: AsyncSession,
    results: list[RetrievalResult],
    document_titles: dict[UUID, str],
) -> dict[tuple[UUID, str], list[StatementContextResult]]:
    service = StatementIndexService(session)
    indices_by_document: dict[UUID, list[int]] = {}
    for item in results:
        indices = indices_by_document.setdefault(item.document_id, [])
        for statement_index in item.statement_indices:
            if statement_index not in indices:
                indices.append(statement_index)

    cache: dict[tuple[UUID, int], StatementContextResult] = {}
    for document_id, statement_indices in indices_by_document.items():
        if not statement_indices:
            continue
        statements = await service.get_statements_by_indices(
            document_id=document_id,
            statement_indices=statement_indices,
        )
        statement_names_by_index = _statement_names_by_index(
            await service.list_catalog_by_document(document_id=document_id)
        )
        for statement in statements:
            context = statement_context(
                statement,
                document_title=document_titles.get(document_id),
            )
            context["reference_names"] = _relationship_names(
                statement.references,
                statement_names_by_index=statement_names_by_index,
            )
            context["used_by_names"] = _relationship_names(
                statement.used_by,
                statement_names_by_index=statement_names_by_index,
            )
            context.pop("references", None)
            context.pop("used_by", None)
            cache[(document_id, statement.statement_index)] = context

    output: dict[tuple[UUID, str], list[StatementContextResult]] = {}
    for item in results:
        contexts: list[StatementContextResult] = []
        for statement_index in item.statement_indices:
            key = (item.document_id, statement_index)
            context = cache.get(key)
            if context is not None:
                contexts.append(context)
        output[(item.document_id, item.chunk_id)] = contexts
    return output


def _statement_names_by_index(
    catalog: list[StatementCatalogRecord],
) -> dict[int, str]:
    return {
        statement.statement_index: statement.name
        for statement in catalog
        if statement.name
    }


def _relationship_names(
    pointers: list[int],
    *,
    statement_names_by_index: dict[int, str],
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for pointer in pointers:
        name = statement_names_by_index.get(pointer)
        if not name or name in seen:
            continue
        seen.add(name)
        output.append(name)
    return output


async def _document_titles_for_retrieval_results(
    *,
    session: AsyncSession,
    results: list[RetrievalResult],
) -> dict[UUID, str]:
    document_ids = list(dict.fromkeys(item.document_id for item in results))
    if not document_ids:
        return {}
    rows = await session.execute(
        select(Document.id, Document.title).where(Document.id.in_(document_ids))
    )
    return {UUID(str(document_id)): title for document_id, title in rows.all()}
