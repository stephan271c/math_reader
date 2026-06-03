from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.scope import ChatScope
from app.projects.repository import ProjectsRepository
from app.statement_index.service import StatementIndexService
from app.statement_index.types import (
    StatementSearchResult,
    StatementSearchSourceArtifact,
)


async def statement_search_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    query: str,
    document_id: str,
    tool_call_id: str | None = None,
) -> tuple[StatementSearchResult, StatementSearchSourceArtifact] | None:
    requested_document_id = UUID(document_id)
    async with session_factory() as session:
        if not await ProjectsRepository(session).has_document(
            scope.project_id, requested_document_id
        ):
            raise ValueError(
                "Requested statement search document is not linked to the configured project."
            )
        return await StatementIndexService(
            session
        ).search_document_statement_with_source(
            query=query,
            document_id=requested_document_id,
            tool_call_id=tool_call_id,
        )
