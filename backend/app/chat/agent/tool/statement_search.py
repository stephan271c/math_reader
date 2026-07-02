"""Document-local statement lookup for PDF chat tools.

Statement names are matched by the statement index; this tool is not a semantic
retrieval fallback for arbitrary prose queries.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.project_scope import ProjectScope
from app.chat.agent.tool.document_access import require_project_document
from app.statement_index.service import StatementIndexService
from app.statement_index.types import (
    StatementSearchResult,
    StatementSearchSourceArtifact,
)


async def statement_search_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ProjectScope,
    query: str,
    document_id: str,
    tool_call_id: str | None = None,
) -> tuple[StatementSearchResult, StatementSearchSourceArtifact] | None:
    """Search one project-authorized document for a named statement."""

    async with session_factory() as session:
        requested_document_id = await require_project_document(
            session,
            project_id=scope.project_id,
            document_id=document_id,
        )
        return await StatementIndexService(
            session
        ).search_document_statement_with_source(
            query=query,
            document_id=requested_document_id,
            tool_call_id=tool_call_id,
        )
