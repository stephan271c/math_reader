from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.projects.repository import ProjectsRepository

PROJECT_DOCUMENT_ACCESS_ERROR = (
    "Requested document is not linked to the configured project."
)


def parse_tool_document_id(document_id: str) -> UUID:
    return UUID(document_id)


async def require_project_document(
    session: AsyncSession,
    *,
    project_id: UUID,
    document_id: str,
) -> UUID:
    requested_document_id = parse_tool_document_id(document_id)
    if not await ProjectsRepository(session).has_document(
        project_id,
        requested_document_id,
    ):
        raise ValueError(PROJECT_DOCUMENT_ACCESS_ERROR)
    return requested_document_id
