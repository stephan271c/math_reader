"""Project membership gate for document-specific chat tools.

Tools call this before document reads, retrieval filters, or statement lookup so
raw document ids cannot escape the configured project boundary.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.tool.errors import ModelToolInputError
from app.projects.repository import ProjectsRepository

PROJECT_DOCUMENT_ACCESS_ERROR = (
    "Requested document is not linked to the configured project."
)


async def require_project_document(
    session: AsyncSession,
    *,
    project_id: UUID,
    document_id: str,
) -> UUID:
    """Validate that a requested document belongs to the active project."""

    try:
        requested_document_id = UUID(document_id)
    except ValueError as exc:
        raise ModelToolInputError(
            "document_id must be a valid UUID from the project document list."
        ) from exc
    if not await ProjectsRepository(session).has_document(
        project_id,
        requested_document_id,
    ):
        raise ModelToolInputError(PROJECT_DOCUMENT_ACCESS_ERROR)
    return requested_document_id
