"""Project-scoped document discovery for PDF chat tools."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import (
    ProjectDocumentsSourceArtifact,
    ProjectDocumentsToolResult,
)
from app.chat.context.model_document_status import model_document_status
from app.chat.virtual_paths import document_virtual_path
from app.projects.repository import ProjectDocumentToolRow, ProjectsRepository


async def load_project_documents(
    *, session: AsyncSession, project_id: UUID
) -> tuple[list[ProjectDocumentToolRow], bool]:
    """Load documents through the project boundary used by chat tools."""

    projects = ProjectsRepository(session)
    project = await projects.get(project_id)
    if project is None:
        raise ValueError("Configured project does not exist.")

    return await projects.list_document_tool_sources(project_id)


async def list_project_documents_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
) -> tuple[ProjectDocumentsToolResult, ProjectDocumentsSourceArtifact]:
    """Return stored names for reading and IDs for document-scoped searches."""

    async with session_factory() as session:
        documents, truncated = await load_project_documents(
            session=session, project_id=project_id
        )
    model_result: ProjectDocumentsToolResult = {
        "documents": [
            {
                "id": str(document.id),
                "title": document.title,
                "source": "project",
                "reference": document.original_filename,
                "file_path": document_virtual_path(document.id),
            }
            for document in documents
        ],
        "truncated": truncated,
    }
    artifact: ProjectDocumentsSourceArtifact = {
        "documents": [
            {
                "id": str(document.id),
                "title": document.title,
                "status": model_document_status(
                    document.status.value,
                    has_ocr_markdown=document.ocr_revision > 0,
                ),
                "source": "project",
                "reference": document.original_filename,
                "file_path": document_virtual_path(document.id),
            }
            for document in documents
        ],
        "truncated": truncated,
    }
    return model_result, artifact
