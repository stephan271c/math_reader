"""Project-scoped document discovery for PDF chat tools."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.project_scope import ProjectScope
from app.chat.context.model_document_status import model_document_status
from app.chat.context.project_document_context_types import DocumentSummary
from app.documents.models import Document
from app.projects.repository import ProjectsRepository


async def load_project_documents(
    *, session: AsyncSession, project_id: UUID
) -> list[Document]:
    """Load documents through the project boundary used by chat tools."""

    projects = ProjectsRepository(session)
    project = await projects.get(project_id)
    if project is None:
        raise ValueError("Configured project does not exist.")

    return await projects.list_documents(project_id)


async def list_project_documents_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ProjectScope,
) -> list[DocumentSummary]:
    """Return summaries the model can use to choose explicit document ids."""

    async with session_factory() as session:
        documents = await load_project_documents(
            session=session, project_id=scope.project_id
        )
    return [
        DocumentSummary(
            id=str(document.id),
            title=document.title,
            status=model_document_status(
                document.status.value,
                has_ocr_markdown=bool(
                    document.artifact and document.artifact.ocr_markdown_sha256
                ),
            ),
        )
        for document in documents
    ]
