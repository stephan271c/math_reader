from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.chat import ChatThread, ThreadDocument
from app.models.document import Document
from app.models.project import Project, ProjectDocument


class ProjectsRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, *, name: str, description: str | None) -> Project:
        project = Project(name=name, description=description)
        self.session.add(project)
        await self.session.flush()
        await self.session.refresh(project)
        return project

    async def list(self) -> list[Project]:
        result = await self.session.scalars(select(Project).order_by(Project.created_at.desc()))
        return list(result.all())

    async def get(self, project_id: UUID) -> Project | None:
        return await self.session.get(Project, project_id)

    async def get_with_documents(self, project_id: UUID) -> Project | None:
        result = await self.session.scalar(
            select(Project)
            .options(selectinload(Project.document_links).selectinload(ProjectDocument.document))
            .where(Project.id == project_id)
        )
        return result

    async def update(self, project: Project, *, name: str | None, description: str | None) -> Project:
        if name is not None:
            project.name = name
        if description is not None:
            project.description = description
        await self.session.flush()
        await self.session.refresh(project)
        return project

    async def list_documents(self, project_id: UUID) -> list[Document]:
        result = await self.session.scalars(
            select(Document)
            .options(selectinload(Document.project_links), selectinload(Document.artifact))
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .where(ProjectDocument.project_id == project_id)
            .order_by(Document.created_at.desc())
        )
        return list(result.all())

    async def add_documents(self, project_id: UUID, document_ids: Sequence[UUID]) -> None:
        existing = await self.session.scalars(
            select(ProjectDocument.document_id).where(ProjectDocument.project_id == project_id)
        )
        existing_ids = set(existing.all())
        for document_id in document_ids:
            if document_id in existing_ids:
                continue
            self.session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        await self.session.flush()

    async def remove_document(self, project_id: UUID, document_id: UUID) -> None:
        await self.session.execute(
            delete(ThreadDocument).where(
                ThreadDocument.document_id == document_id,
                ThreadDocument.thread_id.in_(
                    select(ChatThread.id).where(ChatThread.project_id == project_id)
                ),
            )
        )
        await self.session.execute(
            delete(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
        )
        await self.session.flush()
