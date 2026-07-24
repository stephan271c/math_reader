"""Persistence boundary for projects and document membership links.

Methods flush pending writes so callers can observe generated values, but route
and service layers retain ownership of commit and rollback decisions.
"""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.chat.models import ChatThread
from app.documents.models import Document, DocumentArtifact
from app.projects.models import Project, ProjectDocument
from app.projects.snapshots import ProjectDocumentSnapshot


class ProjectsRepository:
    """Session-scoped project repository for metadata and membership queries."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, *, name: str) -> Project:
        project = Project(name=name)
        self.session.add(project)
        await self.session.flush()
        await self.session.refresh(project)
        return project

    async def get_by_name(self, name: str) -> Project | None:
        result = await self.session.scalar(select(Project).where(Project.name == name))
        return result

    async def list(self) -> list[Project]:
        result = await self.session.scalars(
            select(Project).order_by(Project.created_at.desc())
        )
        return list(result.all())

    async def get(self, project_id: UUID) -> Project | None:
        return await self.session.get(Project, project_id)

    async def list_project_document_ids(self, project_id: UUID) -> list[UUID]:
        result = await self.session.scalars(
            select(ProjectDocument.document_id).where(
                ProjectDocument.project_id == project_id
            )
        )
        return list(result.all())

    async def list_project_thread_ids(self, project_id: UUID) -> list[UUID]:
        result = await self.session.scalars(
            select(ChatThread.id).where(ChatThread.project_id == project_id)
        )
        return list(result.all())

    async def update(self, project: Project, *, name: str | None) -> Project:
        if name is not None:
            project.name = name
        await self.session.flush()
        await self.session.refresh(project)
        return project

    async def delete(self, project: Project) -> None:
        """Delete the project row; callers handle shared document cleanup."""
        await self.session.delete(project)
        await self.session.flush()

    async def list_documents(self, project_id: UUID) -> list[Document]:
        result = await self.session.scalars(
            select(Document)
            .options(
                selectinload(Document.project_links),
                selectinload(Document.artifact).load_only(
                    DocumentArtifact.ocr_markdown_sha256
                ),
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .where(ProjectDocument.project_id == project_id)
            .order_by(Document.created_at.desc())
        )
        return list(result.all())

    async def list_document_snapshots(
        self, project_id: UUID
    ) -> list[ProjectDocumentSnapshot]:
        """Build app-owned document snapshots for chat context metadata."""
        result = await self.session.execute(
            select(
                Document.id,
                Document.title,
                Document.status,
                Document.checksum_sha256,
                DocumentArtifact.source_pdf_sha256,
                DocumentArtifact.ocr_markdown_sha256,
                DocumentArtifact.ocr_blocks_sha256,
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(ProjectDocument.project_id == project_id)
            .order_by(Document.created_at.desc())
        )
        snapshots: list[ProjectDocumentSnapshot] = []
        for row in result.all():
            status = row.status.value
            snapshots.append(
                ProjectDocumentSnapshot(
                    id=str(row.id),
                    title=row.title,
                    status=status,
                    checksum_sha256=row.checksum_sha256,
                    source_pdf_sha256=row.source_pdf_sha256,
                    ocr_markdown_sha256=row.ocr_markdown_sha256,
                    ocr_blocks_sha256=row.ocr_blocks_sha256,
                )
            )
        return snapshots

    async def has_document(self, project_id: UUID, document_id: UUID) -> bool:
        result = await self.session.scalar(
            select(ProjectDocument.document_id)
            .where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
            .limit(1)
        )
        return result is not None

    async def add_documents(
        self, project_id: UUID, document_ids: Sequence[UUID]
    ) -> None:
        """Idempotently link arbitrary existing documents to a project."""
        existing = await self.session.scalars(
            select(ProjectDocument.document_id).where(
                ProjectDocument.project_id == project_id
            )
        )
        existing_ids = set(existing.all())
        for document_id in document_ids:
            if document_id in existing_ids:
                continue
            self.session.add(
                ProjectDocument(project_id=project_id, document_id=document_id)
            )
            existing_ids.add(document_id)
        await self.session.flush()

    async def add_new_document(self, project_id: UUID, document_id: UUID) -> None:
        """Link a guaranteed-new document, letting the composite key guard misuse."""
        self.session.add(
            ProjectDocument(project_id=project_id, document_id=document_id)
        )
        await self.session.flush()

    async def remove_document(self, project_id: UUID, document_id: UUID) -> None:
        """Remove one membership link; callers decide any orphan cleanup policy."""
        await self.session.execute(
            delete(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
        )
        await self.session.flush()
