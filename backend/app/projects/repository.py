"""Persistence boundary for projects and document membership links.

Methods flush pending writes so callers can observe generated values, but route
and service layers retain ownership of commit and rollback decisions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.models import ChatThread
from app.documents.enums import DocumentStatus, MetadataTaskStatus, RAGIndexingState
from app.documents.exceptions import DocumentFilenameConflictError
from app.documents.models import (
    Document,
    DocumentArtifact,
    DocumentSearchMetadata,
    metadata_task_status_for_read,
)
from app.projects.models import Project, ProjectDocument
from app.projects.snapshots import ProjectDocumentSnapshot

PROJECT_DOCUMENT_TOOL_LIMIT = 500


@dataclass(frozen=True, slots=True)
class ProjectDocumentSummaryRow:
    id: UUID
    title: str
    status: DocumentStatus
    processing_progress_json: dict[str, object] | None
    rag_indexing_state: RAGIndexingState | None
    statement_extraction_task_id: str | None
    statement_extraction_lease_expires_at: datetime | None
    metadata_task_status: MetadataTaskStatus | None = None
    metadata_lease_expires_at: datetime | None = None

    @property
    def metadata_status(self) -> MetadataTaskStatus | None:
        return metadata_task_status_for_read(
            self.metadata_task_status, self.metadata_lease_expires_at
        )


@dataclass(frozen=True, slots=True)
class ProjectDocumentStatusRow:
    id: UUID
    title: str
    status: DocumentStatus
    processing_progress_json: dict[str, object] | None
    rag_indexing_state: RAGIndexingState | None
    statement_extraction_task_id: str | None
    statement_extraction_lease_expires_at: datetime | None
    metadata_task_status: MetadataTaskStatus | None = None
    metadata_lease_expires_at: datetime | None = None

    @property
    def metadata_status(self) -> MetadataTaskStatus | None:
        return metadata_task_status_for_read(
            self.metadata_task_status, self.metadata_lease_expires_at
        )


@dataclass(frozen=True, slots=True)
class ProjectDocumentToolRow:
    """Internal scalar source for the model-facing document discovery tool."""

    id: UUID
    title: str
    original_filename: str
    status: DocumentStatus
    ocr_revision: int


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

    async def list_document_summaries(
        self,
        project_id: UUID,
        *,
        cursor: UUID | None,
        limit: int,
    ) -> tuple[list[ProjectDocumentSummaryRow], UUID | None]:
        """Read a bounded, scalar-only membership page in stable keyset order."""

        cursor_created_at = None
        if cursor is not None:
            cursor_created_at = await self.session.scalar(
                select(ProjectDocument.created_at).where(
                    ProjectDocument.project_id == project_id,
                    ProjectDocument.document_id == cursor,
                )
            )
            if cursor_created_at is None:
                return [], None

        statement = (
            select(
                Document.id,
                Document.title,
                Document.status,
                Document.processing_progress_json,
                Document.rag_indexing_state,
                Document.statement_extraction_task_id,
                Document.statement_extraction_lease_expires_at,
                DocumentSearchMetadata.status.label("metadata_task_status"),
                DocumentSearchMetadata.lease_expires_at,
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .outerjoin(
                DocumentSearchMetadata,
                and_(
                    DocumentSearchMetadata.document_id == Document.id,
                    DocumentSearchMetadata.source_generation_id
                    == Document.pipeline_generation_id,
                    DocumentSearchMetadata.source_revision
                    == DocumentArtifact.ocr_revision,
                ),
            )
            .where(ProjectDocument.project_id == project_id)
        )
        if cursor_created_at is not None and cursor is not None:
            statement = statement.where(
                or_(
                    ProjectDocument.created_at < cursor_created_at,
                    and_(
                        ProjectDocument.created_at == cursor_created_at,
                        ProjectDocument.document_id < cursor,
                    ),
                )
            )
        result = await self.session.execute(
            statement.order_by(
                ProjectDocument.created_at.desc(),
                ProjectDocument.document_id.desc(),
            ).limit(limit + 1)
        )
        rows = [ProjectDocumentSummaryRow(*row) for row in result.all()]
        has_more = len(rows) > limit
        page = rows[:limit]
        next_cursor = page[-1].id if has_more else None
        return page, next_cursor

    async def get_document_statuses(
        self,
        project_id: UUID,
        document_ids: Sequence[UUID],
    ) -> list[ProjectDocumentStatusRow]:
        """Return scalar processing state for project-owned requested IDs only."""

        if not document_ids:
            return []
        result = await self.session.execute(
            select(
                Document.id,
                Document.title,
                Document.status,
                Document.processing_progress_json,
                Document.rag_indexing_state,
                Document.statement_extraction_task_id,
                Document.statement_extraction_lease_expires_at,
                DocumentSearchMetadata.status.label("metadata_task_status"),
                DocumentSearchMetadata.lease_expires_at,
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .outerjoin(
                DocumentSearchMetadata,
                and_(
                    DocumentSearchMetadata.document_id == Document.id,
                    DocumentSearchMetadata.source_generation_id
                    == Document.pipeline_generation_id,
                    DocumentSearchMetadata.source_revision
                    == DocumentArtifact.ocr_revision,
                ),
            )
            .where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id.in_(document_ids),
            )
        )
        rows_by_id = {row.id: ProjectDocumentStatusRow(*row) for row in result.all()}
        return [
            rows_by_id[document_id]
            for document_id in document_ids
            if document_id in rows_by_id
        ]

    async def get_document_summaries(
        self,
        project_id: UUID,
        document_ids: Sequence[UUID],
    ) -> list[ProjectDocumentSummaryRow]:
        """Hydrate requested project-owned document summaries in request order."""

        if not document_ids:
            return []
        result = await self.session.execute(
            select(
                Document.id,
                Document.title,
                Document.status,
                Document.processing_progress_json,
                Document.rag_indexing_state,
                Document.statement_extraction_task_id,
                Document.statement_extraction_lease_expires_at,
                DocumentSearchMetadata.status.label("metadata_task_status"),
                DocumentSearchMetadata.lease_expires_at,
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .outerjoin(
                DocumentSearchMetadata,
                and_(
                    DocumentSearchMetadata.document_id == Document.id,
                    DocumentSearchMetadata.source_generation_id
                    == Document.pipeline_generation_id,
                    DocumentSearchMetadata.source_revision
                    == DocumentArtifact.ocr_revision,
                ),
            )
            .where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id.in_(document_ids),
            )
        )
        rows_by_id = {row.id: ProjectDocumentSummaryRow(*row) for row in result.all()}
        return [
            rows_by_id[document_id]
            for document_id in document_ids
            if document_id in rows_by_id
        ]

    async def list_document_snapshots(
        self, project_id: UUID
    ) -> list[ProjectDocumentSnapshot]:
        """Build app-owned document snapshots for chat context metadata."""
        result = await self.session.execute(
            select(
                Document.id,
                Document.title,
                Document.original_filename,
                Document.status,
                Document.pipeline_generation_id,
                func.coalesce(DocumentArtifact.ocr_revision, 0).label("ocr_revision"),
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(ProjectDocument.project_id == project_id)
            .order_by(
                ProjectDocument.created_at.desc(),
                ProjectDocument.document_id.desc(),
            )
        )
        snapshots: list[ProjectDocumentSnapshot] = []
        for row in result.all():
            status = row.status.value
            snapshots.append(
                ProjectDocumentSnapshot(
                    id=str(row.id),
                    title=row.title,
                    original_filename=row.original_filename,
                    status=status,
                    pipeline_generation_id=str(row.pipeline_generation_id),
                    ocr_revision=row.ocr_revision,
                )
            )
        return snapshots

    async def list_document_tool_sources(
        self,
        project_id: UUID,
    ) -> tuple[list[ProjectDocumentToolRow], bool]:
        """Read at most 500 model-tool rows plus one truncation sentinel row."""

        result = await self.session.execute(
            select(
                Document.id,
                Document.title,
                Document.original_filename,
                Document.status,
                func.coalesce(DocumentArtifact.ocr_revision, 0),
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(ProjectDocument.project_id == project_id)
            .order_by(
                ProjectDocument.created_at.desc(),
                ProjectDocument.document_id.desc(),
            )
            .limit(PROJECT_DOCUMENT_TOOL_LIMIT + 1)
        )
        rows = [ProjectDocumentToolRow(*row) for row in result.all()]
        truncated = len(rows) > PROJECT_DOCUMENT_TOOL_LIMIT
        return rows[:PROJECT_DOCUMENT_TOOL_LIMIT], truncated

    async def list_document_file_page(
        self,
        project_id: UUID,
        *,
        after: UUID | None = None,
        limit: int = 500,
    ) -> list[ProjectDocumentToolRow]:
        """Page stable file identities so virtual ls/grep cover the whole project."""
        statement = (
            select(
                Document.id,
                Document.title,
                Document.original_filename,
                Document.status,
                func.coalesce(DocumentArtifact.ocr_revision, 0),
            )
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(ProjectDocument.project_id == project_id)
            .order_by(Document.id)
            .limit(limit)
        )
        if after is not None:
            statement = statement.where(Document.id > after)
        rows = await self.session.execute(statement)
        return [ProjectDocumentToolRow(*row) for row in rows.all()]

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

    async def add_new_document(self, project_id: UUID, document_id: UUID) -> None:
        """Copy the stored filename into its constrained project membership."""
        self.session.add(
            ProjectDocument(
                project_id=project_id,
                document_id=document_id,
                original_filename=(
                    select(Document.original_filename)
                    .where(Document.id == document_id)
                    .scalar_subquery()
                ),
            )
        )
        try:
            await self.session.flush()
        except IntegrityError as exc:
            # asyncpg exposes the server constraint on the adapted error's cause.
            # Other integrity failures keep their original meaning.
            if (
                getattr(getattr(exc.orig, "__cause__", None), "constraint_name", None)
                == "uq_project_documents_filename"
            ):
                raise DocumentFilenameConflictError() from exc
            raise

    async def remove_document(self, project_id: UUID, document_id: UUID) -> bool:
        """Remove one membership and report whether the link still existed."""

        membership = await self.session.get(
            ProjectDocument,
            (project_id, document_id),
        )
        if membership is None:
            return False
        await self.session.delete(membership)
        await self.session.flush()
        return True
