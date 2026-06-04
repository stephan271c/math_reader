from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.chat.context.project_document_context_types import (
    PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS,
)
from app.chat.models import ChatThread
from app.documents.models import Document, DocumentArtifact
from app.projects.models import Project, ProjectDocument

OCR_READY_STATUSES = {
    "ocr_ready",
    "statements_pending",
    "statements_ready",
    "indexing_pending",
    "chunks_pending",
    "indexed",
    "indexing_failed",
    "statement_failed",
}

PROJECT_DOCUMENT_SNAPSHOT_TEXT_METADATA_KEYS = ("title", "status")
PROJECT_DOCUMENT_SNAPSHOT_COMPARISON_KEYS = (
    *PROJECT_DOCUMENT_SNAPSHOT_TEXT_METADATA_KEYS,
    *PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS,
)


def coerce_project_document_baseline_snapshot_metadata(
    value: object,
) -> dict[str, Any] | None:
    """Tolerant old-baseline snapshot parser, not canonical event metadata."""
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    snapshot: dict[str, Any] = {"id": value["id"]}
    for key in PROJECT_DOCUMENT_SNAPSHOT_TEXT_METADATA_KEYS:
        candidate = value.get(key)
        if isinstance(candidate, str):
            snapshot[key] = candidate
    for key in PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS:
        if key not in value:
            continue
        candidate = value.get(key)
        if isinstance(candidate, str) or candidate is None:
            snapshot[key] = candidate
    return snapshot


@dataclass(frozen=True, slots=True)
class ProjectDocumentSnapshot:
    id: str
    title: str
    status: str
    has_ocr: bool
    checksum_sha256: str | None
    source_pdf_sha256: str | None
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None

    def as_metadata(self) -> dict[str, str | None]:
        metadata: dict[str, str | None] = {"id": self.id}
        for key in PROJECT_DOCUMENT_SNAPSHOT_TEXT_METADATA_KEYS:
            metadata[key] = getattr(self, key)
        for key in PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS:
            metadata[key] = getattr(self, key)
        return metadata


class ProjectsRepository:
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
        return [UUID(str(document_id)) for document_id in result.all()]

    async def list_project_thread_ids(self, project_id: UUID) -> list[UUID]:
        result = await self.session.scalars(
            select(ChatThread.id).where(ChatThread.project_id == project_id)
        )
        return [UUID(str(thread_id)) for thread_id in result.all()]

    async def get_with_documents(self, project_id: UUID) -> Project | None:
        result = await self.session.scalar(
            select(Project)
            .options(
                selectinload(Project.document_links).selectinload(
                    ProjectDocument.document
                )
            )
            .where(Project.id == project_id)
        )
        return result

    async def update(self, project: Project, *, name: str | None) -> Project:
        if name is not None:
            project.name = name
        await self.session.flush()
        await self.session.refresh(project)
        return project

    async def delete(self, project: Project) -> None:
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
                    has_ocr=bool(row.ocr_markdown_sha256)
                    or status in OCR_READY_STATUSES,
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
        await self.session.flush()

    async def remove_document(self, project_id: UUID, document_id: UUID) -> None:
        await self.session.execute(
            delete(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
        )
        await self.session.flush()
