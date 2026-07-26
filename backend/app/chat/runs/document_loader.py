"""Project document snapshot loading shared across chat run preparation."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot


class ProjectDocumentLoader(Protocol):
    session: AsyncSession

    async def list(self) -> list[ProjectDocumentSnapshot]: ...

    async def document_ids(self) -> Collection[UUID]: ...

    async def documents_by_id(
        self,
    ) -> Mapping[UUID, ProjectDocumentSnapshot]: ...


@dataclass(slots=True)
class CachedProjectDocumentLoader:
    """Cache document snapshots so one turn resolves context from one list."""

    session: AsyncSession
    project_id: UUID
    _documents: list[ProjectDocumentSnapshot] | None = None
    _document_index: dict[UUID, ProjectDocumentSnapshot] | None = None

    async def list(self) -> list[ProjectDocumentSnapshot]:
        if self._documents is None:
            self._documents = await ProjectsRepository(
                self.session
            ).list_document_snapshots(self.project_id)
        return self._documents

    async def document_ids(self) -> Collection[UUID]:
        """Return membership derived from this transaction's cached catalog."""

        return await self._index()

    async def documents_by_id(self) -> Mapping[UUID, ProjectDocumentSnapshot]:
        """Return direct lookup derived from this transaction's cached catalog."""

        return await self._index()

    async def _index(self) -> dict[UUID, ProjectDocumentSnapshot]:
        if self._document_index is None:
            self._document_index = {
                UUID(document.id): document for document in await self.list()
            }
        return self._document_index
