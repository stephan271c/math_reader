"""Project document snapshot loading shared across chat run preparation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot


class ProjectDocumentLoader(Protocol):
    session: AsyncSession

    async def list(self) -> list[ProjectDocumentSnapshot]: ...

    async def document_ids(self) -> frozenset[UUID]: ...

    async def documents_by_id(
        self,
    ) -> Mapping[UUID, ProjectDocumentSnapshot]: ...


@dataclass(slots=True)
class CachedProjectDocumentLoader:
    """Cache document snapshots so one turn resolves context from one list."""

    session: AsyncSession
    project_id: UUID
    _documents: list[ProjectDocumentSnapshot] | None = None
    _document_ids: frozenset[UUID] | None = None
    _documents_by_id: dict[UUID, ProjectDocumentSnapshot] | None = None

    async def list(self) -> list[ProjectDocumentSnapshot]:
        if self._documents is None:
            self._documents = await ProjectsRepository(
                self.session
            ).list_document_snapshots(self.project_id)
        return self._documents

    async def document_ids(self) -> frozenset[UUID]:
        """Return membership derived from this transaction's cached catalog."""

        await self._ensure_index()
        assert self._document_ids is not None
        return self._document_ids

    async def documents_by_id(self) -> Mapping[UUID, ProjectDocumentSnapshot]:
        """Return direct lookup derived from this transaction's cached catalog."""

        await self._ensure_index()
        assert self._documents_by_id is not None
        return self._documents_by_id

    async def _ensure_index(self) -> None:
        if self._documents_by_id is not None:
            return
        documents_by_id: dict[UUID, ProjectDocumentSnapshot] = {}
        for document in await self.list():
            documents_by_id[UUID(document.id)] = document
        self._documents_by_id = documents_by_id
        self._document_ids = frozenset(documents_by_id)
