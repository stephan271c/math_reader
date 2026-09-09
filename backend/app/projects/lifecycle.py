"""Coordinated project deletion and document-membership lifecycle operations."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.runs.mutation import ChatMutationAuthority
from app.chat.runs.retained import RetainedChatRunManager
from app.documents.exceptions import DocumentNotFoundError
from app.documents.repositories.documents import DocumentsRepository
from app.projects.exceptions import ProjectNotFoundError
from app.projects.models import Project
from app.projects.repository import ProjectsRepository

logger = logging.getLogger(__name__)


class ProjectLifecycleService:
    """Own destructive project transactions and their process-local coordination.

    The session must be dedicated to this operation: preliminary reads are rolled
    back before quiescence, and mutations are revalidated and committed under chat
    mutation authority. Use the application's shared authority and retained manager
    so non-HTTP callers participate in the same coordination as chat routes.
    """

    def __init__(
        self,
        session: AsyncSession,
        authority: ChatMutationAuthority,
        manager: RetainedChatRunManager,
    ) -> None:
        self._session = session
        self._authority = authority
        self._manager = manager

    async def delete_project(
        self,
        project_id: UUID,
        *,
        checkpoint_history: PdfChatCheckpointHistory,
    ) -> None:
        """Delete owned SQL state, then independently clean each checkpoint namespace."""
        projects = ProjectsRepository(self._session)
        try:
            await self._require_project(projects, project_id)
        finally:
            await self._session.rollback()

        async with self._manager.quiesce_project_deletion(project_id):
            async with self._authority.local_chat_mutation():
                try:
                    self._session.expire_all()
                    projects = ProjectsRepository(self._session)
                    project = await self._require_project(projects, project_id)
                    document_ids = await projects.list_project_document_ids(project_id)
                    thread_ids = await projects.list_project_thread_ids(project_id)
                    await projects.delete(project)
                    # Documents are shared across projects, so only rows orphaned by the
                    # project deletion are removed with their derived metadata.
                    await DocumentsRepository(self._session).delete_orphaned_documents(
                        document_ids
                    )
                    await self._session.commit()
                except BaseException:
                    await self._session.rollback()
                    raise

        # SQL is already committed and the admission gate is released. Isolate
        # cleanup per namespace so one failure cannot roll back or skip later threads.
        for thread_id in thread_ids:
            try:
                await checkpoint_history.delete_thread(thread_id)
            except Exception:
                logger.warning(
                    "Failed to delete LangGraph checkpoint history for chat thread %s "
                    "after project %s was deleted from SQL.",
                    thread_id,
                    project_id,
                )

    async def remove_project_document(
        self, project_id: UUID, document_id: UUID
    ) -> None:
        """Remove one membership, deleting document state only when it is orphaned."""

        projects = ProjectsRepository(self._session)
        try:
            await self._require_project(projects, project_id)
            if not await projects.has_document(project_id, document_id):
                raise DocumentNotFoundError()
        finally:
            await self._session.rollback()

        async with self._manager.quiesce_project(project_id):
            async with self._authority.local_chat_mutation():
                try:
                    self._session.expire_all()
                    projects = ProjectsRepository(self._session)
                    await self._require_project(projects, project_id)
                    documents = DocumentsRepository(self._session)
                    if await documents.lock_for_membership_removal(document_id) is None:
                        raise DocumentNotFoundError()
                    if not await projects.remove_document(project_id, document_id):
                        raise DocumentNotFoundError()
                    await documents.delete_orphaned_documents([document_id])
                    await self._session.commit()
                except BaseException:
                    await self._session.rollback()
                    raise

    @staticmethod
    async def _require_project(
        repository: ProjectsRepository, project_id: UUID
    ) -> Project:
        project = await repository.get(project_id)
        if project is None:
            raise ProjectNotFoundError()
        return project
