from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.chat import ChatMessage, ChatRun, ChatThread, ThreadDocument
from app.models.document import Document
from app.models.enums import ChatMessageRole, ChatRunStatus, ChatRunType
from app.models.project import ProjectDocument


class ThreadsRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_thread(self, *, project_id: UUID, title: str | None) -> ChatThread:
        thread = ChatThread(project_id=project_id, title=title)
        self.session.add(thread)
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def list_project_threads(self, project_id: UUID) -> list[ChatThread]:
        result = await self.session.scalars(
            select(ChatThread)
            .options(selectinload(ChatThread.document_links))
            .where(ChatThread.project_id == project_id)
            .order_by(ChatThread.created_at.desc())
        )
        return list(result.all())

    async def get_thread(self, thread_id: UUID) -> ChatThread | None:
        return await self.session.scalar(
            select(ChatThread)
            .execution_options(populate_existing=True)
            .options(selectinload(ChatThread.document_links))
            .where(ChatThread.id == thread_id)
        )

    async def list_messages(self, thread_id: UUID) -> list[ChatMessage]:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc())
        )
        return list(result.all())

    async def replace_thread_documents(self, thread_id: UUID, document_ids: Sequence[UUID]) -> None:
        await self.session.execute(delete(ThreadDocument).where(ThreadDocument.thread_id == thread_id))
        for document_id in document_ids:
            self.session.add(ThreadDocument(thread_id=thread_id, document_id=document_id))
        await self.session.flush()

    async def get_effective_documents(self, thread: ChatThread) -> list[UUID]:
        pinned_ids = [link.document_id for link in thread.document_links]
        if pinned_ids:
            return pinned_ids
        result = await self.session.scalars(
            select(ProjectDocument.document_id).where(ProjectDocument.project_id == thread.project_id)
        )
        return list(result.all())

    async def create_message(
        self,
        *,
        thread_id: UUID,
        role: ChatMessageRole,
        content: str,
        selection_payload: dict[str, Any] | None = None,
        selection_context: dict[str, Any] | None = None,
    ) -> ChatMessage:
        message = ChatMessage(
            thread_id=thread_id,
            role=role,
            content=content,
            selection_payload=selection_payload,
            selection_context=selection_context,
        )
        self.session.add(message)
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def create_run(
        self,
        *,
        thread_id: UUID,
        run_type: ChatRunType,
        checkpoint_key: str,
        request_payload: dict[str, Any] | None,
        user_message_id: UUID | None,
    ) -> ChatRun:
        run = ChatRun(
            thread_id=thread_id,
            run_type=run_type,
            status=ChatRunStatus.running,
            checkpoint_key=checkpoint_key,
            request_payload=request_payload,
            user_message_id=user_message_id,
        )
        self.session.add(run)
        await self.session.flush()
        await self.session.refresh(run)
        return run

    async def attach_assistant_message(self, run: ChatRun, assistant_message_id: UUID) -> ChatRun:
        run.assistant_message_id = assistant_message_id
        run.status = ChatRunStatus.completed
        await self.session.flush()
        await self.session.refresh(run)
        return run

    async def fail_run(self, run: ChatRun, error_text: str) -> ChatRun:
        run.status = ChatRunStatus.failed
        run.error_text = error_text
        await self.session.flush()
        await self.session.refresh(run)
        return run

    async def get_run(self, run_id: UUID) -> ChatRun | None:
        return await self.session.scalar(
            select(ChatRun)
            .options(selectinload(ChatRun.thread))
            .where(ChatRun.id == run_id)
        )

    async def get_documents_for_thread(self, thread: ChatThread) -> list[Document]:
        document_ids = await self.get_effective_documents(thread)
        if not document_ids:
            return []
        result = await self.session.scalars(select(Document).where(Document.id.in_(document_ids)))
        return list(result.all())
