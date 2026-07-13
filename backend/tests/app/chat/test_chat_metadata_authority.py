from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import PdfChatContextBaseline
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.coordinator import ThreadRunCoordinator
from tests.app.factories import AppTestFactory


def _empty_baseline() -> PdfChatContextBaseline:
    return PdfChatContextBaseline(
        schema_version=1,
        project_documents={
            "total_count": 0,
            "rendered_count": 0,
            "truncated": False,
            "items": [],
        },
        project_document_snapshots=(),
        initial_current_pdf_name="Admission.pdf",
        initial_current_pdf_document_id="admission-document",
        initial_current_pdf_page=None,
    )


async def test_workspace_and_admission_metadata_writers_serialize_locally(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {"retained": {"unrelated": True}}
        await session.commit()
    coordinator = ThreadRunCoordinator(session_factory)
    workspace_staged = asyncio.Event()
    release_workspace = asyncio.Event()
    admission_loaded_stale_row = asyncio.Event()
    admission_acquired_authority = asyncio.Event()

    async def write_workspace() -> None:
        async with coordinator.local_chat_mutation():
            async with session_factory() as session:
                await ChatRepository(session).update_thread_workspace_state(
                    thread_id,
                    open_document_ids=[],
                    active_document_id=None,
                    page_by_document_id={},
                )
                workspace_staged.set()
                await release_workspace.wait()
                await session.commit()

    async def write_admission() -> None:
        async with session_factory() as session:
            repository = ChatRepository(session)
            stale = await repository.get_thread_basic(thread_id)
            assert stale is not None
            assert stale.metadata_json == {"retained": {"unrelated": True}}
            admission_loaded_stale_row.set()
            async with coordinator.local_chat_mutation():
                admission_acquired_authority.set()
                thread = await repository.reload_thread_for_metadata_mutation(thread_id)
                assert thread is stale
                repository.set_thread_current_pdf_state_if_changed(
                    thread,
                    current_pdf=CurrentPdfContext(
                        name="Admission.pdf",
                        document_id="admission-document",
                    ),
                )
                repository.set_thread_context_baseline(
                    thread,
                    baseline=_empty_baseline(),
                )
                await session.commit()

    workspace_task = asyncio.create_task(write_workspace())
    admission_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(workspace_staged.wait(), timeout=1)
        admission_task = asyncio.create_task(write_admission())
        await asyncio.wait_for(admission_loaded_stale_row.wait(), timeout=1)
        await asyncio.sleep(0)
        assert not admission_acquired_authority.is_set()

        release_workspace.set()
        await asyncio.gather(workspace_task, admission_task)
    finally:
        release_workspace.set()
        tasks = [workspace_task]
        if admission_task is not None:
            tasks.append(admission_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await coordinator.shutdown()

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)
    assert persisted is not None
    assert persisted.metadata_json == {
        "retained": {"unrelated": True},
        "thread_workspace_state": {
            "schema_version": 1,
            "open_document_ids": [],
            "active_document_id": None,
            "page_by_document_id": {},
        },
        "current_pdf_state": {
            "name": "Admission.pdf",
            "document_id": "admission-document",
            "page": None,
        },
        "context_baseline": _empty_baseline().to_metadata(),
    }


async def test_local_chat_mutation_authority_is_global_across_threads(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    coordinator = ThreadRunCoordinator(session_factory)
    _, first_thread_id = await app_factory.create_thread()
    _, second_thread_id = await app_factory.create_thread()
    first_acquired = asyncio.Event()
    release_first = asyncio.Event()
    second_acquired = asyncio.Event()
    order: list[UUID] = []

    async def mutate(thread_id: UUID, acquired: asyncio.Event) -> None:
        async with coordinator.local_chat_mutation():
            order.append(thread_id)
            acquired.set()
            if thread_id == first_thread_id:
                await release_first.wait()

    first_task = asyncio.create_task(mutate(first_thread_id, first_acquired))
    second_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(first_acquired.wait(), timeout=1)
        second_task = asyncio.create_task(mutate(second_thread_id, second_acquired))
        await asyncio.sleep(0)
        assert not second_acquired.is_set()

        release_first.set()
        await asyncio.gather(first_task, second_task)
    finally:
        release_first.set()
        tasks = [first_task]
        if second_task is not None:
            tasks.append(second_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await coordinator.shutdown()

    assert order == [first_thread_id, second_thread_id]
