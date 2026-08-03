from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.repository import ChatRepository
from app.chat.runs.mutation import ChatMutationAuthority
from app.chat.runs.service import ChatRunService
from tests.app.chat_request_helpers import (
    chat_submit_command,
    checkpoint_history_dependency,
)
from tests.app.factories import AppTestFactory


async def test_local_chat_mutation_authority_is_global_across_threads(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    authority = ChatMutationAuthority(session_factory)
    _, first_thread_id = await app_factory.create_thread()
    _, second_thread_id = await app_factory.create_thread()
    first_acquired = asyncio.Event()
    release_first = asyncio.Event()
    second_acquired = asyncio.Event()
    order: list[UUID] = []

    async def mutate(thread_id: UUID, acquired: asyncio.Event) -> None:
        async with authority.local_chat_mutation():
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
        await authority.shutdown()

    assert order == [first_thread_id, second_thread_id]


async def test_prepare_stream_commits_service_prepared_run_without_identity_read(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    authority = ChatMutationAuthority(session_factory)
    _, thread_id = await app_factory.create_thread()
    select_statements: list[str] = []
    select_count_after_preparation: int | None = None
    engine = session_factory.kw["bind"]

    def capture_selects(
        _connection,
        _cursor,
        statement: str,
        _parameters,
        _context,
        _executemany,
    ) -> None:
        if statement.lstrip().upper().startswith("SELECT"):
            select_statements.append(statement)

    async def prepare(session: AsyncSession):
        nonlocal select_count_after_preparation
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Committed without an identity reread"),
        )
        select_count_after_preparation = len(select_statements)
        return prepared

    event.listen(engine.sync_engine, "before_cursor_execute", capture_selects)
    try:
        prepared = await authority.prepare_stream(
            thread_id=thread_id,
            prepare=prepare,
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_selects)
        await authority.shutdown()

    assert select_count_after_preparation is not None
    assert len(select_statements) == select_count_after_preparation
    async with session_factory() as session:
        assert (
            await ChatRepository(session).get_message(
                thread_id,
                prepared.human_message_id,
            )
            is not None
        )


async def test_prepare_stream_exception_rolls_back_and_releases_mutex(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    authority = ChatMutationAuthority(session_factory)
    _, thread_id = await app_factory.create_thread()
    prepared_message_id: UUID | None = None

    async def fail_after_preparation(session: AsyncSession):
        nonlocal prepared_message_id
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Must roll back"),
        )
        prepared_message_id = prepared.human_message_id
        raise RuntimeError("preparation failed")

    with pytest.raises(RuntimeError, match="preparation failed"):
        await authority.prepare_stream(
            thread_id=thread_id,
            prepare=fail_after_preparation,
        )

    async with asyncio.timeout(1):
        async with authority.local_chat_mutation():
            pass
    await authority.shutdown()

    assert prepared_message_id is not None
    async with session_factory() as session:
        assert (
            await ChatRepository(session).get_message(thread_id, prepared_message_id)
            is None
        )


async def test_prepare_stream_rejects_service_result_for_different_thread_before_commit(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    authority = ChatMutationAuthority(session_factory)
    _, requested_thread_id = await app_factory.create_thread()
    _, prepared_thread_id = await app_factory.create_thread()
    prepared_message_id: UUID | None = None

    async def prepare_other_thread(session: AsyncSession):
        nonlocal prepared_message_id
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
        ).prepare_new_run_for_streaming(
            thread_id=prepared_thread_id,
            payload=chat_submit_command(message="Wrong requested thread"),
        )
        prepared_message_id = prepared.human_message_id
        return prepared

    with pytest.raises(RuntimeError, match="changed thread identity"):
        await authority.prepare_stream(
            thread_id=requested_thread_id,
            prepare=prepare_other_thread,
        )
    await authority.shutdown()

    assert prepared_message_id is not None
    async with session_factory() as session:
        assert (
            await ChatRepository(session).get_message(
                prepared_thread_id,
                prepared_message_id,
            )
            is None
        )
