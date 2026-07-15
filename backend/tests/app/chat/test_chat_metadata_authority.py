from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.runs.coordinator import ThreadRunCoordinator
from tests.app.factories import AppTestFactory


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
