from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.conninfo import make_conninfo
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.agent.checkpoint_retention as retention_module
from app.chat.agent.checkpoint_retention import LangGraphCheckpointRetentionService
from app.chat.agent.runtime_config import PDF_CHAT_CHECKPOINT_NS
from app.chat.models import ChatThread
from app.chat.runs.mutation import ChatMutationAuthority
from tests.app.factories import AppTestFactory


pytestmark = pytest.mark.postgres
_TABLES = ("checkpoints", "checkpoint_writes", "checkpoint_blobs")


def _checkpointer_conninfo(postgres_database) -> str:
    return make_conninfo(
        postgres_database.url.set(drivername="postgresql").render_as_string(
            hide_password=False
        ),
        options=f"-c search_path={postgres_database.schema},public",
    )


@pytest.fixture(autouse=True)
async def _reset_framework_tables(postgres_database):
    # The application's per-test reset excludes externally owned saver tables.
    # This schema belongs to the explicit disposable PostgreSQL test database.
    async with AsyncPostgresSaver.from_conn_string(
        _checkpointer_conninfo(postgres_database)
    ) as saver:
        await saver.setup()
    factory = async_sessionmaker(postgres_database.engine)
    async with factory() as session, session.begin():
        await session.execute(
            text("TRUNCATE checkpoints, checkpoint_writes, checkpoint_blobs")
        )
    try:
        yield
    finally:
        async with factory() as session, session.begin():
            await session.execute(
                text("TRUNCATE checkpoints, checkpoint_writes, checkpoint_blobs")
            )


async def _seed_checkpoint(
    saver: AsyncPostgresSaver,
    thread_key: str,
    *,
    namespace: str = "",
    parent: RunnableConfig | None = None,
) -> RunnableConfig:
    checkpoint = empty_checkpoint()
    checkpoint["ts"] = "2020-01-01T00:00:00+00:00"
    checkpoint["channel_values"] = {"value": [thread_key]}
    checkpoint["channel_versions"] = {"value": "1"}
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_key, "checkpoint_ns": namespace}
    }
    saved = await saver.aput(parent or config, checkpoint, {}, {"value": "1"})
    await saver.aput_writes(saved, [("value", "pending delta")], "task")
    return saved


async def _rows(session: AsyncSession, thread_key: str) -> dict[str, list[tuple]]:
    rows = {}
    for table in _TABLES:
        result = await session.execute(
            text(f"SELECT * FROM {table} WHERE thread_id = :key"),
            {"key": thread_key},
        )
        rows[table] = sorted((tuple(row) for row in result), key=repr)
    return rows


async def test_orphan_cleanup_is_bounded_and_preserves_complete_live_threads(
    postgres_database,
) -> None:
    factory = async_sessionmaker(postgres_database.engine, expire_on_commit=False)
    app_factory = AppTestFactory(factory)
    _, live_id = await app_factory.create_thread(title="Live conversation")
    _, fork_id = await app_factory.create_thread(title="Independent fork")
    live_keys = [f"{PDF_CHAT_CHECKPOINT_NS}:{value}" for value in (live_id, fork_id)]
    orphan_keys = sorted(f"{PDF_CHAT_CHECKPOINT_NS}:{uuid4()}" for _ in range(3))
    other_keys = [f"processing:{uuid4()}", f"{PDF_CHAT_CHECKPOINT_NS}:malformed"]
    conninfo = _checkpointer_conninfo(postgres_database)

    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        await saver.setup()
        for key in live_keys + orphan_keys + other_keys:
            root = await _seed_checkpoint(saver, key)
            # Include an abandoned sibling and subagent namespace. Their age,
            # ancestry and pending writes must not affect live retention.
            await _seed_checkpoint(saver, key, parent=root)
            await _seed_checkpoint(saver, key, parent=root)
            await _seed_checkpoint(saver, key, namespace="worker:subagent")

        async with factory() as session:
            preserved = {
                key: await _rows(session, key) for key in live_keys + other_keys
            }

        native_delete = AsyncMock(wraps=saver.adelete_thread)
        saver.adelete_thread = native_delete
        service = LangGraphCheckpointRetentionService(
            factory,
            checkpointer=saver,
            mutation_authority=ChatMutationAuthority(factory),
        )
        first = await service.cleanup_orphans(batch_size=2)
        assert first.candidates_scanned == first.orphan_threads_deleted == 2
        assert first.failed_threads == 0
        assert [call.args[0] for call in native_delete.await_args_list] == orphan_keys[
            :2
        ]
        async with factory() as session:
            for key in orphan_keys[:2]:
                assert all(not rows for rows in (await _rows(session, key)).values())
            assert all((await _rows(session, orphan_keys[2])).values())
            for key, expected in preserved.items():
                assert await _rows(session, key) == expected

        second = await service.cleanup_orphans(batch_size=2)
        assert second.candidates_scanned == second.orphan_threads_deleted == 1
        assert second.failed_threads == 0
        assert [call.args[0] for call in native_delete.await_args_list] == orphan_keys

    # Saver reopen does not need cleanup to reconstruct retained checkpoints.
    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        for key in live_keys:
            retained = [
                item async for item in saver.alist({"configurable": {"thread_id": key}})
            ]
            assert len(retained) == 4
            assert all(
                item.checkpoint["channel_values"]["value"] == [key] for item in retained
            )


async def test_orphan_cleanup_finds_dangling_writes_and_blobs_without_checkpoints(
    postgres_database,
) -> None:
    factory = async_sessionmaker(postgres_database.engine, expire_on_commit=False)
    keys = [f"{PDF_CHAT_CHECKPOINT_NS}:{uuid4()}" for _ in range(2)]
    async with AsyncPostgresSaver.from_conn_string(
        _checkpointer_conninfo(postgres_database)
    ) as saver:
        await saver.setup()
        for key in keys:
            await _seed_checkpoint(saver, key)
        async with factory() as session, session.begin():
            # Simulate interrupted external cleanup leaving only one physical
            # table for each orphan. No timestamp or payload reconstruction exists.
            for key, retained_table in zip(
                keys, ("checkpoint_writes", "checkpoint_blobs")
            ):
                for table in _TABLES:
                    if table != retained_table:
                        await session.execute(
                            text(f"DELETE FROM {table} WHERE thread_id = :key"),
                            {"key": key},
                        )
        service = LangGraphCheckpointRetentionService(
            factory,
            checkpointer=saver,
            mutation_authority=ChatMutationAuthority(factory),
        )
        result = await service.cleanup_orphans(batch_size=5)
        assert result.candidates_scanned == result.orphan_threads_deleted == 2
        assert result.failed_threads == 0
        async with factory() as session:
            for key in keys:
                assert all(not rows for rows in (await _rows(session, key)).values())


async def test_orphan_cleanup_rechecks_fork_ownership_after_waiting_for_mutation(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = async_sessionmaker(postgres_database.engine, expire_on_commit=False)
    project_id, _ = await AppTestFactory(factory).create_thread(title="Source")
    fork_id = uuid4()
    key = f"{PDF_CHAT_CHECKPOINT_NS}:{fork_id}"
    authority = ChatMutationAuthority(factory)
    candidates_selected = asyncio.Event()
    select_candidates = retention_module._select_orphan_thread_keys

    async def observe_candidates(session, *, limit):
        candidates = await select_candidates(session, limit=limit)
        assert candidates == (key,)
        candidates_selected.set()
        return candidates

    monkeypatch.setattr(
        retention_module, "_select_orphan_thread_keys", observe_candidates
    )
    async with AsyncPostgresSaver.from_conn_string(
        _checkpointer_conninfo(postgres_database)
    ) as saver:
        await saver.setup()
        service = LangGraphCheckpointRetentionService(
            factory, checkpointer=saver, mutation_authority=authority
        )
        async with authority.local_chat_mutation():
            config = await _seed_checkpoint(saver, key)
            cleanup = asyncio.create_task(service.cleanup_orphans(batch_size=2))
            try:
                await asyncio.wait_for(candidates_selected.wait(), timeout=5)
                assert not cleanup.done()
                async with factory() as session, session.begin():
                    session.add(
                        ChatThread(id=fork_id, project_id=project_id, title="Fork")
                    )
            except BaseException:
                cleanup.cancel()
                await asyncio.gather(cleanup, return_exceptions=True)
                raise
        result = await asyncio.wait_for(cleanup, timeout=5)
        assert result.candidates_scanned == 1
        assert result.orphan_threads_deleted == result.failed_threads == 0
        assert await saver.aget_tuple(config) is not None


async def test_orphan_cleanup_attempts_each_candidate_once_and_isolates_failure(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = async_sessionmaker(postgres_database.engine, expire_on_commit=False)
    keys = sorted(f"{PDF_CHAT_CHECKPOINT_NS}:{uuid4()}" for _ in range(2))
    async with AsyncPostgresSaver.from_conn_string(
        _checkpointer_conninfo(postgres_database)
    ) as saver:
        await saver.setup()
        for key in keys:
            await _seed_checkpoint(saver, key)
        delete = saver.adelete_thread
        attempts = []

        async def fail_first(key):
            attempts.append(key)
            if key == keys[0]:
                raise RuntimeError("checkpoint database unavailable")
            await delete(key)

        monkeypatch.setattr(saver, "adelete_thread", fail_first)
        service = LangGraphCheckpointRetentionService(
            factory,
            checkpointer=saver,
            mutation_authority=ChatMutationAuthority(factory),
        )
        result = await service.cleanup_orphans(batch_size=2)
        assert attempts == keys
        assert result.candidates_scanned == 2
        assert result.orphan_threads_deleted == result.failed_threads == 1
        async with factory() as session:
            assert all((await _rows(session, keys[0])).values())
            assert all(not rows for rows in (await _rows(session, keys[1])).values())
