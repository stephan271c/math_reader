from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
from uuid import UUID, uuid4

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.conninfo import make_conninfo
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.checkpoint_retention import (
    LangGraphCheckpointRetentionService,
)
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_CHECKPOINT_KIND_METADATA_KEY,
    CHAT_HUMAN_MESSAGE_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.runs.mutation import ChatMutationAuthority
from tests.app.factories import AppTestFactory


pytestmark = pytest.mark.postgres


def _factory(postgres_database) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(postgres_database.engine, expire_on_commit=False)


def _checkpointer_conninfo(postgres_database) -> str:
    return make_conninfo(
        postgres_database.url.set(drivername="postgresql").render_as_string(
            hide_password=False
        ),
        options=f"-c search_path={postgres_database.schema},public",
    )


async def _insert_checkpoint(
    session: AsyncSession,
    *,
    thread_id: UUID,
    checkpoint_id: str,
    parent_checkpoint_id: str | None,
    activity_at: datetime,
    turn_id: UUID,
    producer_id: UUID | None = None,
    human_id: UUID | None = None,
    channel_versions: dict[str, str] | None = None,
) -> None:
    metadata: dict[str, str] = {
        CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
        PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        CHAT_TURN_ID_METADATA_KEY: str(turn_id),
    }
    if human_id is not None:
        metadata.update(
            {
                CHAT_CHECKPOINT_KIND_METADATA_KEY: PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
                CHAT_HUMAN_MESSAGE_ID_METADATA_KEY: str(human_id),
            }
        )
    else:
        assert producer_id is not None
        metadata[CHAT_ASSISTANT_RUN_ID_METADATA_KEY] = str(producer_id)
    checkpoint = {
        "id": checkpoint_id,
        "ts": activity_at.isoformat(),
        "channel_versions": channel_versions or {},
    }
    await session.execute(
        text(
            """
            INSERT INTO checkpoints (
                thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                checkpoint, metadata
            ) VALUES (
                :thread_key, '', :checkpoint_id, :parent_checkpoint_id,
                CAST(:checkpoint AS JSONB), CAST(:metadata AS JSONB)
            )
            """
        ),
        {
            "thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": parent_checkpoint_id,
            "checkpoint": json.dumps(checkpoint),
            "metadata": json.dumps(metadata),
        },
    )


async def _namespace_rows(
    session: AsyncSession,
    table: str,
    thread_id: UUID,
) -> list[tuple[object, ...]]:
    assert table in {"checkpoints", "checkpoint_writes", "checkpoint_blobs"}
    result = await session.execute(
        text(f"SELECT * FROM {table} WHERE thread_id = :thread_key"),
        {"thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"},
    )
    return [tuple(row) for row in result]


async def test_postgres_retention_deletes_exact_live_branch_and_orphan_namespace(
    postgres_database,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    _, live_thread_id = await app_factory.create_thread(title="Live retention")
    orphan_thread_id = uuid4()
    recent_orphan_thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    canonical_id = uuid4()
    failed_id = uuid4()
    old = datetime(2026, 7, 1, tzinfo=UTC)
    cutoff = old + timedelta(days=31)

    async with AsyncPostgresSaver.from_conn_string(
        _checkpointer_conninfo(postgres_database)
    ) as checkpointer:
        await checkpointer.setup()

    async with factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=live_thread_id,
                    role=ChatMessageRole.human,
                    parts_json={"parts": []},
                    search_text="question",
                    canonical_index=0,
                    input_checkpoint_id="input",
                    turn_id=turn_id,
                ),
                ChatMessage(
                    id=canonical_id,
                    thread_id=live_thread_id,
                    role=ChatMessageRole.ai,
                    parts_json={"parts": []},
                    search_text="answer",
                    canonical_index=1,
                    metadata_json={"checkpoint_id": "canonical"},
                    turn_id=turn_id,
                ),
            ]
        )
        await _insert_checkpoint(
            session,
            thread_id=live_thread_id,
            checkpoint_id="input",
            parent_checkpoint_id=PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
            activity_at=old,
            turn_id=turn_id,
            human_id=human_id,
        )
        await _insert_checkpoint(
            session,
            thread_id=live_thread_id,
            checkpoint_id="canonical",
            parent_checkpoint_id="input",
            activity_at=old,
            turn_id=turn_id,
            producer_id=canonical_id,
            channel_versions={"messages": "shared"},
        )
        await _insert_checkpoint(
            session,
            thread_id=live_thread_id,
            checkpoint_id="failed",
            parent_checkpoint_id="input",
            activity_at=old,
            turn_id=turn_id,
            producer_id=failed_id,
            channel_versions={"messages": "shared", "scratch": "failed-only"},
        )
        await session.execute(
            text(
                """
                INSERT INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, type, blob)
                VALUES
                    (:thread_key, '', 'messages', 'shared', 'bytes', :blob),
                    (:thread_key, '', 'scratch', 'failed-only', 'bytes', :blob)
                """
            ),
            {
                "thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{live_thread_id}",
                "blob": b"value",
            },
        )
        await session.execute(
            text(
                """
                INSERT INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                     channel, type, blob)
                VALUES (:thread_key, '', 'failed', 'task', 0, 'messages',
                        'bytes', :blob)
                """
            ),
            {
                "thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{live_thread_id}",
                "blob": b"pending",
            },
        )
        for thread_id, activity_at in (
            (orphan_thread_id, old),
            (recent_orphan_thread_id, cutoff + timedelta(seconds=1)),
        ):
            await _insert_checkpoint(
                session,
                thread_id=thread_id,
                checkpoint_id="orphan",
                parent_checkpoint_id=None,
                activity_at=activity_at,
                turn_id=uuid4(),
                producer_id=uuid4(),
                channel_versions={"messages": "orphan"},
            )
            await session.execute(
                text(
                    """
                    INSERT INTO checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (:thread_key, '', 'messages', 'orphan', 'bytes', :blob)
                    """
                ),
                {
                    "thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
                    "blob": b"orphan",
                },
            )
            await session.execute(
                text(
                    """
                    INSERT INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                         channel, type, blob)
                    VALUES (:thread_key, '', 'orphan', 'task', 0, 'messages',
                            'bytes', :blob)
                    """
                ),
                {
                    "thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
                    "blob": b"pending",
                },
            )
        await session.commit()

    result = await LangGraphCheckpointRetentionService(
        factory,
        mutation_authority=ChatMutationAuthority(factory),
    ).prune(
        cutoff=cutoff,
        batch_size=100,
    )

    assert result.namespaces_scanned == 3
    assert result.orphan_namespaces_deleted == 1
    assert result.abandoned_checkpoints_deleted == 2
    assert result.checkpoint_writes_deleted == 2
    assert result.unreferenced_blobs_deleted == 2
    async with factory() as session:
        live_checkpoints = await session.execute(
            text(
                """
                SELECT checkpoint_id FROM checkpoints
                WHERE thread_id = :thread_key
                ORDER BY checkpoint_id
                """
            ),
            {"thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{live_thread_id}"},
        )
        assert tuple(live_checkpoints.scalars()) == ("canonical", "input")
        live_blobs = await session.execute(
            text(
                """
                SELECT channel, version FROM checkpoint_blobs
                WHERE thread_id = :thread_key
                ORDER BY channel, version
                """
            ),
            {"thread_key": f"{PDF_CHAT_CHECKPOINT_NS}:{live_thread_id}"},
        )
        assert tuple(live_blobs) == (("messages", "shared"),)
        assert await _namespace_rows(session, "checkpoint_writes", live_thread_id) == []
        for table in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
            assert await _namespace_rows(session, table, orphan_thread_id) == []
            assert await _namespace_rows(session, table, recent_orphan_thread_id)
