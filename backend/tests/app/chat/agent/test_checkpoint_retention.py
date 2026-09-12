from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import UUID

from langgraph.checkpoint.memory import InMemorySaver
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.chat.agent.checkpoint_retention import (
    LangGraphCheckpointCleanupResult,
    LangGraphCheckpointRetentionService,
    _parse_pdf_chat_thread_key,
    run_daily_langgraph_checkpoint_cleanup,
)
from app.chat.agent.runtime_config import PDF_CHAT_CHECKPOINT_NS
from app.chat.runs.mutation import ChatMutationAuthority
from app.core.daily_run import DailyRunGate


@pytest.mark.parametrize(
    "value",
    [
        "foreign:00000000-0000-0000-0000-000000000001",
        "pdf_chat_agent_v2:00000000-0000-0000-0000-000000000001",
        "pdf_chat_agent_v1:not-a-uuid",
        "pdf_chat_agent_v1:00000000000000000000000000000001",
        "pdf_chat_agent_v1:00000000-0000-0000-0000-000000000001:extra",
        "pdf_chat_agent_v1:FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF",
    ],
)
def test_namespace_parser_rejects_foreign_or_malformed_ids(value: str) -> None:
    with pytest.raises(ValueError):
        _parse_pdf_chat_thread_key(value)


def test_namespace_parser_accepts_only_the_exact_current_shape() -> None:
    thread_id = UUID("00000000-0000-0000-0000-000000000001")
    assert (
        _parse_pdf_chat_thread_key(f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}") == thread_id
    )


async def test_daily_cleanup_retries_listing_failure_but_attempts_threads_once_per_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A failed deletion does not immediately retry one candidate; a later day's
    # sweep can rediscover it. Listing failure never claims a completed sweep.
    partial = LangGraphCheckpointCleanupResult(
        candidates_scanned=2, orphan_threads_deleted=1, failed_threads=1
    )
    cleanup = AsyncMock(
        side_effect=[RuntimeError("database unavailable"), partial, partial]
    )
    monkeypatch.setattr(LangGraphCheckpointRetentionService, "cleanup_orphans", cleanup)
    factory = async_sessionmaker(expire_on_commit=False)
    authority = ChatMutationAuthority(factory)
    saver = InMemorySaver()
    gate = DailyRunGate()

    async def run(day: int):
        return await run_daily_langgraph_checkpoint_cleanup(
            factory,
            checkpointer=saver,
            mutation_authority=authority,
            gate=gate,
            run_at=datetime(2026, 9, day, tzinfo=UTC),
            batch_size=7,
        )

    assert await run(3) is None
    assert await run(3) == partial
    assert await run(3) is None
    assert await run(4) == partial
    assert cleanup.await_count == 3
    cleanup.assert_awaited_with(batch_size=7)
