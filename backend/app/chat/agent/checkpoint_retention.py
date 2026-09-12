"""Best-effort whole-thread cleanup for orphaned PDF-chat checkpoints.

Live conversations keep all checkpoint history, including framework delta
ancestors and writes. The installed PostgreSQL saver has no distinct-thread
listing API, so the single SQL boundary below lists only orphan thread IDs.
LangGraph owns all checkpoint contents and whole-thread deletion.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import logging
import re
from uuid import UUID

from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.runtime_config import PDF_CHAT_CHECKPOINT_NS
from app.chat.models import ChatThread
from app.chat.runs.mutation import ChatMutationAuthority
from app.core.daily_run import DailyRunGate


logger = logging.getLogger(__name__)

_THREAD_KEY_PATTERN = re.compile(
    rf"^{re.escape(PDF_CHAT_CHECKPOINT_NS)}:"
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$"
)


@dataclass(frozen=True, slots=True)
class LangGraphCheckpointCleanupResult:
    candidates_scanned: int = 0
    orphan_threads_deleted: int = 0
    failed_threads: int = 0


class LangGraphCheckpointRetentionService:
    """Delete a bounded batch of checkpoint threads with no SQL conversation."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        checkpointer: BaseCheckpointSaver,
        mutation_authority: ChatMutationAuthority,
    ) -> None:
        self._session_factory = session_factory
        self._checkpointer = checkpointer
        self._mutation_authority = mutation_authority

    async def cleanup_orphans(
        self,
        *,
        batch_size: int,
    ) -> LangGraphCheckpointCleanupResult:
        if batch_size < 1:
            raise ValueError("Checkpoint cleanup batch size must be positive.")
        async with self._session_factory() as session:
            candidates = await _select_orphan_thread_keys(session, limit=batch_size)

        deleted = 0
        failed = 0
        for thread_key in candidates:
            try:
                thread_id = _parse_pdf_chat_thread_key(thread_key)
                # Fork initialization and conversation creation use this same gate.
                # Recheck after acquiring it: an uncommitted fork seed can have
                # appeared orphaned when the candidate list was read.
                async with self._mutation_authority.local_chat_mutation():
                    async with self._session_factory() as session:
                        owner = await session.scalar(
                            select(ChatThread.id).where(ChatThread.id == thread_id)
                        )
                        if owner is not None:
                            continue
                        await self._checkpointer.adelete_thread(thread_key)
                deleted += 1
            except Exception:
                failed += 1
                logger.warning(
                    "Failed to delete orphan PDF-chat checkpoint thread. thread_id=%s",
                    thread_key,
                )
        return LangGraphCheckpointCleanupResult(
            candidates_scanned=len(candidates),
            orphan_threads_deleted=deleted,
            failed_threads=failed,
        )


async def run_daily_langgraph_checkpoint_cleanup(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    checkpointer: BaseCheckpointSaver,
    mutation_authority: ChatMutationAuthority,
    gate: DailyRunGate,
    run_at: datetime,
    batch_size: int,
) -> LangGraphCheckpointCleanupResult | None:
    """Attempt one bounded orphan sweep per UTC day without blocking startup."""

    if run_at.tzinfo is None or run_at.utcoffset() is None:
        raise ValueError("Checkpoint cleanup time must be timezone-aware.")

    async def cleanup() -> LangGraphCheckpointCleanupResult | None:
        try:
            result = await LangGraphCheckpointRetentionService(
                session_factory,
                checkpointer=checkpointer,
                mutation_authority=mutation_authority,
            ).cleanup_orphans(batch_size=batch_size)
        except Exception:
            logger.warning("Failed to list orphan PDF-chat checkpoint threads.")
            return None
        logger.info(
            "Cleaned orphan PDF-chat checkpoint threads: candidates=%s deleted=%s "
            "failed=%s.",
            result.candidates_scanned,
            result.orphan_threads_deleted,
            result.failed_threads,
        )
        return result

    return await gate.run(run_at.astimezone(UTC).date(), cleanup)


def _parse_pdf_chat_thread_key(value: str) -> UUID:
    match = _THREAD_KEY_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError("LangGraph thread id is not a current PDF-chat namespace.")
    return UUID(match.group(1))


async def _select_orphan_thread_keys(
    session: AsyncSession,
    *,
    limit: int,
) -> tuple[str, ...]:
    # alist() loads checkpoint payloads and omits dangling writes/blobs. Keep
    # this identity-only query at one boundary until the saver exposes a suitable
    # distinct-thread API. Never decode or prune its checkpoint internals.
    result = await session.execute(
        text(
            """
            SELECT thread_id
            FROM (
                SELECT thread_id FROM checkpoints
                UNION
                SELECT thread_id FROM checkpoint_writes
                UNION
                SELECT thread_id FROM checkpoint_blobs
            ) AS checkpoint_threads
            WHERE thread_id ~ :pattern
              AND NOT EXISTS (
                  SELECT 1 FROM chat_threads
                  WHERE :prefix || CAST(chat_threads.id AS TEXT) = thread_id
              )
            ORDER BY thread_id
            LIMIT :limit
            """
        ),
        {
            "pattern": _THREAD_KEY_PATTERN.pattern,
            "prefix": f"{PDF_CHAT_CHECKPOINT_NS}:",
            "limit": limit,
        },
    )
    return tuple(result.scalars())


__all__ = [
    "LangGraphCheckpointCleanupResult",
    "LangGraphCheckpointRetentionService",
    "run_daily_langgraph_checkpoint_cleanup",
]
