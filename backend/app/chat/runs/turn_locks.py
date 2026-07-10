"""In-process per-thread locks for active chat turn streaming."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID

from fastapi import Request

from app.chat.exceptions import ChatTurnConflictError


@dataclass(slots=True)
class ThreadTurnLock:
    """Acquired thread lock whose release is idempotent for cleanup paths."""

    manager: ThreadTurnLockManager
    thread_id: UUID
    token: object
    released: bool = False

    async def release(self) -> None:
        if self.released:
            return
        self.released = True
        await self.manager.release(self.thread_id, self.token)


class ThreadTurnLockManager:
    """Coordinate active turns and destructive operations within one process.

    Chat runs use :meth:`acquire` and fail fast when a thread is busy. Deletion
    uses :meth:`acquire_when_available` so an abort immediately followed by a
    delete cannot race the stream's asynchronous cleanup.
    """

    def __init__(self) -> None:
        self._owners: dict[UUID, object] = {}
        self._waiter_counts: dict[UUID, int] = {}
        self._condition = asyncio.Condition()

    async def acquire(self, thread_id: UUID) -> ThreadTurnLock:
        """Acquire immediately, or reject a concurrent chat run."""
        async with self._condition:
            if thread_id in self._owners or self._waiter_counts.get(thread_id, 0):
                raise ChatTurnConflictError()
            return self._claim(thread_id)

    async def acquire_when_available(self, thread_id: UUID) -> ThreadTurnLock:
        """Wait for the active owner, then reserve the thread for deletion."""
        async with self._condition:
            self._waiter_counts[thread_id] = self._waiter_counts.get(thread_id, 0) + 1
            try:
                await self._condition.wait_for(lambda: thread_id not in self._owners)
                return self._claim(thread_id)
            finally:
                remaining = self._waiter_counts[thread_id] - 1
                if remaining:
                    self._waiter_counts[thread_id] = remaining
                else:
                    del self._waiter_counts[thread_id]
                self._condition.notify_all()

    def _claim(self, thread_id: UUID) -> ThreadTurnLock:
        token = object()
        self._owners[thread_id] = token
        return ThreadTurnLock(manager=self, thread_id=thread_id, token=token)

    async def release(self, thread_id: UUID, token: object) -> None:
        async with self._condition:
            if self._owners.get(thread_id) is not token:
                return
            del self._owners[thread_id]
            self._condition.notify_all()


def get_thread_turn_lock_manager(request: Request) -> ThreadTurnLockManager:
    manager = getattr(request.app.state, "thread_turn_lock_manager", None)
    if manager is None:
        manager = ThreadTurnLockManager()
        request.app.state.thread_turn_lock_manager = manager
    return manager


__all__ = [
    "ThreadTurnLock",
    "ThreadTurnLockManager",
    "get_thread_turn_lock_manager",
]
