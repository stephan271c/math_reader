from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID

from fastapi import HTTPException, Request, status


@dataclass(slots=True)
class ThreadTurnLock:
    manager: ThreadTurnLockManager
    thread_id: UUID
    lock: asyncio.Lock
    released: bool = False

    async def release(self) -> None:
        if self.released:
            return
        self.released = True
        await self.manager.release(self.thread_id, self.lock)


class ThreadTurnLockManager:
    def __init__(self) -> None:
        self._locks: dict[UUID, asyncio.Lock] = {}
        self._guard = asyncio.Lock()

    async def acquire(self, thread_id: UUID) -> ThreadTurnLock:
        async with self._guard:
            lock = self._locks.get(thread_id)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[thread_id] = lock
            if lock.locked():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Thread is busy. Wait for the active chat turn to finish.",
                )
            await lock.acquire()
            return ThreadTurnLock(manager=self, thread_id=thread_id, lock=lock)

    async def release(self, thread_id: UUID, lock: asyncio.Lock) -> None:
        async with self._guard:
            if lock.locked():
                lock.release()
            if self._locks.get(thread_id) is lock and not lock.locked():
                del self._locks[thread_id]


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
