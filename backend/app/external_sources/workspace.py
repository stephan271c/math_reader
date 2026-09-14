"""Process-exclusive access to external-source checkout and archive caches."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
import fcntl
from pathlib import Path
from threading import Event

from billiard.exceptions import SoftTimeLimitExceeded

_operation_cancellation: ContextVar[Event | None] = ContextVar(
    "external_source_workspace_cancellation", default=None
)
_workspace_descriptor: ContextVar[int | None] = ContextVar(
    "external_source_workspace_descriptor", default=None
)


class WorkspaceOperationCancelled(RuntimeError):
    """A workspace operation was superseded or its owning task was stopped."""


def check_workspace_cancellation() -> None:
    cancellation = _operation_cancellation.get()
    if cancellation is not None and cancellation.is_set():
        raise WorkspaceOperationCancelled(
            "External-source workspace operation stopped."
        )


def workspace_subprocess_descriptors() -> tuple[int, ...]:
    """Keep the OS fence held by descendants after abrupt Python worker death."""

    descriptor = _workspace_descriptor.get()
    return () if descriptor is None else (descriptor,)


@asynccontextmanager
async def external_source_workspace_lock(path: Path) -> AsyncIterator[None]:
    """Retain an OS fence until every operation using the workspace has settled.

    The lock file must remain in place: unlinking it would let a replacement lock
    a different inode while an old process still holds the original lock.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as descriptor:
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                await asyncio.sleep(0.1)
            else:
                break
        token = _workspace_descriptor.set(descriptor.fileno())
        try:
            yield
        finally:
            _workspace_descriptor.reset(token)
            fcntl.flock(descriptor, fcntl.LOCK_UN)


async def run_workspace_call[T](operation: Callable[..., T], *args, **kwargs) -> T:
    """Stop cooperative work, then rejoin its thread before releasing the fence."""

    cancellation = Event()

    def invoke() -> T:
        token = _operation_cancellation.set(cancellation)
        try:
            check_workspace_cancellation()
            return operation(*args, **kwargs)
        finally:
            _operation_cancellation.reset(token)

    task = asyncio.create_task(asyncio.to_thread(invoke))
    try:
        return await asyncio.shield(task)
    except (asyncio.CancelledError, SoftTimeLimitExceeded):
        cancellation.set()
        # Repeated shutdown requests must not detach a still-mutating thread.
        while not task.done():
            try:
                await asyncio.shield(task)
            except (asyncio.CancelledError, SoftTimeLimitExceeded):
                continue
            except Exception:
                break
        with suppress(Exception):
            task.result()
        raise
