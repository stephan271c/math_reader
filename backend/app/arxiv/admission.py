"""Process-local admission for application arXiv metadata traffic."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from email.utils import parsedate_to_datetime
from math import isfinite
from time import monotonic, time
from typing import TypeVar


_T = TypeVar("_T")


class ArxivRequestGate:
    """Serialize metadata I/O and enforce the official API's start spacing."""

    def __init__(
        self,
        *,
        minimum_interval_seconds: float = 3.0,
        clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if minimum_interval_seconds < 3.0:
            raise ValueError("arXiv metadata requests require at least three seconds")
        self._minimum_interval_seconds = minimum_interval_seconds
        self._clock = clock
        self._sleeper = sleeper
        self._lock = asyncio.Lock()
        self._next_admission_at = 0.0
        self._owner_task: asyncio.Task[object] | None = None

    async def run(
        self,
        operation: Callable[[], Awaitable[_T]],
        *,
        before_admission: Callable[[], _T | None] | None = None,
    ) -> _T:
        """Run one admitted operation while owning the sole metadata slot.

        ``before_admission`` runs after earlier metadata I/O has finished but
        before this caller waits or consumes a request start. It lets queued
        cache hits return without being counted as upstream traffic.
        """

        async with self._lock:
            if before_admission is not None:
                existing = before_admission()
                if existing is not None:
                    return existing

            delay = self._next_admission_at - self._clock()
            if delay > 0:
                await self._sleeper(delay)

            started_at = self._clock()
            self._next_admission_at = max(
                self._next_admission_at,
                started_at + self._minimum_interval_seconds,
            )
            owner = asyncio.current_task()
            if owner is None:  # pragma: no cover - asyncio always owns a running task
                raise RuntimeError("arXiv admission requires an asyncio task")
            self._owner_task = owner
            try:
                return await operation()
            finally:
                self._owner_task = None

    def defer_for(self, seconds: float | None) -> None:
        """Extend later admission after the current response's Retry-After."""

        if asyncio.current_task() is not self._owner_task:
            raise RuntimeError("Retry-After must be recorded by the admitted request")
        if seconds is None:
            return
        self._next_admission_at = max(
            self._next_admission_at,
            self._clock() + max(0.0, seconds),
        )


def retry_after_seconds(
    headers: Mapping[str, str],
    *,
    wall_clock: Callable[[], float] = time,
) -> float | None:
    """Parse an HTTP Retry-After delta or date into a non-negative delay."""

    value = next(
        (
            header_value
            for name, header_value in headers.items()
            if name.lower() == "retry-after"
        ),
        None,
    )
    if value is None:
        return None
    try:
        delta = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            return None
        delta = retry_at.timestamp() - wall_clock()
    if not isfinite(delta):
        return None
    return max(0.0, delta)


__all__ = ["ArxivRequestGate", "retry_after_seconds"]
