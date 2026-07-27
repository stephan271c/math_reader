"""Owned single-flight state for process-local once-per-day maintenance."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import date
from typing import TypeVar


T = TypeVar("T")


class DailyRunGate:
    """Serialize one operation and remember only its latest successful UTC day."""

    def __init__(self) -> None:
        self._last_completed_date: date | None = None
        self._lock = asyncio.Lock()

    async def run(
        self,
        run_date: date,
        operation: Callable[[], Awaitable[T | None]],
    ) -> T | None:
        async with self._lock:
            if self._last_completed_date == run_date:
                return None
            result = await operation()
            if result is not None:
                self._last_completed_date = run_date
            return result
