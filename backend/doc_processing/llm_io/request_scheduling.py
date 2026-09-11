"""Provider request admission and bounded retries, independent of job results."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import math
import random
from time import monotonic
from typing import Literal, Protocol, TypeVar
from uuid import uuid4

from httpx import TransportError
from openai import APIConnectionError

T = TypeVar("T")
RecoveryMode = Literal["normal", "throttled", "recovering"]


@dataclass(frozen=True)
class RequestSchedulingStatus:
    mode: RecoveryMode
    concurrency: int
    limit: int
    retry_after_seconds: int | None = None


@dataclass(frozen=True)
class RequestAdmission:
    acquired: bool
    epoch: int
    status: RequestSchedulingStatus
    wait_seconds: float


class RequestAdmissionStore(Protocol):
    """Atomic shared capacity authority; a token identifies one logical request."""

    async def acquire(self, token: str) -> RequestAdmission: ...

    async def settle(
        self,
        token: str,
        epoch: int,
        outcome: Literal["success", "throttled", "error"],
        *,
        retry_after: float = 0,
    ) -> RequestAdmission: ...

    async def abandon(self, token: str) -> None: ...


class RateLimitRecoveryTimeout(TimeoutError):
    """The request exhausted its throttling wait budget, not its execution time."""


def retry_after_seconds(exc: Exception) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return 0
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            seconds = float(value) / divisor
        except (ValueError, TypeError):
            if header != "retry-after":
                continue
            try:
                date = parsedate_to_datetime(value)
                seconds = (date - datetime.now(UTC)).total_seconds()
            except (ValueError, TypeError, OverflowError):
                continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return 0


@dataclass
class RequestScheduler:
    store: RequestAdmissionStore
    request_timeout_seconds: float
    retries_after_initial: int
    on_status: Callable[[RequestSchedulingStatus], Awaitable[None]]
    throttle_wait_budget_seconds: float = 900

    async def run(self, operation: Callable[[], Awaitable[T]]) -> T:
        """Retry only transport failures; successful output is never replayed."""
        token = str(uuid4())
        ordinary_failures = 0
        waited = 0.0
        last_rate_limit: Exception | None = None
        try:
            while True:
                admission = await self.store.acquire(token)
                await self.on_status(admission.status)
                if not admission.acquired:
                    throttling = (
                        admission.status.mode != "normal" or last_rate_limit is not None
                    )
                    if throttling and waited >= self.throttle_wait_budget_seconds:
                        raise RateLimitRecoveryTimeout(
                            "Provider rate-limit recovery exceeded its waiting budget."
                        ) from last_rate_limit
                    delay = min(5.0, max(0.05, admission.wait_seconds))
                    if throttling:
                        delay = min(delay, self.throttle_wait_budget_seconds - waited)
                    started = monotonic()
                    await asyncio.sleep(delay)
                    if throttling:
                        waited += monotonic() - started
                    continue
                try:
                    async with asyncio.timeout(self.request_timeout_seconds):
                        result = await operation()
                except Exception as exc:
                    status_code = getattr(exc, "status_code", None)
                    if status_code == 429:
                        last_rate_limit = exc
                        settled = await self.store.settle(
                            token,
                            admission.epoch,
                            "throttled",
                            retry_after=retry_after_seconds(exc),
                        )
                        await self.on_status(settled.status)
                        continue
                    await self.store.settle(token, admission.epoch, "error")
                    retryable = (
                        isinstance(
                            exc,
                            (
                                TimeoutError,
                                ConnectionError,
                                TransportError,
                                APIConnectionError,
                            ),
                        )
                        or status_code in {408, 409}
                        or isinstance(status_code, int)
                        and 500 <= status_code < 600
                    )
                    if not retryable or ordinary_failures >= self.retries_after_initial:
                        raise
                    delay = min(8, 0.5 * 2**ordinary_failures) * random.uniform(0.75, 1)
                    ordinary_failures += 1
                    await asyncio.sleep(delay)
                    continue
                settled = await self.store.settle(token, admission.epoch, "success")
                await self.on_status(settled.status)
                return result
        finally:
            # Cancellation also removes queued retry priority. A crashed process's
            # expiring lease survives at least its maximum request execution time.
            await self.store.abandon(token)
