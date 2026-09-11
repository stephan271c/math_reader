"""Redis-backed admission shared by extraction workers for one quota scope."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Literal

from redis.asyncio import Redis

from doc_processing.llm_io.request_scheduling import (
    RequestAdmission,
    RequestSchedulingStatus,
)

_SCRIPT = Path(__file__).with_suffix(".lua").read_text()


class RedisRequestAdmission:
    def __init__(
        self,
        redis: Redis,
        *,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        concurrency: int,
        delay_seconds: float,
        request_timeout_seconds: float,
    ) -> None:
        # Neither Redis keys nor values contain credentials or document content.
        identity = json.dumps([provider, base_url.rstrip("/"), api_key, model])
        scope = sha256(identity.encode()).hexdigest()
        self.keys = [
            f"math_reader:llm_admission:{{{scope}}}:{suffix}"
            for suffix in ("state", "active", "retries")
        ]
        self.script = redis.register_script(_SCRIPT)
        self.concurrency = concurrency
        self.delay_seconds = delay_seconds
        self.lease_seconds = request_timeout_seconds + 30

    async def _transition(
        self,
        action: str,
        token: str,
        epoch: int = 0,
        retry_after: float = 0,
    ) -> RequestAdmission:
        raw = await self.script(
            keys=self.keys,
            args=[
                action,
                token,
                self.concurrency,
                self.delay_seconds,
                self.lease_seconds,
                epoch,
                retry_after,
                random.uniform(1, 1.2),
            ],
        )
        data = json.loads(raw)
        return RequestAdmission(
            acquired=data["acquired"],
            epoch=data["epoch"],
            wait_seconds=data["wait_seconds"],
            status=RequestSchedulingStatus(**data["status"]),
        )

    async def acquire(self, token: str) -> RequestAdmission:
        return await self._transition("acquire", token)

    async def settle(
        self,
        token: str,
        epoch: int,
        outcome: Literal["success", "throttled", "error"],
        *,
        retry_after: float = 0,
    ) -> RequestAdmission:
        return await self._transition(outcome, token, epoch, retry_after)

    async def abandon(self, token: str) -> None:
        await self.script(
            keys=self.keys,
            args=[
                "abandon",
                token,
                self.concurrency,
                self.delay_seconds,
                self.lease_seconds,
                0,
                0,
                1,
            ],
        )
