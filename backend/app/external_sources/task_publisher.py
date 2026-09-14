"""Nonblocking, bounded publication of admitted external-source work."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID

from app.core.config import EXTERNAL_SOURCE_QUEUE_NAME, Settings
from app.external_sources.background_sync import QUEUED_REDELIVERY_INTERVAL
from app.external_sources.task_names import EXTERNAL_SOURCE_SYNC_TASK_NAME
from app.task_queue import get_task_queue_app


ADMISSION_MESSAGE_EXPIRY_SECONDS = int(QUEUED_REDELIVERY_INTERVAL.total_seconds())
BROKER_TIMEOUT_SECONDS = 5


@dataclass(frozen=True, slots=True)
class CeleryExternalSourceTaskPublisher:
    settings: Settings

    async def publish(
        self, source: str, lease_token: UUID, preference_version: int
    ) -> None:
        # Celery's producer is synchronous. Keep broker connections off the API
        # event loop, with bounded I/O even if this await is cancelled at shutdown.
        await asyncio.to_thread(self._publish, source, lease_token, preference_version)

    def _publish(self, source: str, lease_token: UUID, preference_version: int) -> None:
        queue_app = get_task_queue_app(self.settings)
        with queue_app.connection_for_write(
            connect_timeout=BROKER_TIMEOUT_SECONDS,
            transport_options={
                "socket_connect_timeout": BROKER_TIMEOUT_SECONDS,
                "socket_timeout": BROKER_TIMEOUT_SECONDS,
                "retry_on_timeout": False,
                "max_retries": 0,
            },
        ) as connection:
            queue_app.send_task(
                EXTERNAL_SOURCE_SYNC_TASK_NAME,
                args=(source, str(lease_token), preference_version),
                queue=EXTERNAL_SOURCE_QUEUE_NAME,
                connection=connection,
                retry=False,
                expires=ADMISSION_MESSAGE_EXPIRY_SECONDS,
            )
