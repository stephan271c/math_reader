"""Best-effort persistence for normalized LLM usage accounting."""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.observability.contracts import LlmUsageRecord
from app.observability.models import LlmUsageEvent


logger = logging.getLogger(__name__)
LLM_USAGE_ERROR_MESSAGE_MAX_CHARS = 1_000


class NormalizedLlmUsageRecorder:
    """Write normalized usage rows without retaining provider response payloads."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        enabled: bool,
    ) -> None:
        self._session_factory = session_factory
        self._enabled = enabled

    async def record(self, record: LlmUsageRecord) -> None:
        if not self._enabled:
            return

        correlation = record.correlation.to_llm_usage_db_kwargs()
        error_message = (
            record.error_message[:LLM_USAGE_ERROR_MESSAGE_MAX_CHARS]
            if record.error_message is not None
            else None
        )
        try:
            async with self._session_factory() as session:
                session.add(
                    LlmUsageEvent(
                        operation=record.operation,
                        success=record.success,
                        provider=record.provider,
                        model=record.model,
                        cost_source=record.cost_source,
                        error_type=record.error_type,
                        error_message=error_message,
                        **record.metrics.to_db_kwargs(),
                        **correlation,
                    )
                )
                await session.flush()
                await session.commit()
        except Exception:
            # Usage accounting happens after provider work. Persistence must not
            # replace a paid call's canonical success or failure outcome.
            logger.warning("Failed to record LLM usage event.", exc_info=True)
