"""Chat-specific diagnostic and normalized usage recorders.

These helpers build chat LLM usage and stream timing records. Usage accounting
is persisted on a best-effort basis and stream diagnostics use ordinary logging
with an optional database sink.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage
from app.chat.agent.provider_retry import ProviderRetryKind
from app.chat.runs.execution import RetainedChatRunFailure
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
    LlmUsageRecord,
)
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from app.observability.diagnostics import DiagnosticRecorder
from doc_processing.llm_io.telemetry import LlmUsageMetrics
from doc_processing.llm_io.usage import (
    normalize_llm_usage,
    response_metadata_cost,
)


CHAT_LLM_OPERATION = "pdf_chat"
CHAT_COMPACTION_LLM_OPERATION = "pdf_chat_compaction"
CHAT_STREAM_EVENT_TYPE = "chat.stream"
CHAT_PROVIDER_RETRY_EVENT_TYPE = "chat.provider_retry"
type ChatStreamDeliveryStatus = Literal["completed", "failed", "cancelled"]

logger = logging.getLogger(__name__)


class ChatStreamTimingRecorder(Protocol):
    """Narrow diagnostic-recorder contract used by stream timing hooks."""

    async def record(
        self,
        event: DiagnosticEvent,
        *,
        exception: BaseException | None = None,
    ) -> None: ...


class ChatObservabilityRecorder:
    """Records chat LLM usage with request correlation carried across async work."""

    def __init__(
        self,
        *,
        correlation: CorrelationSnapshot,
        operation: str = CHAT_LLM_OPERATION,
    ) -> None:
        self._usage_recorder = NormalizedLlmUsageRecorder()
        self._diagnostic_recorder = DiagnosticRecorder()
        self.correlation = correlation
        self.operation = operation

    async def record_provider_retry_sequence(
        self,
        retry_kinds: tuple[ProviderRetryKind, ...],
    ) -> None:
        """Emit ordered, payload-free retry facts for a failed model round."""

        for retry_kind in retry_kinds:
            await self._diagnostic_recorder.record(
                DiagnosticEvent(
                    event_name=CHAT_PROVIDER_RETRY_EVENT_TYPE,
                    level="warning",
                    correlation=self.correlation,
                    status=retry_kind.value,
                )
            )

    async def record_model_success(
        self,
        *,
        response: Any,
        llm_call_id: str,
        duration_ms: int,
    ) -> None:
        def build_record() -> LlmUsageRecord:
            message = _response_ai_message(response)
            raw_usage = _message_raw_usage(message)
            normalized_usage = normalize_llm_usage(raw_usage)
            response_metadata = getattr(message, "response_metadata", None)
            cost = response_metadata_cost(
                response_metadata if isinstance(response_metadata, Mapping) else None
            )
            return LlmUsageRecord(
                operation=self.operation,
                success=True,
                correlation=self._llm_correlation(llm_call_id),
                metrics=LlmUsageMetrics(
                    duration_ms=duration_ms,
                    cost=cost,
                    **normalized_usage.as_record_kwargs(),
                ),
            )

        await self._attempt_usage_accounting(build_record)

    async def record_model_failure(
        self,
        *,
        llm_call_id: str,
        duration_ms: int,
        exc: BaseException,
    ) -> None:
        await self._attempt_usage_accounting(
            lambda: LlmUsageRecord(
                operation=self.operation,
                success=False,
                correlation=self._llm_correlation(llm_call_id),
                metrics=LlmUsageMetrics(duration_ms=duration_ms),
                error_type=type(exc).__name__,
            )
        )

    async def record_model_cancellation(
        self,
        *,
        llm_call_id: str,
        duration_ms: int,
        exc: BaseException,
    ) -> None:
        await self._attempt_usage_accounting(
            lambda: LlmUsageRecord(
                operation=self.operation,
                success=False,
                cancelled=True,
                correlation=self._llm_correlation(llm_call_id),
                metrics=LlmUsageMetrics(duration_ms=duration_ms),
                error_type=type(exc).__name__,
            )
        )

    async def _attempt_usage_accounting(
        self,
        build_record: Callable[[], LlmUsageRecord],
    ) -> None:
        """Own provider-derived accounting construction, logging, and metrics."""

        try:
            await self._usage_recorder.record(build_record())
        except Exception:  # noqa: BLE001
            try:
                logger.warning("Failed to record chat LLM usage accounting.")
            except BaseException:  # noqa: BLE001
                pass

    def _llm_correlation(self, llm_call_id: str) -> CorrelationSnapshot:
        """Attach the per-provider call id without mutating request correlation."""

        return self.correlation.merge(llm_call_id=llm_call_id)


async def record_chat_stream_timing(
    *,
    service: ChatStreamTimingRecorder,
    correlation: CorrelationSnapshot,
    status: ChatStreamDeliveryStatus,
    duration_ms: int,
    error_type: str | None = None,
    failure: RetainedChatRunFailure | None = None,
) -> None:
    """Record one minimal retained-delivery event, not canonical commit state."""

    level = "error" if status == "failed" else "info"
    event = DiagnosticEvent(
        event_name=CHAT_STREAM_EVENT_TYPE,
        level=level,
        correlation=correlation,
        status=status,
        duration_ms=duration_ms,
        error_type=error_type,
        failure_stage=(failure.failure_stage if failure is not None else None),
        failure_code=(failure.failure_code if failure is not None else None),
    )
    if failure is None:
        await service.record(event)
    else:
        await service.record(event, exception=failure.exception)


def new_llm_call_id() -> str:
    return f"llm_{uuid4()}"


def _response_ai_message(response: Any) -> AIMessage | None:
    """Extract the AI message shape returned by supported chat model adapters."""

    if isinstance(response, AIMessage):
        return response
    result = getattr(response, "result", None)
    if isinstance(result, list):
        for message in result:
            if isinstance(message, AIMessage):
                return message
        for message in result:
            if (
                isinstance(message, BaseMessage)
                and getattr(message, "type", None) == "ai"
            ):
                return message  # type: ignore[return-value]
    return None


def _message_raw_usage(message: AIMessage | None) -> Any | None:
    if message is None:
        return None
    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, Mapping):
        for usage_key in ("token_usage", "usage"):
            if (
                usage_key in response_metadata
                and response_metadata[usage_key] is not None
            ):
                return response_metadata[usage_key]
    usage_metadata = getattr(message, "usage_metadata", None)
    if usage_metadata:
        return usage_metadata
    return None
