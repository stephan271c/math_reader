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

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
    LlmUsageMetrics,
    LlmUsageRecord,
)
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from doc_processing.llm_io.usage import (
    normalize_llm_usage,
    response_metadata_cost,
    safe_chat_response_metadata,
)


CHAT_LLM_OPERATION = "pdf_chat"
CHAT_STREAM_EVENT_TYPE = "chat.stream"
type ChatStreamDeliveryStatus = Literal["completed", "failed", "cancelled"]

logger = logging.getLogger(__name__)


class ChatStreamTimingRecorder(Protocol):
    """Narrow diagnostic-recorder contract used by stream timing hooks."""

    async def record(
        self,
        event: DiagnosticEvent,
    ) -> None: ...


class ChatObservabilityRecorder:
    """Records chat LLM usage with request correlation carried across async work."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        correlation: CorrelationSnapshot,
    ) -> None:
        self._usage_recorder = (
            NormalizedLlmUsageRecorder(session_factory, enabled=True)
            if settings.llm_usage_logging_enabled
            else None
        )
        self.correlation = correlation

    async def record_model_success(
        self,
        *,
        model: BaseChatModel,
        response: Any,
        llm_call_id: str,
        duration_ms: int,
    ) -> None:
        recorder = self._usage_recorder
        if recorder is None:
            return

        def build_record() -> LlmUsageRecord:
            message = _response_ai_message(response)
            raw_usage = _message_raw_usage(message)
            normalized_usage = normalize_llm_usage(raw_usage)
            raw_response_metadata = safe_chat_response_metadata(
                getattr(message, "response_metadata", None)
            )
            cost, cost_source = response_metadata_cost(raw_response_metadata)
            return LlmUsageRecord(
                operation=CHAT_LLM_OPERATION,
                success=True,
                correlation=self._llm_correlation(llm_call_id),
                metrics=LlmUsageMetrics(
                    duration_ms=duration_ms,
                    cost=cost,
                    **normalized_usage.as_record_kwargs(),
                ),
                provider=_model_provider(model, raw_response_metadata),
                model=_model_name(model, raw_response_metadata),
                cost_source=cost_source,
            )

        await self._attempt_usage_accounting(build_record)

    async def record_model_failure(
        self,
        *,
        model: BaseChatModel,
        llm_call_id: str,
        duration_ms: int,
        exc: BaseException,
    ) -> None:
        recorder = self._usage_recorder
        if recorder is None:
            return

        await self._attempt_usage_accounting(
            lambda: LlmUsageRecord(
                operation=CHAT_LLM_OPERATION,
                success=False,
                correlation=self._llm_correlation(llm_call_id),
                metrics=LlmUsageMetrics(duration_ms=duration_ms),
                provider=_model_provider(model, None),
                model=_model_name(model, None),
                cost_source="unavailable",
                error_type=type(exc).__name__,
            )
        )

    async def _attempt_usage_accounting(
        self,
        build_record: Callable[[], LlmUsageRecord],
    ) -> None:
        """Own provider-derived accounting construction, persistence, and logging."""

        recorder = self._usage_recorder
        if recorder is None:
            return
        try:
            await recorder.record(build_record())
        except Exception:  # noqa: BLE001
            logger.warning("Failed to record chat LLM usage accounting.", exc_info=True)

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
) -> None:
    """Record one minimal retained-delivery event, not canonical commit state."""

    level = "error" if status == "failed" else "info"
    await service.record(
        DiagnosticEvent(
            event_name=CHAT_STREAM_EVENT_TYPE,
            message=f"PDF chat stream delivery {status}.",
            level=level,
            correlation=correlation,
            status=status,
            duration_ms=duration_ms,
            error_type=error_type,
        )
    )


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


def _model_provider(
    model: BaseChatModel,
    metadata: Mapping[str, Any] | None,
) -> str | None:
    provider = getattr(model, "custom_llm_provider", None)
    if isinstance(provider, str) and provider:
        return provider
    if isinstance(metadata, Mapping):
        provider = metadata.get("model_provider") or metadata.get("provider")
        if isinstance(provider, str) and provider:
            return provider
        hidden_params = metadata.get("hidden_params")
        if isinstance(hidden_params, Mapping):
            provider = hidden_params.get("custom_llm_provider")
            if isinstance(provider, str) and provider:
                return provider
    llm_type = getattr(model, "_llm_type", None)
    if llm_type == "zai-chat-model":
        return "zai"
    if isinstance(llm_type, str) and llm_type:
        return llm_type
    return None


def _model_name(
    model: BaseChatModel,
    metadata: Mapping[str, Any] | None,
) -> str | None:
    for value in (
        getattr(model, "model_name", None),
        getattr(model, "model", None),
        getattr(model, "base_model", None),
    ):
        if isinstance(value, str) and value:
            return value
    if isinstance(metadata, Mapping):
        for key in ("model_name", "model"):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                return value
    return None
