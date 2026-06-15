"""Chat-specific observability recorders.

These helpers build chat LLM usage and stream timing records, then ask
ObservabilityService to persist them on a best-effort basis. They are database
observability helpers, not replacements for ordinary process logging.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageRecord,
    ObservabilityEventRecord,
)
from app.observability.service import ObservabilityService
from doc_processing.llm_io.usage import (
    dict_or_none,
    normalize_llm_usage,
    response_metadata_cost,
    safe_chat_response_metadata,
)


CHAT_LLM_OPERATION = "pdf_chat"
CHAT_STREAM_EVENT_TYPE = "chat.stream"

logger = logging.getLogger(__name__)


class ChatStreamTimingRecorder(Protocol):
    async def record_event_record(
        self,
        record: ObservabilityEventRecord,
        *,
        raise_on_error: bool = False,
    ) -> None: ...


class ChatObservabilityRecorder:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        correlation: CorrelationSnapshot,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.correlation = correlation

    async def record_model_success(
        self,
        *,
        model: BaseChatModel,
        response: Any,
        llm_call_id: str,
        duration_ms: int,
    ) -> None:
        message = _response_ai_message(response)
        raw_usage = _message_raw_usage(message)
        normalized_usage = normalize_llm_usage(raw_usage)
        raw_response_metadata = safe_chat_response_metadata(
            getattr(message, "response_metadata", None)
        )
        cost_usd, cost_source = response_metadata_cost(raw_response_metadata)
        await self._record_llm_usage_record(
            LlmUsageRecord(
                operation=CHAT_LLM_OPERATION,
                success=True,
                correlation=self._llm_correlation(llm_call_id),
                provider=_model_provider(model, raw_response_metadata),
                model=_model_name(model, raw_response_metadata),
                duration_ms=duration_ms,
                cost_usd=cost_usd,
                cost_source=cost_source,
                raw_usage_json=dict_or_none(raw_usage),
                raw_response_metadata_json=raw_response_metadata,
                **normalized_usage.as_record_kwargs(),
            )
        )

    async def record_model_failure(
        self,
        *,
        model: BaseChatModel,
        llm_call_id: str,
        duration_ms: int,
        exc: BaseException,
    ) -> None:
        await self._record_llm_usage_record(
            LlmUsageRecord(
                operation=CHAT_LLM_OPERATION,
                success=False,
                correlation=self._llm_correlation(llm_call_id),
                provider=_model_provider(model, None),
                model=_model_name(model, None),
                duration_ms=duration_ms,
                cost_usd=None,
                cost_source="unavailable",
                input_tokens=None,
                cached_input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                total_tokens=None,
                error_type=type(exc).__name__,
                error_message=str(exc),
                raw_usage_json=None,
                raw_response_metadata_json=None,
            )
        )

    def _llm_correlation(self, llm_call_id: str) -> CorrelationSnapshot:
        return self.correlation.merge(llm_call_id=llm_call_id)

    async def _record_llm_usage_record(self, record: LlmUsageRecord) -> None:
        try:
            await ObservabilityService(
                self.session_factory,
                self.settings,
            ).record_llm_usage_record(record)
        except Exception:
            logger.warning("Failed to record chat LLM usage event.", exc_info=True)


async def record_chat_stream_timing(
    *,
    service: ChatStreamTimingRecorder,
    correlation: CorrelationSnapshot,
    status: str,
    duration_ms: int,
    error_type: str | None = None,
    error_message: str | None = None,
) -> None:
    level = "error" if status == "failed" else "info"
    try:
        await service.record_event_record(
            ObservabilityEventRecord(
                event_type=CHAT_STREAM_EVENT_TYPE,
                message=f"PDF chat stream {status}.",
                level=level,
                logger_name=__name__,
                correlation=correlation,
                status=status,
                duration_ms=duration_ms,
                error_type=error_type,
                error_message=error_message,
                payload_json={"status": status},
            )
        )
    except Exception:
        logger.warning("Failed to record chat stream timing event.", exc_info=True)


def new_llm_call_id() -> str:
    return f"llm_{uuid4()}"


def duration_ms(started_at: float) -> int:
    elapsed_ms = (perf_counter() - started_at) * 1000
    if elapsed_ms < 0:
        raise ValueError("Impossible negative duration_ms from perf_counter().")
    return round(elapsed_ms)


def _response_ai_message(response: Any) -> AIMessage | None:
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
