from __future__ import annotations

import logging
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.context import get_correlation_context
from app.observability.service import ObservabilityService
from doc_processing.llm_io.litellm_client import normalize_litellm_usage


CHAT_LLM_OPERATION = "pdf_chat"
CHAT_STREAM_EVENT_TYPE = "chat.stream"

logger = logging.getLogger(__name__)


class ChatObservabilityRecorder:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings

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
        normalized_usage = normalize_litellm_usage(raw_usage)
        raw_response_metadata = _safe_response_metadata(
            getattr(message, "response_metadata", None)
        )
        cost_usd, cost_source = _metadata_cost(raw_response_metadata)
        await self._record_llm_usage(
            llm_call_id=llm_call_id,
            success=True,
            provider=_model_provider(model, raw_response_metadata),
            model=_model_name(model, raw_response_metadata),
            duration_ms=duration_ms,
            cost_usd=cost_usd,
            cost_source=cost_source,
            raw_usage_json=_dict_or_none(raw_usage),
            raw_response_metadata_json=raw_response_metadata,
            **normalized_usage,
        )

    async def record_model_failure(
        self,
        *,
        model: BaseChatModel,
        llm_call_id: str,
        duration_ms: int,
        exc: BaseException,
    ) -> None:
        await self._record_llm_usage(
            llm_call_id=llm_call_id,
            success=False,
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

    async def _record_llm_usage(self, **kwargs: Any) -> None:
        correlation = get_correlation_context()
        correlation["llm_call_id"] = kwargs.pop("llm_call_id")
        try:
            await ObservabilityService(
                self.session_factory,
                self.settings,
            ).record_llm_usage(
                operation=CHAT_LLM_OPERATION,
                correlation=correlation,
                **kwargs,
            )
        except Exception:
            logger.warning("Failed to record chat LLM usage event.", exc_info=True)


async def record_chat_stream_timing(
    *,
    service: ObservabilityService | None,
    correlation: Mapping[str, Any],
    status: str,
    duration_ms: int,
    error_type: str | None = None,
    error_message: str | None = None,
) -> None:
    if service is None:
        return
    level = "error" if status == "failed" else "info"
    try:
        await service.record_event(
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
    except Exception:
        logger.warning("Failed to record chat stream timing event.", exc_info=True)


def new_llm_call_id() -> str:
    return f"llm_{uuid4()}"


def duration_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))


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


def _safe_response_metadata(metadata: Any) -> dict[str, Any] | None:
    if not isinstance(metadata, Mapping):
        return None
    safe: dict[str, Any] = {}
    for key in (
        "id",
        "object",
        "created",
        "model",
        "model_name",
        "model_provider",
        "provider",
        "system_fingerprint",
        "finish_reason",
        "response_cost",
        "cost",
    ):
        if key in metadata:
            safe[key] = _json_safe(metadata[key])

    for usage_key in ("token_usage", "usage"):
        usage = _dict_or_none(metadata.get(usage_key))
        if usage is not None:
            safe[usage_key] = usage

    hidden_params = _dict_or_none(
        metadata.get("_hidden_params") or metadata.get("hidden_params")
    )
    if hidden_params is not None:
        safe_hidden = {
            key: hidden_params[key]
            for key in (
                "response_cost",
                "cache_hit",
                "custom_llm_provider",
                "model_id",
            )
            if key in hidden_params
        }
        if safe_hidden:
            safe["hidden_params"] = safe_hidden

    return safe or None


def _metadata_cost(
    metadata: Mapping[str, Any] | None,
) -> tuple[Decimal | None, str]:
    if metadata is None:
        return None, "unavailable"
    for path in (
        ("hidden_params", "response_cost"),
        ("response_cost",),
        ("cost",),
    ):
        value: Any = metadata
        found = True
        for key in path:
            if isinstance(value, Mapping) and key in value:
                value = value[key]
                continue
            found = False
            break
        if found:
            cost = _decimal_value(value)
            if cost is not None:
                return cost, "response_metadata"
    return None, "unavailable"


def _dict_or_none(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return {str(key): _json_safe(item) for key, item in dumped.items()}
    if hasattr(value, "__dict__"):
        return {
            str(key): _json_safe(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return {str(key): _json_safe(item) for key, item in dumped.items()}
    if hasattr(value, "__dict__"):
        return {
            str(key): _json_safe(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, UUID | Decimal):
        return str(value)
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def _decimal_value(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
