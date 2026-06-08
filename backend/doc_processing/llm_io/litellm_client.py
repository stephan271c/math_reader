from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
import logging
from time import perf_counter
from typing import Any
from uuid import uuid4

from .client_config import LiteLLMClientConfig, get_client
from .usage import (
    dict_or_none,
    litellm_completion_cost,
    normalize_llm_usage,
    safe_litellm_response_metadata,
)

MAX_RETRIES = 5
INITIAL_RETRY_DELAY = 10.0

logger = logging.getLogger(__name__)

_dotenv_loaded = False

LlmUsageObserver = Callable[..., Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class LlmUsageObserverContext:
    observer: LlmUsageObserver
    operation: str


_llm_usage_observer_context: ContextVar[LlmUsageObserverContext | None] = ContextVar(
    "llm_usage_observer_context",
    default=None,
)


def _load_litellm_runtime():
    global _dotenv_loaded
    if not _dotenv_loaded:
        from dotenv import load_dotenv
        from project_paths import WORKSPACE_ROOT

        load_dotenv(WORKSPACE_ROOT / ".env")
        _dotenv_loaded = True

    from litellm import acompletion
    from litellm.exceptions import APIConnectionError, APIError, RateLimitError

    return acompletion, APIConnectionError, APIError, RateLimitError


@contextmanager
def bind_litellm_usage_observer(
    observer: LlmUsageObserver | None,
    *,
    operation: str,
) -> Iterator[None]:
    token: Token[LlmUsageObserverContext | None] | None = None
    if observer is not None:
        token = _llm_usage_observer_context.set(
            LlmUsageObserverContext(observer=observer, operation=operation)
        )
    try:
        yield
    finally:
        if token is not None:
            _llm_usage_observer_context.reset(token)


async def send_llm_request(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
    *,
    llm_call_id: str | None = None,
    observability_metadata: dict[str, Any] | None = None,
    usage_observer: LlmUsageObserver | None = None,
    usage_operation: str | None = None,
) -> dict:
    """Send a request to the OpenAI-compatible endpoint with retries."""
    acompletion, APIConnectionError, APIError, RateLimitError = _load_litellm_runtime()
    retry_delay = INITIAL_RETRY_DELAY
    llm_call_id = llm_call_id or f"llm_{uuid4()}"
    request_start = perf_counter()
    operation_context = _operation_context(
        usage_observer=usage_observer,
        usage_operation=usage_operation,
    )

    for attempt in range(MAX_RETRIES):
        try:
            completion = await acompletion(
                custom_llm_provider=client.custom_llm_provider,
                base_url=client.base_url,
                api_key=client.api_key,
                timeout=client.timeout,
                extra_headers=client.extra_headers,
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                extra_body=client.extra_body,
                **(client.model_kwargs or {}),
            )
            completion_dump = _completion_model_dump(completion)
            await _record_litellm_usage(
                llm_call_id=llm_call_id,
                operation_context=operation_context,
                success=True,
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                completion=completion,
                completion_dump=completion_dump,
                observability_metadata=observability_metadata,
            )
            return completion_dump

        except RateLimitError as exc:
            retry_after = None
            if hasattr(exc, "response") and hasattr(exc.response, "headers"):
                retry_after = exc.response.headers.get(
                    "retry-after"
                ) or exc.response.headers.get("Retry-After")
            if attempt < MAX_RETRIES - 1:
                retry_info = f" (Retry-After: {retry_after})" if retry_after else ""
                logger.warning(
                    "Rate limited (attempt %d/%d). Waiting %.1fs...%s",
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                    retry_info,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            await _record_litellm_failure(
                llm_call_id=llm_call_id,
                operation_context=operation_context,
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                exc=exc,
                observability_metadata=observability_metadata,
            )
            raise

        except APIError as exc:
            if attempt < MAX_RETRIES - 1 and exc.status_code >= 500:
                logger.warning(
                    "API error %d (attempt %d/%d). Retrying in %.1fs...",
                    exc.status_code,
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            await _record_litellm_failure(
                llm_call_id=llm_call_id,
                operation_context=operation_context,
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                exc=exc,
                observability_metadata=observability_metadata,
            )
            raise

        except APIConnectionError as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Connection/Timeout error: %s (attempt %d/%d). Retrying in %.1fs...",
                    str(exc),
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            await _record_litellm_failure(
                llm_call_id=llm_call_id,
                operation_context=operation_context,
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                exc=exc,
                observability_metadata=observability_metadata,
            )
            raise

        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Unexpected error: %s (attempt %d/%d). Retrying in %.1fs...",
                    str(exc),
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            await _record_litellm_failure(
                llm_call_id=llm_call_id,
                operation_context=operation_context,
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                exc=exc,
                observability_metadata=observability_metadata,
            )
            raise


async def _record_litellm_usage(
    *,
    llm_call_id: str,
    operation_context: LlmUsageObserverContext | None,
    success: bool,
    duration_ms: int,
    provider: str | None,
    model: str | None,
    completion: Any,
    completion_dump: dict[str, Any],
    observability_metadata: dict[str, Any] | None = None,
) -> None:
    if operation_context is None:
        return
    raw_usage_value = completion_dump.get("usage")
    raw_usage = dict_or_none(raw_usage_value)
    normalized_usage = normalize_llm_usage(raw_usage_value)
    cost_usd, cost_source = litellm_completion_cost(
        completion,
        completion_dump,
        normalized_usage=normalized_usage,
    )
    await _notify_usage_observer(
        operation_context,
        llm_call_id=llm_call_id,
        success=success,
        provider=provider,
        model=model,
        duration_ms=duration_ms,
        cost_usd=cost_usd,
        cost_source=cost_source,
        raw_usage_json=raw_usage,
        raw_response_metadata_json=safe_litellm_response_metadata(completion_dump),
        observability_metadata_json=observability_metadata,
        **normalized_usage.as_record_kwargs(),
    )


def _operation_context(
    *,
    usage_observer: LlmUsageObserver | None,
    usage_operation: str | None,
) -> LlmUsageObserverContext | None:
    if usage_observer is not None and usage_operation:
        return LlmUsageObserverContext(
            observer=usage_observer,
            operation=usage_operation,
        )
    return _llm_usage_observer_context.get()


async def _record_litellm_failure(
    *,
    llm_call_id: str,
    operation_context: LlmUsageObserverContext | None,
    duration_ms: int,
    provider: str | None,
    model: str | None,
    exc: BaseException,
    observability_metadata: dict[str, Any] | None = None,
) -> None:
    if operation_context is None:
        return
    await _notify_usage_observer(
        operation_context,
        llm_call_id=llm_call_id,
        success=False,
        provider=provider,
        model=model,
        duration_ms=duration_ms,
        input_tokens=None,
        cached_input_tokens=None,
        output_tokens=None,
        reasoning_tokens=None,
        total_tokens=None,
        cost_usd=None,
        cost_source="unavailable",
        raw_usage_json=None,
        raw_response_metadata_json=None,
        observability_metadata_json=observability_metadata,
        error_type=type(exc).__name__,
        error_message=str(exc),
    )


async def _notify_usage_observer(
    operation_context: LlmUsageObserverContext,
    **kwargs: Any,
) -> None:
    try:
        maybe_awaitable = operation_context.observer(
            operation=operation_context.operation,
            **kwargs,
        )
        if asyncio.iscoroutine(maybe_awaitable) or isinstance(
            maybe_awaitable, Awaitable
        ):
            await maybe_awaitable
    except Exception:  # noqa: BLE001
        logger.warning("Failed to record LiteLLM usage observability.", exc_info=True)


def _completion_model_dump(completion: Any) -> dict[str, Any]:
    model_dump = getattr(completion, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dumped
    if isinstance(completion, dict):
        return dict(completion)
    raise TypeError("LiteLLM completion did not expose a dictionary model dump.")


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


__all__ = [
    "INITIAL_RETRY_DELAY",
    "LiteLLMClientConfig",
    "MAX_RETRIES",
    "bind_litellm_usage_observer",
    "get_client",
    "send_llm_request",
]
