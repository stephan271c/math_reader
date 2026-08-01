"""LiteLLM request wrapper with framework-neutral usage callbacks.

The _record_litellm_* helpers notify a usage observer callback only. They do
not import app observability services or directly persist database rows.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from app.observability.contracts import (
    LlmUsageMetrics,
    LlmUsageObserver,
    LlmUsageTelemetry,
)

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
_COMPLETION_MISSING = object()


class LlmUsageObserverContractError(TypeError):
    """Raised when a usage observer cannot accept async telemetry callbacks."""

    pass


def _load_litellm_runtime():
    global _dotenv_loaded
    if not _dotenv_loaded:
        from dotenv import load_dotenv

        repository_root = Path(__file__).resolve().parents[3]
        load_dotenv(repository_root / ".env")
        _dotenv_loaded = True

    from litellm import acompletion
    from litellm.exceptions import APIConnectionError, APIError, RateLimitError

    return acompletion, APIConnectionError, APIError, RateLimitError


async def send_llm_request(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
    *,
    llm_call_id: str | None = None,
    observability_metadata: dict[str, Any] | None = None,
    usage_observer: LlmUsageObserver | None = None,
) -> dict:
    """Send one LiteLLM request and notify the usage observer once per outcome.

    Rate limits, connection failures, and HTTP 5xx API errors use exponential
    backoff. Non-retryable failures and exhausted retries emit failure telemetry
    before the original exception is raised.
    """
    acompletion, APIConnectionError, APIError, RateLimitError = _load_litellm_runtime()
    retry_delay = INITIAL_RETRY_DELAY
    llm_call_id = llm_call_id or f"llm_{uuid4()}"
    request_start = perf_counter()
    completion: Any = _COMPLETION_MISSING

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
                usage_observer=usage_observer,
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                exc=exc,
                observability_metadata=observability_metadata,
            )
            raise
        except APIError as exc:
            status_code = getattr(exc, "status_code", None)
            if (
                attempt < MAX_RETRIES - 1
                and isinstance(status_code, int)
                and status_code >= 500
            ):
                logger.warning(
                    "API error %s (attempt %d/%d). Retrying in %.1fs...",
                    status_code,
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            await _record_litellm_failure(
                llm_call_id=llm_call_id,
                usage_observer=usage_observer,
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
                usage_observer=usage_observer,
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                exc=exc,
                observability_metadata=observability_metadata,
            )
            raise
        else:
            break

    if completion is _COMPLETION_MISSING:
        raise RuntimeError("LiteLLM request loop completed without a response.")

    try:
        completion_dump = _completion_model_dump(completion)
    except Exception as exc:
        await _record_litellm_failure(
            llm_call_id=llm_call_id,
            usage_observer=usage_observer,
            duration_ms=_duration_ms(request_start),
            provider=client.custom_llm_provider,
            model=model,
            exc=exc,
            observability_metadata=observability_metadata,
        )
        raise

    await _record_litellm_usage(
        llm_call_id=llm_call_id,
        usage_observer=usage_observer,
        success=True,
        duration_ms=_duration_ms(request_start),
        provider=client.custom_llm_provider,
        model=model,
        completion=completion,
        completion_dump=completion_dump,
        observability_metadata=observability_metadata,
    )
    return completion_dump


async def _record_litellm_usage(
    *,
    llm_call_id: str,
    usage_observer: LlmUsageObserver | None,
    success: bool,
    duration_ms: int,
    provider: str | None,
    model: str | None,
    completion: Any,
    completion_dump: dict[str, Any],
    observability_metadata: dict[str, Any] | None = None,
) -> None:
    """Emit successful LiteLLM usage telemetry without persisting it here."""

    if usage_observer is None:
        return
    raw_usage_value = completion_dump.get("usage")
    raw_usage = dict_or_none(raw_usage_value)
    normalized_usage = normalize_llm_usage(raw_usage_value)
    cost, cost_source = litellm_completion_cost(
        completion,
        completion_dump,
        normalized_usage=normalized_usage,
    )
    await _notify_usage_observer(
        usage_observer,
        LlmUsageTelemetry(
            operation=usage_observer.operation,
            llm_call_id=llm_call_id,
            success=success,
            metrics=LlmUsageMetrics(
                input_tokens=normalized_usage.input_tokens,
                cached_input_tokens=normalized_usage.cached_input_tokens,
                output_tokens=normalized_usage.output_tokens,
                reasoning_tokens=normalized_usage.reasoning_tokens,
                total_tokens=normalized_usage.total_tokens,
                duration_ms=duration_ms,
                cost=cost,
            ),
            provider=provider,
            model=model,
            cost_source=cost_source,
            raw_usage_json=raw_usage,
            raw_response_metadata_json=safe_litellm_response_metadata(completion_dump),
            observability_metadata_json=observability_metadata,
        ),
    )


async def _record_litellm_failure(
    *,
    llm_call_id: str,
    usage_observer: LlmUsageObserver | None,
    duration_ms: int,
    provider: str | None,
    model: str | None,
    exc: BaseException,
    observability_metadata: dict[str, Any] | None = None,
) -> None:
    """Emit failed LiteLLM call telemetry with duration and exception details."""

    if usage_observer is None:
        return
    await _notify_usage_observer(
        usage_observer,
        LlmUsageTelemetry(
            operation=usage_observer.operation,
            llm_call_id=llm_call_id,
            success=False,
            metrics=LlmUsageMetrics(duration_ms=duration_ms),
            provider=provider,
            model=model,
            cost_source="unavailable",
            raw_usage_json=None,
            raw_response_metadata_json=None,
            observability_metadata_json=observability_metadata,
            error_type=type(exc).__name__,
            error_message=str(exc),
        ),
    )


async def _notify_usage_observer(
    usage_observer: LlmUsageObserver,
    telemetry: LlmUsageTelemetry,
) -> None:
    """Call the app-owned async observer and isolate observer runtime failures."""

    record_llm_usage = usage_observer.record_llm_usage
    if not inspect.iscoroutinefunction(record_llm_usage):
        raise LlmUsageObserverContractError("record_llm_usage must be async.")
    try:
        maybe_awaitable = record_llm_usage(telemetry)
        if not inspect.isawaitable(maybe_awaitable):
            raise LlmUsageObserverContractError(
                "record_llm_usage must return an awaitable."
            )
        await maybe_awaitable
    except LlmUsageObserverContractError:
        raise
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
    "LlmUsageObserverContractError",
    "MAX_RETRIES",
    "get_client",
    "send_llm_request",
]
