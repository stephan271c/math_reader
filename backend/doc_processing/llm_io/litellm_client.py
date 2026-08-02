"""LiteLLM request wrapper with framework-neutral usage callbacks.

The _record_litellm_* helpers notify a usage observer callback only. They do
not import app persistence recorders or directly persist database rows.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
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
    litellm_completion_cost,
    normalize_llm_usage,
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
    usage_observer: LlmUsageObserver | None = None,
) -> dict:
    """Send one LiteLLM request and notify the usage observer once per outcome.

    Rate limits, connection failures, and HTTP 5xx API errors use exponential
    backoff. Non-retryable failures and exhausted retries emit failure telemetry
    before the original exception is raised.
    """
    if usage_observer is not None:
        _validate_usage_observer(usage_observer)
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
) -> None:
    """Attempt successful usage accounting without changing provider success."""

    if usage_observer is None:
        return

    def build_telemetry() -> LlmUsageTelemetry:
        normalized_usage = normalize_llm_usage(completion_dump.get("usage"))
        cost, cost_source = litellm_completion_cost(
            completion,
            completion_dump,
            normalized_usage=normalized_usage,
        )
        return LlmUsageTelemetry(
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
        )

    await _attempt_litellm_accounting(usage_observer, build_telemetry)


async def _record_litellm_failure(
    *,
    llm_call_id: str,
    usage_observer: LlmUsageObserver | None,
    duration_ms: int,
    provider: str | None,
    model: str | None,
    exc: BaseException,
) -> None:
    """Attempt failure accounting without replacing the provider exception."""

    if usage_observer is None:
        return

    await _attempt_litellm_accounting(
        usage_observer,
        lambda: LlmUsageTelemetry(
            operation=usage_observer.operation,
            llm_call_id=llm_call_id,
            success=False,
            metrics=LlmUsageMetrics(duration_ms=duration_ms),
            provider=provider,
            model=model,
            cost_source="unavailable",
            error_type=type(exc).__name__,
        ),
    )


async def _attempt_litellm_accounting(
    usage_observer: LlmUsageObserver,
    build_telemetry: Callable[[], LlmUsageTelemetry],
) -> None:
    """Own provider-derived accounting construction, observation, and logging."""

    try:
        await usage_observer.record_llm_usage(build_telemetry())
    except Exception:  # noqa: BLE001
        logger.warning("Failed to record LiteLLM usage accounting.", exc_info=True)


def _validate_usage_observer(usage_observer: LlmUsageObserver) -> None:
    """Validate the app-owned observer contract before paid provider work."""

    if not inspect.iscoroutinefunction(usage_observer.record_llm_usage):
        raise LlmUsageObserverContractError("record_llm_usage must be async.")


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
