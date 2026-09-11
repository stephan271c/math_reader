"""LiteLLM request wrapper with framework-neutral usage callbacks.

The _record_litellm_* helpers notify a usage observer callback only. They do
not import app persistence recorders or directly persist database rows.
"""

from __future__ import annotations

from collections.abc import Callable
import inspect
import logging
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from .telemetry import LlmUsageMetrics, LlmUsageObserver, LlmUsageTelemetry
from .client_config import LiteLLMClientConfig, build_client_config
from .api_protocol import ApiProtocol
from .protocol_correction import (
    ProviderProtocolMismatchError,
    classify_protocol_mismatch,
)
from .litellm_retry import litellm_retry_options
from .usage import (
    litellm_completion_cost,
    normalize_llm_usage,
)

logger = logging.getLogger(__name__)

_dotenv_loaded = False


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

    return acompletion


async def send_llm_request(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
    *,
    llm_call_id: str | None = None,
    usage_observer: LlmUsageObserver | None = None,
    api_protocol: ApiProtocol | None = None,
) -> dict:
    """Send one LiteLLM request with one explicit library-owned retry count."""
    if usage_observer is not None:
        _validate_usage_observer(usage_observer)
    acompletion = _load_litellm_runtime()
    llm_call_id = llm_call_id or f"llm_{uuid4()}"
    request_start = perf_counter()
    request_options = {
        **(client.model_kwargs or {}),
        "custom_llm_provider": client.custom_llm_provider,
        "base_url": client.base_url,
        "api_key": client.api_key,
        "timeout": client.timeout,
        "extra_headers": client.extra_headers,
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "extra_body": client.extra_body,
        **litellm_retry_options(
            custom_llm_provider=client.custom_llm_provider,
            retries_after_initial=client.retries_after_initial,
            streaming=False,
            externally_scheduled=client.request_scheduler is not None,
        ),
    }
    try:
        completion = await acompletion(**request_options)
    except Exception as exc:  # noqa: BLE001
        mismatch = (
            None
            if api_protocol is None
            else classify_protocol_mismatch(
                exc,
                attempted_protocol=api_protocol,
            )
        )
        await _record_litellm_failure(
            llm_call_id=llm_call_id,
            usage_observer=usage_observer,
            duration_ms=_duration_ms(request_start),
            exc=exc,
        )
        if mismatch is not None:
            raise ProviderProtocolMismatchError(
                mismatch,
                provider_error=exc,
            ) from exc
        raise

    try:
        completion_dump = _completion_model_dump(completion)
    except Exception as exc:
        await _record_litellm_failure(
            llm_call_id=llm_call_id,
            usage_observer=usage_observer,
            duration_ms=_duration_ms(request_start),
            exc=exc,
        )
        raise

    await _record_litellm_usage(
        llm_call_id=llm_call_id,
        usage_observer=usage_observer,
        success=True,
        duration_ms=_duration_ms(request_start),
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
    completion: Any,
    completion_dump: dict[str, Any],
) -> None:
    """Attempt successful usage accounting without changing provider success."""

    if usage_observer is None:
        return

    def build_telemetry() -> LlmUsageTelemetry:
        normalized_usage = normalize_llm_usage(completion_dump.get("usage"))
        cost = litellm_completion_cost(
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
        )

    await _attempt_litellm_accounting(usage_observer, build_telemetry)


async def _record_litellm_failure(
    *,
    llm_call_id: str,
    usage_observer: LlmUsageObserver | None,
    duration_ms: int,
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
        logger.warning("Failed to record LiteLLM usage accounting.")


def _validate_usage_observer(usage_observer: LlmUsageObserver) -> None:
    """Validate the async usage observer contract before paid provider work."""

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
    "LiteLLMClientConfig",
    "LlmUsageObserverContractError",
    "build_client_config",
    "send_llm_request",
]
