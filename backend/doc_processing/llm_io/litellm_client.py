from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import logging
from time import perf_counter
from typing import Any
from uuid import uuid4

from .client_config import LiteLLMClientConfig, get_client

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
) -> dict:
    """Send a request to the OpenAI-compatible endpoint with retries."""
    acompletion, APIConnectionError, APIError, RateLimitError = _load_litellm_runtime()
    retry_delay = INITIAL_RETRY_DELAY
    llm_call_id = llm_call_id or f"llm_{uuid4()}"
    request_start = perf_counter()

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
                operation_context=_llm_usage_observer_context.get(),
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
                operation_context=_llm_usage_observer_context.get(),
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
                operation_context=_llm_usage_observer_context.get(),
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
                operation_context=_llm_usage_observer_context.get(),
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
                operation_context=_llm_usage_observer_context.get(),
                duration_ms=_duration_ms(request_start),
                provider=client.custom_llm_provider,
                model=model,
                exc=exc,
                observability_metadata=observability_metadata,
            )
            raise


def normalize_litellm_usage(usage: Any | None) -> dict[str, int | None]:
    input_tokens = _int_value(_first_present(usage, ("prompt_tokens", "input_tokens")))
    output_tokens = _int_value(
        _first_present(usage, ("completion_tokens", "output_tokens"))
    )
    total_tokens = _int_value(_first_present(usage, ("total_tokens",)))
    cached_input_tokens = _int_value(
        _first_present(
            usage,
            (
                ("prompt_tokens_details", "cached_tokens"),
                ("input_tokens_details", "cached_tokens"),
                ("input_token_details", "cached_tokens"),
                ("input_token_details", "cache_read"),
            ),
        )
    )
    reasoning_tokens = _int_value(
        _first_present(
            usage,
            (
                ("completion_tokens_details", "reasoning_tokens"),
                ("output_tokens_details", "reasoning_tokens"),
                ("output_token_details", "reasoning_tokens"),
                ("output_token_details", "reasoning"),
            ),
        )
    )
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
    }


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
    raw_usage_value = _first_present(completion_dump, ("usage",))
    raw_usage = _dict_or_none(raw_usage_value)
    normalized_usage = normalize_litellm_usage(raw_usage_value)
    cost_usd, cost_source = _completion_cost(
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
        raw_response_metadata_json=_safe_response_metadata(completion_dump),
        observability_metadata_json=observability_metadata,
        **normalized_usage,
    )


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


def _completion_cost(
    completion: Any,
    completion_dump: Mapping[str, Any],
    *,
    normalized_usage: Mapping[str, int | None] | None = None,
) -> tuple[Decimal | None, str]:
    response_cost = _decimal_value(
        _first_present(
            completion_dump,
            (
                ("_hidden_params", "response_cost"),
                ("hidden_params", "response_cost"),
                ("response_cost",),
                ("cost",),
            ),
        )
    )
    if response_cost is not None:
        return response_cost, "litellm_response"

    if normalized_usage is None:
        normalized_usage = normalize_litellm_usage(
            _first_present(completion_dump, ("usage",))
        )
    if not _usage_has_reliable_cost_tokens(normalized_usage):
        return None, "unavailable"

    try:
        from litellm import completion_cost

        calculated = completion_cost(completion_response=completion)
    except Exception:  # noqa: BLE001
        return None, "unavailable"

    calculated_cost = _decimal_value(calculated)
    if calculated_cost is None:
        return None, "unavailable"
    return calculated_cost, "litellm_calculated"


def _safe_response_metadata(completion_dump: Mapping[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in ("id", "object", "created", "model", "system_fingerprint"):
        if key in completion_dump:
            metadata[key] = _json_safe(completion_dump[key])

    choices = completion_dump.get("choices")
    if isinstance(choices, list):
        finish_reasons: list[Any] = []
        for choice in choices:
            if isinstance(choice, Mapping):
                finish_reasons.append(_json_safe(choice.get("finish_reason")))
        if finish_reasons:
            metadata["finish_reasons"] = finish_reasons

    hidden_params = _dict_or_none(
        completion_dump.get("_hidden_params") or completion_dump.get("hidden_params")
    )
    if hidden_params is not None:
        safe_hidden = {
            key: _json_safe(hidden_params[key])
            for key in (
                "response_cost",
                "cache_hit",
                "custom_llm_provider",
                "model_id",
            )
            if key in hidden_params
        }
        if safe_hidden:
            metadata["hidden_params"] = safe_hidden

    return metadata


def _usage_has_reliable_cost_tokens(usage: Mapping[str, int | None]) -> bool:
    return (
        usage.get("input_tokens") is not None and usage.get("output_tokens") is not None
    )


_MISSING = object()


def _first_present(source: Any, paths: tuple[Any, ...]) -> Any:
    for path in paths:
        if isinstance(path, str):
            path = (path,)
        value: Any = source
        found = True
        for key in path:
            next_value = _field_value(value, key)
            if next_value is not _MISSING:
                value = next_value
                continue
            found = False
            break
        if found:
            return value
    return None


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


def _field_value(source: Any, key: Any) -> Any:
    if isinstance(source, Mapping):
        if key in source:
            return source[key]
        return _MISSING
    if not isinstance(key, str) or source is None:
        return _MISSING
    try:
        return getattr(source, key)
    except AttributeError:
        return _MISSING


def _int_value(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _decimal_value(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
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
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


__all__ = [
    "INITIAL_RETRY_DELAY",
    "LiteLLMClientConfig",
    "MAX_RETRIES",
    "bind_litellm_usage_observer",
    "get_client",
    "normalize_litellm_usage",
    "send_llm_request",
]
