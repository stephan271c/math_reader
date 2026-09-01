"""Normalize provider usage and cost metadata for app LLM accounting.

The functions in this module accept raw SDK/provider objects at the LLM
boundary and return JSON-safe telemetry shapes. They keep fields as ``None``
when no provider value or supported derived/calculated value is available.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, TypedDict

from langchain_core.messages.ai import UsageMetadata


class LlmUsageTokenRecordKwargs(TypedDict):
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True, slots=True)
class NormalizedLlmUsage:
    """Provider-neutral token counts recorded by accounting adapters."""

    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None

    def as_record_kwargs(self) -> LlmUsageTokenRecordKwargs:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
        }


def normalize_llm_usage(usage: Any | None) -> NormalizedLlmUsage:
    """Read known usage shapes, rejecting malformed recognized token values."""

    input_tokens = _int_value(
        _first_present(usage, ("prompt_tokens", "input_tokens")),
        field_name="input tokens",
    )
    output_tokens = _int_value(
        _first_present(usage, ("completion_tokens", "output_tokens")),
        field_name="output tokens",
    )
    total_tokens = _int_value(
        _first_present(usage, ("total_tokens",)),
        field_name="total tokens",
    )
    cached_input_tokens = _int_value(
        _first_present(
            usage,
            (
                ("prompt_tokens_details", "cached_tokens"),
                ("input_tokens_details", "cached_tokens"),
                ("input_token_details", "cached_tokens"),
                ("input_token_details", "cache_read"),
            ),
        ),
        field_name="cached input tokens",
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
        ),
        field_name="reasoning tokens",
    )
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    return NormalizedLlmUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
    )


def response_cost_metadata(response: Any) -> dict[str, dict[str, str]]:
    """Project only validated cost into provider response metadata."""

    cost = _decimal_value(
        _first_present(
            response,
            (
                ("_hidden_params", "response_cost"),
                ("hidden_params", "response_cost"),
                ("response_cost",),
                ("cost",),
            ),
        ),
        field_name="response cost",
    )
    if cost is None:
        return {}
    return {"hidden_params": {"response_cost": str(cost)}}


def response_metadata_cost(
    metadata: Mapping[str, Any] | None,
) -> Decimal | None:
    """Return an explicit provider-reported cost when response metadata has one."""

    if metadata is None:
        return None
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
            cost = _decimal_value(value, field_name="response cost")
            if cost is not None:
                return cost
    return None


def litellm_completion_cost(
    completion: Any,
    completion_dump: Mapping[str, Any],
    *,
    normalized_usage: NormalizedLlmUsage | None = None,
) -> Decimal | None:
    """Prefer provider-reported LiteLLM cost, then fall back to LiteLLM calculation."""

    response_cost = _decimal_value(
        _first_present(
            completion_dump,
            (
                ("_hidden_params", "response_cost"),
                ("hidden_params", "response_cost"),
                ("response_cost",),
                ("cost",),
            ),
        ),
        field_name="LiteLLM response cost",
    )
    if response_cost is not None:
        return response_cost

    if normalized_usage is None:
        normalized_usage = normalize_llm_usage(
            _first_present(completion_dump, ("usage",))
        )
    if normalized_usage.input_tokens is None or normalized_usage.output_tokens is None:
        return None

    try:
        from litellm import completion_cost

        calculated = completion_cost(completion_response=completion)
    except Exception:  # noqa: BLE001
        return None

    calculated_cost = _decimal_value(calculated, field_name="calculated LiteLLM cost")
    if calculated_cost is None:
        return None
    return calculated_cost


def litellm_token_cost(
    *,
    model: str,
    normalized_usage: NormalizedLlmUsage,
) -> Decimal | None:
    """Calculate known-model text cost from normalized token counts."""

    if normalized_usage.input_tokens is None or normalized_usage.output_tokens is None:
        return None
    try:
        from litellm import cost_per_token

        input_cost, output_cost = cost_per_token(
            model=model,
            prompt_tokens=normalized_usage.input_tokens,
            completion_tokens=normalized_usage.output_tokens,
            cache_read_input_tokens=normalized_usage.cached_input_tokens or 0,
            call_type="responses",
        )
    except Exception:  # noqa: BLE001
        return None
    return _decimal_value(
        input_cost + output_cost,
        field_name="calculated token cost",
    )


def langchain_usage_metadata_from_raw_usage(usage: Any) -> UsageMetadata | None:
    """Build LangChain ``UsageMetadata`` only when required token totals exist."""

    try:
        normalized = normalize_llm_usage(usage)
    except (TypeError, ValueError):
        return None
    if (
        normalized.input_tokens is None
        or normalized.output_tokens is None
        or normalized.total_tokens is None
    ):
        return None

    usage_metadata: UsageMetadata = {
        "input_tokens": normalized.input_tokens,
        "output_tokens": normalized.output_tokens,
        "total_tokens": normalized.total_tokens,
    }
    if normalized.cached_input_tokens is not None:
        usage_metadata["input_token_details"] = {
            "cache_read": normalized.cached_input_tokens
        }
    if normalized.reasoning_tokens is not None:
        usage_metadata["output_token_details"] = {
            "reasoning": normalized.reasoning_tokens
        }
    return usage_metadata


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


def _attr(obj: Any, name: str) -> Any:
    value = _field_value(obj, name)
    if value is not _MISSING and value is not None:
        return value
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, Mapping):
        return extra.get(name)
    return None


def _int_value(value: Any, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise TypeError(f"{field_name} must be an integer when present.")


def _decimal_value(value: Any, *, field_name: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be numeric when present.")
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric when present.") from exc
