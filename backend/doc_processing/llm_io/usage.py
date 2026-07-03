"""Normalize provider usage and cost metadata for app observability.

The functions in this module accept raw SDK/provider objects at the LLM
boundary and return JSON-safe telemetry shapes. They keep fields as ``None``
when no provider value or supported derived/calculated value is available.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, TypedDict
from uuid import UUID

from langchain_core.messages.ai import UsageMetadata


class LlmUsageTokenRecordKwargs(TypedDict):
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True, slots=True)
class NormalizedLlmUsage:
    """Provider-neutral token counts recorded by observability adapters."""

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
    """Read known OpenAI/LangChain/LiteLLM usage shapes into one token contract."""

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

    return NormalizedLlmUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
    )


def dict_or_none(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return {str(key): json_safe(item) for key, item in dumped.items()}
    if hasattr(value, "__dict__"):
        return {
            str(key): json_safe(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return None


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return {str(key): json_safe(item) for key, item in dumped.items()}
    if hasattr(value, "__dict__"):
        return {
            str(key): json_safe(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, UUID | Decimal):
        return str(value)
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def safe_litellm_response_metadata(
    completion_dump: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep LiteLLM response metadata that is useful and safe to serialize."""

    metadata: dict[str, Any] = {}
    for key in ("id", "object", "created", "model", "system_fingerprint"):
        if key in completion_dump:
            metadata[key] = json_safe(completion_dump[key])

    choices = completion_dump.get("choices")
    if isinstance(choices, list):
        finish_reasons: list[Any] = []
        for choice in choices:
            if isinstance(choice, Mapping):
                finish_reasons.append(json_safe(choice.get("finish_reason")))
        if finish_reasons:
            metadata["finish_reasons"] = finish_reasons

    hidden_params = dict_or_none(
        completion_dump.get("_hidden_params") or completion_dump.get("hidden_params")
    )
    _add_safe_hidden_params(metadata, hidden_params)
    return metadata


def safe_chat_response_metadata(metadata: Any) -> dict[str, Any] | None:
    """Keep LangChain chat metadata in the same JSON-safe observability shape."""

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
            safe[key] = json_safe(metadata[key])

    for usage_key in ("token_usage", "usage"):
        usage = dict_or_none(metadata.get(usage_key))
        if usage is not None:
            safe[usage_key] = usage

    hidden_params = dict_or_none(
        metadata.get("_hidden_params") or metadata.get("hidden_params")
    )
    _add_safe_hidden_params(safe, hidden_params)
    return safe or None


def safe_zai_response_metadata(response: Any, *, usage: Any) -> dict[str, Any]:
    """Serialize Z.AI response metadata without depending on a specific SDK type."""

    metadata: dict[str, Any] = {}
    for key in ("id", "object", "created", "model", "system_fingerprint"):
        value = _attr(response, key)
        if value is not None:
            metadata[key] = json_safe(value)

    raw_usage = dict_or_none(usage)
    if raw_usage is not None:
        metadata["token_usage"] = raw_usage

    hidden_params = dict_or_none(
        _attr(response, "_hidden_params") or _attr(response, "hidden_params")
    )
    _add_safe_hidden_params(metadata, hidden_params)
    return metadata


def response_metadata_cost(
    metadata: Mapping[str, Any] | None,
) -> tuple[Decimal | None, str]:
    """Return an explicit provider-reported cost when response metadata has one."""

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


def litellm_completion_cost(
    completion: Any,
    completion_dump: Mapping[str, Any],
    *,
    normalized_usage: NormalizedLlmUsage | None = None,
) -> tuple[Decimal | None, str]:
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
        )
    )
    if response_cost is not None:
        return response_cost, "litellm_response"

    if normalized_usage is None:
        normalized_usage = normalize_llm_usage(
            _first_present(completion_dump, ("usage",))
        )
    if normalized_usage.input_tokens is None or normalized_usage.output_tokens is None:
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


def langchain_usage_metadata_from_raw_usage(usage: Any) -> UsageMetadata | None:
    """Build LangChain ``UsageMetadata`` only when required token totals exist."""

    normalized = normalize_llm_usage(usage)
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


def _add_safe_hidden_params(
    metadata: dict[str, Any],
    hidden_params: dict[str, Any] | None,
) -> None:
    if hidden_params is None:
        return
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
        metadata["hidden_params"] = safe_hidden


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
