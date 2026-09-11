"""Protocol-neutral text generation for statement extraction."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import inspect
import logging
from time import perf_counter
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .telemetry import LlmUsageMetrics, LlmUsageObserver, LlmUsageTelemetry
from .client_config import LiteLLMClientConfig
from .api_protocol import ApiProtocol
from .protocol_correction import (
    ProviderProtocolMismatchError,
    classify_protocol_mismatch,
)
from .responses_adapter import responses_chat_openai_kwargs
from .litellm_client import LlmUsageObserverContractError, send_llm_request
from .usage import litellm_token_cost, normalize_llm_usage, response_metadata_cost

logger = logging.getLogger(__name__)

_KNOWN_TOOL_BLOCK_TYPES = frozenset(
    {
        "invalid_tool_call",
        "server_tool_call",
        "server_tool_result",
        "tool_call",
    }
)


@dataclass(frozen=True, slots=True)
class TextGenerationResult:
    """One provider-neutral complete generation consumed by extraction."""

    text: str
    model: str
    usage: dict[str, object]
    finish_reason: str | None
    reasoning: list[object]
    api_protocol: ApiProtocol = "chat_completions"


class TextGenerationResponseError(RuntimeError):
    """The selected adapter returned no safe complete extraction text."""


async def generate_text(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
    *,
    llm_call_id: str | None = None,
    usage_observer: LlmUsageObserver | None = None,
) -> TextGenerationResult:
    """Generate text through exactly the protocol captured for this attempt."""

    try:
        return await _generate_text_with_protocol(
            client,
            content,
            system_prompt,
            model,
            llm_call_id=llm_call_id,
            usage_observer=usage_observer,
        )
    except ProviderProtocolMismatchError as mismatch_error:
        corrected_client = replace(
            client,
            api_protocol=mismatch_error.mismatch.required_protocol,
        )
        try:
            result = await _generate_text_with_protocol(
                corrected_client,
                content,
                system_prompt,
                model,
                llm_call_id=llm_call_id,
                usage_observer=usage_observer,
            )
        except ProviderProtocolMismatchError as alternate_mismatch:
            raise alternate_mismatch.provider_error from alternate_mismatch
        client.api_protocol = corrected_client.api_protocol
        return result


async def _generate_text_with_protocol(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
    *,
    llm_call_id: str | None,
    usage_observer: LlmUsageObserver | None,
) -> TextGenerationResult:
    if client.request_scheduler is not None:
        return await client.request_scheduler.run(
            lambda: _generate_text_once(
                client,
                content,
                system_prompt,
                model,
                llm_call_id=llm_call_id,
                usage_observer=usage_observer,
            )
        )
    return await _generate_text_once(
        client,
        content,
        system_prompt,
        model,
        llm_call_id=llm_call_id,
        usage_observer=usage_observer,
    )


async def _generate_text_once(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
    *,
    llm_call_id: str | None,
    usage_observer: LlmUsageObserver | None,
) -> TextGenerationResult:
    if client.api_protocol == "chat_completions":
        completion = await send_llm_request(
            client,
            content,
            system_prompt,
            model,
            llm_call_id=llm_call_id,
            usage_observer=usage_observer,
            api_protocol="chat_completions",
        )
        return replace(
            _chat_completion_result(completion),
            api_protocol="chat_completions",
        )
    if client.api_protocol == "responses":
        return replace(
            await _send_responses_request(
                client,
                content,
                system_prompt,
                model,
                llm_call_id=llm_call_id,
                usage_observer=usage_observer,
            ),
            api_protocol="responses",
        )
    raise ValueError(f"Unsupported LLM API protocol: {client.api_protocol!r}.")


def _chat_completion_result(completion: dict[str, Any]) -> TextGenerationResult:
    choices = completion.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise TextGenerationResponseError(
            "Chat Completions extraction returned no completion choice."
        )
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise TextGenerationResponseError(
            "Chat Completions extraction returned no assistant message."
        )
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal.strip():
        raise TextGenerationResponseError(
            "Chat Completions extraction was refused by the provider."
        )
    content = message.get("content")
    if content is None:
        raise TextGenerationResponseError(
            "Chat Completions extraction returned no message content."
        )
    text, block_reasoning = _content_text_and_reasoning(content)
    if not text.strip():
        raise TextGenerationResponseError(
            "Chat Completions extraction returned no nonempty text."
        )
    reasoning = _reasoning_values(message.get("reasoning_content"))
    reasoning.extend(block_reasoning)
    raw_usage = completion.get("usage")
    usage = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
    raw_model = completion.get("model")
    finish_reason = choice.get("finish_reason")
    return TextGenerationResult(
        text=text,
        model=raw_model if isinstance(raw_model, str) else "",
        usage=usage,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        reasoning=reasoning,
    )


async def _send_responses_request(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
    *,
    llm_call_id: str | None,
    usage_observer: LlmUsageObserver | None,
) -> TextGenerationResult:
    if usage_observer is not None and not inspect.iscoroutinefunction(
        usage_observer.record_llm_usage
    ):
        raise LlmUsageObserverContractError("record_llm_usage must be async.")

    response_model = _create_responses_model(client, model)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=content)]
    call_id = llm_call_id or f"llm_{uuid4()}"
    request_start = perf_counter()
    try:
        raw_message = await response_model.ainvoke(messages)
        if not isinstance(raw_message, AIMessage):
            raise TypeError(
                "Responses extraction returned an unsupported message object."
            )
        message = raw_message
    except Exception as exc:  # noqa: BLE001
        mismatch = classify_protocol_mismatch(
            exc,
            attempted_protocol="responses",
        )
        await _record_response_failure(
            usage_observer,
            llm_call_id=call_id,
            duration_ms=_duration_ms(request_start),
            exc=exc,
            message=None,
        )
        if mismatch is not None:
            raise ProviderProtocolMismatchError(
                mismatch,
                provider_error=exc,
            ) from exc
        raise
    await _record_response_success(
        usage_observer,
        llm_call_id=call_id,
        duration_ms=_duration_ms(request_start),
        message=message,
    )
    return _responses_message_result(message, requested_model=model)


def _create_responses_model(
    client: LiteLLMClientConfig,
    model: str,
) -> ChatOpenAI:
    return ChatOpenAI(
        **responses_chat_openai_kwargs(
            adapter_family=client.adapter_family or client.custom_llm_provider,
            model=model,
            api_key=client.api_key,
            base_url=client.base_url or "",
            timeout=client.timeout,
            reasoning_effort=client.reasoning_effort,
            reasoning_control_kind=client.reasoning_control_kind,
            thinking_enabled=client.thinking_enabled,
            streaming=False,
            retries_after_initial=client.retries_after_initial,
        )
    )


def _responses_message_result(
    message: AIMessage,
    *,
    requested_model: str,
) -> TextGenerationResult:
    blocks = message.content_blocks
    if not isinstance(blocks, list):
        raise TextGenerationResponseError(
            "Responses extraction returned malformed content blocks."
        )
    text_parts: list[str] = []
    reasoning: list[object] = []
    for raw_block in blocks:
        if not isinstance(raw_block, Mapping):
            raise TextGenerationResponseError(
                "Responses extraction returned a malformed output item."
            )
        block = raw_block
        block_type = block.get("type")
        if block_type == "non_standard":
            nested = block.get("value")
            if not isinstance(nested, Mapping):
                raise TextGenerationResponseError(
                    "Responses extraction returned a malformed output item."
                )
            block = nested
            block_type = block.get("type")
        if block_type in {"text", "output_text"}:
            text = block.get("text")
            if not isinstance(text, str):
                raise TextGenerationResponseError(
                    "Responses extraction returned malformed text content."
                )
            text_parts.append(text)
            continue
        if block_type in {"reasoning", "thinking"}:
            normalized = _normalized_reasoning_block(block)
            if normalized is not None:
                reasoning.append(normalized)
            continue
        if block_type in _KNOWN_TOOL_BLOCK_TYPES:
            continue
        if block_type in {"refusal", "output_refusal"}:
            raise TextGenerationResponseError(
                "Responses extraction was refused by the provider."
            )
        raise TextGenerationResponseError(
            f"Responses extraction returned unsupported output item type "
            f"{block_type!r}."
        )

    text = "\n".join(part for part in text_parts if part)
    metadata = message.response_metadata
    status = _first_string(metadata, "status", "finish_reason")
    if not text.strip():
        detail = " incomplete" if status == "incomplete" else ""
        raise TextGenerationResponseError(
            f"Responses extraction returned{detail} without nonempty text."
        )
    usage = dict(message.usage_metadata or {})
    model = _first_string(metadata, "model_name", "model") or requested_model
    return TextGenerationResult(
        text=text,
        model=model,
        usage=usage,
        finish_reason=status or "completed",
        reasoning=reasoning,
    )


def _content_text_and_reasoning(content: object) -> tuple[str, list[object]]:
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise TextGenerationResponseError(
            "Chat Completions extraction returned malformed message content."
        )
    text_parts: list[str] = []
    reasoning: list[object] = []
    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            raise TextGenerationResponseError(
                "Chat Completions extraction returned a malformed content block."
            )
        block_type = block.get("type")
        if block_type in {"text", "output_text"}:
            text = block.get("text")
            if not isinstance(text, str):
                raise TextGenerationResponseError(
                    "Chat Completions extraction returned malformed text content."
                )
            text_parts.append(text)
        elif block_type in {"reasoning", "thinking"}:
            normalized = _normalized_reasoning_block(block)
            if normalized is not None:
                reasoning.append(normalized)
        elif block_type in _KNOWN_TOOL_BLOCK_TYPES:
            continue
        elif block_type in {"refusal", "output_refusal"}:
            raise TextGenerationResponseError(
                "Chat Completions extraction was refused by the provider."
            )
        else:
            raise TextGenerationResponseError(
                "Chat Completions extraction returned unsupported content block "
                f"type {block_type!r}."
            )
    return "\n".join(text_parts), reasoning


def _normalized_reasoning_block(block: Mapping[str, Any]) -> dict[str, object] | None:
    text = _first_string(block, "reasoning", "thinking", "text")
    if text is None:
        summary = block.get("summary")
        if isinstance(summary, list):
            summaries: list[str] = []
            for item in summary:
                if not isinstance(item, Mapping):
                    continue
                summary_text = item.get("text")
                if isinstance(summary_text, str):
                    summaries.append(summary_text)
            text = "\n".join(summaries) or None
    return None if text is None else {"type": "reasoning", "text": text}


def _reasoning_values(value: object) -> list[object]:
    if isinstance(value, str) and value.strip():
        return [{"type": "reasoning", "text": value}]
    if isinstance(value, list):
        return list(value)
    return []


def _first_string(source: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = source.get(key)
        if isinstance(value, str) and value:
            return value
    return None


async def _record_response_success(
    observer: LlmUsageObserver | None,
    *,
    llm_call_id: str,
    duration_ms: int,
    message: AIMessage,
) -> None:
    if observer is None:
        return
    await _attempt_accounting(
        observer,
        lambda: _response_telemetry(
            observer,
            llm_call_id=llm_call_id,
            duration_ms=duration_ms,
            success=True,
            message=message,
        ),
    )


async def _record_response_failure(
    observer: LlmUsageObserver | None,
    *,
    llm_call_id: str,
    duration_ms: int,
    exc: BaseException,
    message: AIMessage | None,
) -> None:
    if observer is None:
        return
    await _attempt_accounting(
        observer,
        lambda: _response_telemetry(
            observer,
            llm_call_id=llm_call_id,
            duration_ms=duration_ms,
            success=False,
            message=message,
            error_type=type(exc).__name__,
        ),
    )


def _response_telemetry(
    observer: LlmUsageObserver,
    *,
    llm_call_id: str,
    duration_ms: int,
    success: bool,
    message: AIMessage | None,
    error_type: str | None = None,
) -> LlmUsageTelemetry:
    usage = normalize_llm_usage(None if message is None else message.usage_metadata)
    metadata = None if message is None else message.response_metadata
    model = None if metadata is None else _first_string(metadata, "model_name", "model")
    cost = response_metadata_cost(metadata)
    if cost is None and model is not None:
        cost = litellm_token_cost(model=model, normalized_usage=usage)
    return LlmUsageTelemetry(
        operation=observer.operation,
        llm_call_id=llm_call_id,
        success=success,
        metrics=LlmUsageMetrics(
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            total_tokens=usage.total_tokens,
            duration_ms=duration_ms,
            cost=cost,
        ),
        error_type=error_type,
    )


async def _attempt_accounting(
    observer: LlmUsageObserver,
    build_telemetry: Callable[[], LlmUsageTelemetry],
) -> None:
    try:
        await observer.record_llm_usage(build_telemetry())
    except Exception:  # noqa: BLE001
        logger.warning("Failed to record Responses usage accounting.")


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


__all__ = [
    "TextGenerationResponseError",
    "TextGenerationResult",
    "generate_text",
]
