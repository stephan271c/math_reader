from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from litellm import acompletion, completion

from doc_processing.llm_io.litellm_client import normalize_litellm_usage


class ZaiChatModel(BaseChatModel):
    """LangChain chat model boundary for Z.ai's OpenAI-compatible chat API."""

    model: str
    api_key: str
    base_url: str
    request_timeout: float
    max_retries: int = 3
    extra_body: dict[str, Any] | None = None

    @property
    def _llm_type(self) -> str:
        return "zai-chat-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "max_retries": self.max_retries,
        }

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any],
        *,
        tool_choice: str | dict[str, Any] | bool | None = None,
        **kwargs: Any,
    ) -> Runnable:
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        if tool_choice == "any" or tool_choice is True:
            tool_choice = "required"
        if tool_choice is False:
            tool_choice = None
        return super().bind(
            tools=formatted_tools,
            tool_choice=tool_choice,
            **kwargs,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del run_manager
        response = completion(
            **self._request_payload(messages, stop=stop, stream=False, **kwargs)
        )
        choices = _attr(response, "choices") or []
        choice = choices[0]
        message = _message_from_zai_response(_attr(choice, "message"))
        _attach_zai_response_observability(message, response)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        stream = await acompletion(
            **self._request_payload(messages, stop=stop, stream=True, **kwargs)
        )
        async for response_chunk in stream:
            for generation_chunk in _generation_chunks_from_zai_chunk(response_chunk):
                if run_manager is not None:
                    await run_manager.on_llm_new_token(
                        generation_chunk.text,
                        chunk=generation_chunk,
                    )
                yield generation_chunk

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        raise NotImplementedError("Use async streaming for Z.ai chat models.")

    def _request_payload(
        self,
        messages: list[BaseMessage],
        *,
        stop: list[str] | None,
        stream: bool,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages_to_zai_payload(messages),
            "custom_llm_provider": "zai",
            "base_url": self.base_url,
            "api_key": self.api_key,
            "timeout": self.request_timeout,
            "max_retries": self.max_retries,
        }
        extra_body = dict(self.extra_body or {})
        if stream:
            payload["stream"] = True
            payload["stream_options"] = kwargs.get(
                "stream_options",
                {"include_usage": True},
            )
        if stop:
            payload["stop"] = stop
        tools = kwargs.get("tools")
        if tools:
            payload["tools"] = tools
            # Z.ai streams function-call arguments separately when `tool_stream`
            # is enabled. See:
            # https://docs.z.ai/guides/capabilities/stream-tool
            extra_body.setdefault("tool_stream", True)
        tool_choice = kwargs.get("tool_choice")
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if extra_body:
            payload["extra_body"] = extra_body
        return payload


def messages_to_zai_payload(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    return [_message_to_zai_payload(message) for message in messages]


def _message_to_zai_payload(message: BaseMessage) -> dict[str, Any]:
    content, reasoning_content = _content_and_reasoning(message.content)
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": content}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": content}
    if isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "tool_call_id": str(message.tool_call_id),
            "content": content,
        }
    if isinstance(message, AIMessage):
        payload: dict[str, Any] = {"role": "assistant", "content": content}
        extra_reasoning = _string_from_mapping(
            getattr(message, "additional_kwargs", {}),
            "reasoning_content",
        )
        # Z.ai's interleaved/preserved thinking flow requires returning the
        # historical `reasoning_content` with assistant tool-call messages.
        # See: https://docs.z.ai/guides/capabilities/thinking-mode#interleaved-thinking
        combined_reasoning = reasoning_content + extra_reasoning
        if combined_reasoning:
            payload["reasoning_content"] = combined_reasoning
        tool_calls = _zai_tool_calls_from_ai_message(message)
        if tool_calls:
            payload["tool_calls"] = tool_calls
        return payload

    role = getattr(message, "type", "user")
    return {"role": str(role), "content": content}


def _content_and_reasoning(content: object) -> tuple[str, str]:
    if isinstance(content, str):
        return content, ""
    if not isinstance(content, list):
        return (str(content) if content is not None else ""), ""

    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            text_parts.append(item)
            continue
        if not isinstance(item, Mapping):
            continue

        block = item
        block_type = block.get("type")
        if block_type == "non_standard" and isinstance(block.get("value"), Mapping):
            block = block["value"]
            block_type = block.get("type")

        if block_type in {"reasoning", "thinking"}:
            reasoning_text = _block_text(
                block,
                ("reasoning", "thinking", "text", "content"),
            )
            if reasoning_text:
                reasoning_parts.append(reasoning_text)
            continue

        text = _block_text(block, ("text", "content"))
        if text:
            text_parts.append(text)

    return "".join(text_parts), "".join(reasoning_parts)


def _block_text(block: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = block.get(key)
        if isinstance(value, str):
            return value
    return ""


def _string_from_mapping(mapping: object, key: str) -> str:
    if isinstance(mapping, Mapping):
        value = mapping.get(key)
        if isinstance(value, str):
            return value
    return ""


def _zai_tool_calls_from_ai_message(message: AIMessage) -> list[dict[str, Any]]:
    if message.tool_calls:
        return [_zai_tool_call_from_langchain(call) for call in message.tool_calls]

    raw_tool_calls = getattr(message, "additional_kwargs", {}).get("tool_calls", [])
    if not isinstance(raw_tool_calls, list):
        return []
    return [
        call
        for call in (_normalize_raw_tool_call(raw_call) for raw_call in raw_tool_calls)
        if call is not None
    ]


def _zai_tool_call_from_langchain(call: Mapping[str, Any]) -> dict[str, Any]:
    args = call.get("args", {})
    return {
        "id": str(call.get("id") or ""),
        "type": "function",
        "function": {
            "name": str(call.get("name") or ""),
            "arguments": _json_arguments(args),
        },
    }


def _normalize_raw_tool_call(raw_call: object) -> dict[str, Any] | None:
    if not isinstance(raw_call, Mapping):
        return None
    function = raw_call.get("function")
    if not isinstance(function, Mapping):
        return None
    return {
        "id": str(raw_call.get("id") or ""),
        "type": "function",
        "function": {
            "name": str(function.get("name") or ""),
            "arguments": str(function.get("arguments") or "{}"),
        },
    }


def _json_arguments(args: object) -> str:
    if isinstance(args, str):
        return args
    return json.dumps(args if isinstance(args, dict) else {}, separators=(",", ":"))


def _message_from_zai_response(message: Any) -> AIMessage:
    content = _attr(message, "content") or ""
    reasoning_content = _attr(message, "reasoning_content")
    tool_calls = [
        call
        for call in (
            _langchain_tool_call_from_response(tc) for tc in _tool_calls(message)
        )
        if call is not None
    ]
    content_blocks: list[dict[str, Any]] = []
    if isinstance(reasoning_content, str) and reasoning_content:
        content_blocks.append({"type": "reasoning", "reasoning": reasoning_content})
    if isinstance(content, str) and content:
        content_blocks.append({"type": "text", "text": content})
    return AIMessage(
        content=content_blocks or content,
        additional_kwargs=(
            {"reasoning_content": reasoning_content}
            if isinstance(reasoning_content, str) and reasoning_content
            else {}
        ),
        tool_calls=tool_calls,
    )


def _generation_chunks_from_zai_chunk(chunk: Any) -> list[ChatGenerationChunk]:
    usage = _attr(chunk, "usage")
    usage_metadata = _usage_metadata_from_raw_usage(usage)
    choices = _attr(chunk, "choices") or []
    if not choices:
        if usage_metadata is not None or usage is not None:
            message = AIMessageChunk(content="")
            _attach_zai_chunk_usage(message, usage, usage_metadata)
            return [ChatGenerationChunk(message=message)]
        return []

    delta = _attr(choices[0], "delta")
    if delta is None:
        return []

    chunks: list[ChatGenerationChunk] = []
    reasoning_content = _attr(delta, "reasoning_content")
    if isinstance(reasoning_content, str) and reasoning_content:
        message = AIMessageChunk(
            content="",
            content_blocks=[{"type": "reasoning", "reasoning": reasoning_content}],
            additional_kwargs={"reasoning_content": reasoning_content},
        )
        _attach_zai_chunk_usage(message, usage, usage_metadata)
        chunks.append(ChatGenerationChunk(message=message))
        usage = None
        usage_metadata = None

    content = _attr(delta, "content")
    if isinstance(content, str) and content:
        message = AIMessageChunk(
            content=content,
            content_blocks=[{"type": "text", "text": content}],
        )
        _attach_zai_chunk_usage(message, usage, usage_metadata)
        chunks.append(ChatGenerationChunk(message=message))
        usage = None
        usage_metadata = None

    tool_call_chunks = [
        call
        for call in (
            _langchain_tool_call_chunk_from_delta(tc) for tc in _tool_calls(delta)
        )
        if call is not None
    ]
    if tool_call_chunks:
        message = AIMessageChunk(
            content="",
            tool_call_chunks=tool_call_chunks,
        )
        _attach_zai_chunk_usage(message, usage, usage_metadata)
        chunks.append(ChatGenerationChunk(message=message))
        usage = None
        usage_metadata = None

    if not chunks and (usage_metadata is not None or usage is not None):
        message = AIMessageChunk(content="")
        _attach_zai_chunk_usage(message, usage, usage_metadata)
        chunks.append(ChatGenerationChunk(message=message))

    return chunks


def _attach_zai_response_observability(message: AIMessage, response: Any) -> None:
    usage = _attr(response, "usage")
    usage_metadata = _usage_metadata_from_raw_usage(usage)
    if usage_metadata is not None:
        message.usage_metadata = usage_metadata
    metadata = _safe_zai_response_metadata(response, usage=usage)
    if metadata:
        message.response_metadata = metadata


def _attach_zai_chunk_usage(
    message: AIMessageChunk,
    usage: Any,
    usage_metadata: dict[str, Any] | None,
) -> None:
    if usage_metadata is not None:
        message.usage_metadata = usage_metadata
    raw_usage = _dict_or_none(usage)
    if raw_usage is not None:
        metadata = dict(getattr(message, "response_metadata", {}) or {})
        metadata["token_usage"] = raw_usage
        message.response_metadata = metadata


def _usage_metadata_from_raw_usage(usage: Any) -> dict[str, Any] | None:
    normalized = normalize_litellm_usage(usage)
    input_tokens = normalized["input_tokens"]
    output_tokens = normalized["output_tokens"]
    total_tokens = normalized["total_tokens"]
    if input_tokens is None or output_tokens is None or total_tokens is None:
        return None

    usage_metadata: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    if normalized["cached_input_tokens"] is not None:
        usage_metadata["input_token_details"] = {
            "cache_read": normalized["cached_input_tokens"]
        }
    if normalized["reasoning_tokens"] is not None:
        usage_metadata["output_token_details"] = {
            "reasoning": normalized["reasoning_tokens"]
        }
    return usage_metadata


def _safe_zai_response_metadata(
    response: Any,
    *,
    usage: Any,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in ("id", "object", "created", "model", "system_fingerprint"):
        value = _attr(response, key)
        if value is not None:
            metadata[key] = _json_safe(value)

    raw_usage = _dict_or_none(usage)
    if raw_usage is not None:
        metadata["token_usage"] = raw_usage

    hidden_params = _dict_or_none(
        _attr(response, "_hidden_params") or _attr(response, "hidden_params")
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
            metadata["hidden_params"] = safe_hidden

    return metadata


def _langchain_tool_call_from_response(tool_call: Any) -> dict[str, Any] | None:
    call_id = _attr(tool_call, "id")
    function = _attr(tool_call, "function")
    name = _attr(function, "name")
    arguments = _attr(function, "arguments") or "{}"
    if not isinstance(name, str) or not name:
        return None
    return {
        "id": str(call_id) if call_id is not None else None,
        "name": name,
        "args": _parse_arguments(arguments),
        "type": "tool_call",
    }


def _langchain_tool_call_chunk_from_delta(tool_call: Any) -> dict[str, Any] | None:
    function = _attr(tool_call, "function")
    call_id = _attr(tool_call, "id")
    name = _attr(function, "name")
    arguments = _attr(function, "arguments")
    index = _attr(tool_call, "index")
    return {
        "id": str(call_id) if call_id else None,
        "name": name if isinstance(name, str) and name else None,
        "args": arguments if isinstance(arguments, str) else "",
        "index": index if isinstance(index, int) else None,
        "type": "tool_call_chunk",
    }


def _tool_calls(message_or_delta: Any) -> list[Any]:
    tool_calls = _attr(message_or_delta, "tool_calls")
    return tool_calls if isinstance(tool_calls, list) else []


def _parse_arguments(arguments: object) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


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
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def _attr(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is not None:
        return value
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, Mapping):
        return extra.get(name)
    return None


__all__ = [
    "ZaiChatModel",
    "messages_to_zai_payload",
]
