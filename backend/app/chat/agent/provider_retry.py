"""Bound transient provider retries to one model call before usable output."""

from __future__ import annotations

import asyncio
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from enum import StrEnum
from time import sleep
from typing import Any, Protocol, TypeGuard, TypeVar

from litellm.exceptions import (
    APIConnectionError,
    BadGatewayError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from openai import (
    APIConnectionError as OpenAIAPIConnectionError,
    APIStatusError as OpenAIAPIStatusError,
    APITimeoutError as OpenAIAPITimeoutError,
    InternalServerError as OpenAIInternalServerError,
    RateLimitError as OpenAIRateLimitError,
)

from doc_processing.llm_io.api_protocol import ApiProtocol
from doc_processing.llm_io.protocol_correction import (
    ProviderProtocolMismatchError,
    classify_protocol_mismatch,
)


PROVIDER_RETRY_INITIAL_DELAY_SECONDS = 0.25
_RETRYABLE_PROVIDER_ERRORS = (
    Timeout,
    APIConnectionError,
    BadGatewayError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    OpenAIAPIConnectionError,
    OpenAIAPITimeoutError,
    OpenAIInternalServerError,
    OpenAIRateLimitError,
)

T = TypeVar("T")
PROVIDER_RETRY_COUNT_METADATA_KEY = "math_reader_provider_retry_count"


class ProviderRetryKind(StrEnum):
    """Low-cardinality retry mechanisms safe for internal diagnostics."""

    TRANSIENT_SAME_ROUTE = "transient_same_route"
    PROTOCOL_CORRECTION = "protocol_correction"


_provider_retry_observer: ContextVar[Callable[[ProviderRetryKind], None] | None] = (
    ContextVar("pdf_chat_provider_retry_observer", default=None)
)


class _AsyncClosable(Protocol):
    async def aclose(self) -> object: ...


@contextmanager
def observe_provider_retries(
    observer: Callable[[ProviderRetryKind], None],
) -> Iterator[None]:
    """Record secret-free retry facts for the current model-call context."""

    token = _provider_retry_observer.set(observer)
    try:
        yield
    finally:
        _provider_retry_observer.reset(token)


def _record_provider_retry(kind: ProviderRetryKind) -> None:
    observer = _provider_retry_observer.get()
    if observer is not None:
        observer(kind)


def stream_provider_call(
    create_stream: Callable[[], Iterator[T]],
    *,
    retries_after_initial: int,
    has_usable_output: Callable[[object], bool] | None = None,
    api_protocol: ApiProtocol | None = None,
) -> Iterator[T]:
    """Retry a provider stream only until its first usable output chunk."""

    _require_nonnegative_retry_count(retries_after_initial)
    usable_output = has_usable_output or provider_chunk_has_usable_output
    for retry_index in range(retries_after_initial + 1):
        stream: Iterator[T] | None = None
        usable_output_emitted = False
        buffered: list[T] = []
        try:
            stream = create_stream()
            for chunk in stream:
                buffered.append(chunk)
                if not usable_output(chunk):
                    continue
                usable_output_emitted = True
                yield from buffered
                buffered.clear()
                break
            else:
                yield from buffered
                return

            yield from stream
            return
        except GeneratorExit:
            _close_stream(stream)
            raise
        except Exception as error:
            _close_stream(stream)
            if not usable_output_emitted:
                _raise_protocol_mismatch(
                    error,
                    api_protocol=api_protocol,
                )
            if not _is_retryable_provider_error(error):
                raise
            if usable_output_emitted or retry_index == retries_after_initial:
                raise
            _record_provider_retry(ProviderRetryKind.TRANSIENT_SAME_ROUTE)
            sleep(_retry_delay_seconds(retry_index + 1))
    raise AssertionError("Provider stream attempt loop did not return or raise.")


async def astream_provider_call(
    create_stream: Callable[[], Awaitable[AsyncIterator[T]]],
    *,
    retries_after_initial: int,
    has_usable_output: Callable[[object], bool] | None = None,
    api_protocol: ApiProtocol | None = None,
) -> AsyncIterator[T]:
    """Retry an async provider stream only before its first usable output."""

    _require_nonnegative_retry_count(retries_after_initial)
    usable_output = has_usable_output or provider_chunk_has_usable_output
    for retry_index in range(retries_after_initial + 1):
        stream: AsyncIterator[T] | None = None
        usable_output_emitted = False
        buffered: list[T] = []
        try:
            stream = await create_stream()
            async for chunk in stream:
                buffered.append(chunk)
                if not usable_output(chunk):
                    continue
                usable_output_emitted = True
                for buffered_chunk in buffered:
                    yield buffered_chunk
                buffered.clear()
                break
            else:
                for buffered_chunk in buffered:
                    yield buffered_chunk
                return

            async for chunk in stream:
                yield chunk
            return
        except GeneratorExit:
            await _aclose_stream(stream)
            raise
        except asyncio.CancelledError:
            await _aclose_stream(stream)
            raise
        except Exception as error:
            await _aclose_stream(stream)
            if not usable_output_emitted:
                _raise_protocol_mismatch(
                    error,
                    api_protocol=api_protocol,
                )
            if not _is_retryable_provider_error(error):
                raise
            if usable_output_emitted or retry_index == retries_after_initial:
                raise
            _record_provider_retry(ProviderRetryKind.TRANSIENT_SAME_ROUTE)
            await asyncio.sleep(_retry_delay_seconds(retry_index + 1))
    raise AssertionError("Provider stream attempt loop did not return or raise.")


def provider_chunk_has_usable_output(chunk: object) -> bool:
    """Return whether a raw chat-completion chunk closes the retry window."""

    choices = _field(chunk, "choices")
    if not _is_sequence(choices) or not choices:
        return False
    choice = choices[0]
    delta = _field(choice, "delta") or _field(choice, "message")
    if delta is None:
        return False

    if _has_visible_value(_field(delta, "content")):
        return True
    if any(
        _has_visible_value(_field(delta, field_name))
        for field_name in (
            "reasoning_content",
            "reasoning",
            "thinking_content",
            "thinking",
        )
    ):
        return True
    return any(
        _has_items(_field(delta, field_name))
        for field_name in ("tool_calls", "function_call")
    )


def langchain_chunk_has_usable_output(chunk: object) -> bool:
    """Return whether one converted LangChain chunk closes the retry window."""

    message = getattr(chunk, "message", chunk)
    if _has_items(getattr(message, "tool_call_chunks", None)):
        return True
    blocks = getattr(message, "content_blocks", None)
    if _is_sequence(blocks):
        for block in blocks:
            if not isinstance(block, Mapping):
                continue
            block_type = block.get("type")
            if block_type in {
                "tool_call",
                "tool_call_chunk",
                "server_tool_call",
                "server_tool_call_chunk",
            }:
                return True
            if block_type == "text" and _has_visible_value(block.get("text")):
                return True
            if block_type in {"reasoning", "thinking"} and any(
                _has_visible_value(block.get(key))
                for key in ("reasoning", "thinking", "text")
            ):
                return True
    return _has_visible_value(getattr(message, "content", None))


def _has_visible_value(value: object) -> bool:
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, Mapping):
        return any(
            _has_visible_value(value.get(key))
            for key in ("text", "reasoning", "thinking", "content")
        )
    if _is_sequence(value):
        return any(_has_visible_value(item) for item in value)
    return False


def _has_items(value: object) -> bool:
    if isinstance(value, Mapping):
        return bool(value)
    return _is_sequence(value) and bool(value)


def _field(value: object, name: str) -> object:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _is_sequence(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _require_nonnegative_retry_count(retries_after_initial: int) -> None:
    if retries_after_initial < 0:
        raise ValueError("Provider retry count cannot be negative.")


def _is_retryable_provider_error(error: Exception) -> bool:
    if isinstance(error, _RETRYABLE_PROVIDER_ERRORS):
        return True
    return isinstance(error, OpenAIAPIStatusError) and error.status_code in {408, 409}


def _raise_protocol_mismatch(
    error: Exception,
    *,
    api_protocol: ApiProtocol | None,
) -> None:
    if api_protocol is None:
        return
    mismatch = classify_protocol_mismatch(error, attempted_protocol=api_protocol)
    if mismatch is not None:
        raise ProviderProtocolMismatchError(
            mismatch,
            provider_error=error,
        ) from error


def _retry_delay_seconds(failed_attempt: int) -> float:
    return PROVIDER_RETRY_INITIAL_DELAY_SECONDS * (2 ** (failed_attempt - 1))


def _close_stream(stream: Iterator[Any] | None) -> None:
    if stream is None:
        return
    close = getattr(stream, "close", None)
    if callable(close):
        with suppress(Exception):
            close()


async def _aclose_stream(stream: AsyncIterator[Any] | None) -> None:
    if stream is None:
        return
    if _supports_async_close(stream):
        with suppress(Exception):
            await stream.aclose()


def _supports_async_close(value: object) -> TypeGuard[_AsyncClosable]:
    return callable(getattr(value, "aclose", None))


__all__ = [
    "PROVIDER_RETRY_COUNT_METADATA_KEY",
    "ProviderRetryKind",
    "astream_provider_call",
    "langchain_chunk_has_usable_output",
    "observe_provider_retries",
    "provider_chunk_has_usable_output",
    "stream_provider_call",
]
