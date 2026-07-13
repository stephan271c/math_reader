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
from contextlib import suppress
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


PROVIDER_MODEL_CALL_MAX_ATTEMPTS = 3
PROVIDER_RETRY_INITIAL_DELAY_SECONDS = 0.25
_RETRYABLE_PROVIDER_ERRORS = (
    Timeout,
    APIConnectionError,
    BadGatewayError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
)

T = TypeVar("T")


class _AsyncClosable(Protocol):
    async def aclose(self) -> object: ...


def retry_provider_call(
    call: Callable[[], T],
    *,
    maximum_attempts: int = PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
) -> T:
    """Retry an atomic provider call with explicit total-attempt semantics."""

    _require_positive_attempt_count(maximum_attempts)
    for attempt in range(1, maximum_attempts + 1):
        try:
            return call()
        except _RETRYABLE_PROVIDER_ERRORS:
            if attempt == maximum_attempts:
                raise
            sleep(_retry_delay_seconds(attempt))
    raise AssertionError("Provider attempt loop did not return or raise.")


async def aretry_provider_call(
    call: Callable[[], Awaitable[T]],
    *,
    maximum_attempts: int = PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
) -> T:
    """Retry an atomic async provider call with explicit total attempts."""

    _require_positive_attempt_count(maximum_attempts)
    for attempt in range(1, maximum_attempts + 1):
        try:
            return await call()
        except _RETRYABLE_PROVIDER_ERRORS:
            if attempt == maximum_attempts:
                raise
            await asyncio.sleep(_retry_delay_seconds(attempt))
    raise AssertionError("Provider attempt loop did not return or raise.")


def stream_provider_call(
    create_stream: Callable[[], Iterator[T]],
    *,
    maximum_attempts: int = PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
) -> Iterator[T]:
    """Retry a provider stream only until its first usable output chunk."""

    _require_positive_attempt_count(maximum_attempts)
    for attempt in range(1, maximum_attempts + 1):
        stream: Iterator[T] | None = None
        usable_output_emitted = False
        buffered: list[T] = []
        try:
            stream = create_stream()
            for chunk in stream:
                buffered.append(chunk)
                if not provider_chunk_has_usable_output(chunk):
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
        except _RETRYABLE_PROVIDER_ERRORS:
            _close_stream(stream)
            if usable_output_emitted or attempt == maximum_attempts:
                raise
            sleep(_retry_delay_seconds(attempt))
    raise AssertionError("Provider stream attempt loop did not return or raise.")


async def astream_provider_call(
    create_stream: Callable[[], Awaitable[AsyncIterator[T]]],
    *,
    maximum_attempts: int = PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
) -> AsyncIterator[T]:
    """Retry an async provider stream only before its first usable output."""

    _require_positive_attempt_count(maximum_attempts)
    for attempt in range(1, maximum_attempts + 1):
        stream: AsyncIterator[T] | None = None
        usable_output_emitted = False
        buffered: list[T] = []
        try:
            stream = await create_stream()
            async for chunk in stream:
                buffered.append(chunk)
                if not provider_chunk_has_usable_output(chunk):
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
        except _RETRYABLE_PROVIDER_ERRORS:
            await _aclose_stream(stream)
            if usable_output_emitted or attempt == maximum_attempts:
                raise
            await asyncio.sleep(_retry_delay_seconds(attempt))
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


def _require_positive_attempt_count(maximum_attempts: int) -> None:
    if maximum_attempts < 1:
        raise ValueError("Provider maximum attempts must be at least one.")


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
    "PROVIDER_MODEL_CALL_MAX_ATTEMPTS",
    "aretry_provider_call",
    "astream_provider_call",
    "provider_chunk_has_usable_output",
    "retry_provider_call",
    "stream_provider_call",
]
