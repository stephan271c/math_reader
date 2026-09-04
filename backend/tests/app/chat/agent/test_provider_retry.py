from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from litellm.exceptions import (
    BadRequestError,
    Timeout,
)

from app.chat.agent.chat_model import ProviderRetryChatLiteLLM
import app.chat.agent.provider_retry as provider_retry_module
from app.chat.agent.provider_retry import (
    ProviderRetryKind,
    astream_provider_call,
    provider_chunk_has_usable_output,
    langchain_chunk_has_usable_output,
    observe_provider_retries,
    stream_provider_call,
)
from doc_processing.llm_io.protocol_correction import (
    ProviderProtocolMismatchError,
)


def _timeout() -> Timeout:
    return Timeout("transient", model="test-model", llm_provider="test-provider")


def _responses_required_error() -> BadRequestError:
    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    return BadRequestError(
        "wrong endpoint",
        model="test-model",
        llm_provider="test-provider",
        response=httpx.Response(400, request=request),
        body={
            "type": "invalid_request_error",
            "param": "model",
            "message": (
                "This model is only supported in /v1/responses, not "
                "/v1/chat/completions."
            ),
        },
    )


def test_structured_protocol_mismatch_is_a_typed_retry_handoff() -> None:
    provider_error = _responses_required_error()

    with pytest.raises(ProviderProtocolMismatchError) as raised:
        list(
            stream_provider_call(
                lambda: _CloseSpyIterator([provider_error]),
                retries_after_initial=2,
                api_protocol="chat_completions",
            )
        )

    assert raised.value.provider_error is provider_error
    assert raised.value.mismatch.required_protocol == "responses"


def test_protocol_mismatch_after_stream_output_is_not_a_retry_handoff() -> None:
    provider_error = _responses_required_error()
    stream = _CloseSpyIterator(
        [
            {"choices": [{"delta": {"content": "started"}}]},
            provider_error,
        ]
    )

    with pytest.raises(BadRequestError) as raised:
        list(
            stream_provider_call(
                lambda: stream,
                retries_after_initial=2,
                api_protocol="chat_completions",
            )
        )

    assert raised.value is provider_error


class _CloseSpyIterator:
    def __init__(self, steps: list[dict | BaseException]) -> None:
        self._steps = iter(steps)
        self.close_calls = 0

    def __iter__(self) -> Iterator[dict]:
        return self

    def __next__(self) -> dict:
        step = next(self._steps)
        if isinstance(step, BaseException):
            raise step
        return step

    def close(self) -> None:
        self.close_calls += 1


@pytest.mark.parametrize(
    "chunk",
    [
        {"choices": [{"delta": {"content": "answer"}}]},
        {"choices": [{"delta": {"content": "   "}}]},
        {"choices": [{"delta": {"content": [{"type": "text", "text": "a"}]}}]},
        {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]},
    ],
)
def test_usable_provider_chunks_close_retry_window(chunk: object) -> None:
    assert provider_chunk_has_usable_output(chunk) is True


@pytest.mark.parametrize(
    "chunk",
    [
        {"choices": []},
        {"choices": [], "usage": {"total_tokens": 1}},
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
    ],
)
def test_provider_prelude_chunks_do_not_close_retry_window(chunk: object) -> None:
    assert provider_chunk_has_usable_output(chunk) is False


@pytest.mark.parametrize(
    "chunk",
    [
        ChatGenerationChunk(message=AIMessageChunk(content="answer")),
        ChatGenerationChunk(
            message=AIMessageChunk(
                content=[{"type": "reasoning", "reasoning": "thinking"}]
            )
        ),
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": "search", "args": "{}", "id": "call-1", "index": 0}
                ],
            )
        ),
    ],
)
def test_converted_langchain_output_closes_retry_window(chunk: object) -> None:
    assert langchain_chunk_has_usable_output(chunk) is True


def test_langchain_usage_only_chunk_does_not_close_retry_window() -> None:
    chunk = ChatGenerationChunk(
        message=AIMessageChunk(
            content="",
            usage_metadata={"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
        )
    )

    assert langchain_chunk_has_usable_output(chunk) is False


def test_sync_transient_failure_before_usable_output_retries_without_failed_prelude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    provider_error = _timeout()
    failed_prelude = {"choices": [], "attempt": "failed"}
    successful_prelude = {"choices": [], "attempt": "successful"}
    answer = {"choices": [{"delta": {"content": "answer"}}]}
    streams = [
        _CloseSpyIterator([failed_prelude, provider_error]),
        _CloseSpyIterator([successful_prelude, answer]),
    ]
    attempts = 0

    def create_stream() -> Iterator[dict]:
        nonlocal attempts
        stream = streams[attempts]
        attempts += 1
        return stream

    chunks = list(stream_provider_call(create_stream, retries_after_initial=2))

    assert attempts == 2
    assert chunks == [successful_prelude, answer]
    assert streams[0].close_calls == 1


def test_sync_transient_failure_after_usable_output_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    provider_error = _timeout()
    answer = {"choices": [{"delta": {"content": "started"}}]}
    stream = _CloseSpyIterator([answer, provider_error])
    attempts = 0
    emitted: list[dict] = []

    def create_stream() -> Iterator[dict]:
        nonlocal attempts
        attempts += 1
        return stream

    with pytest.raises(Timeout) as raised:
        for chunk in stream_provider_call(create_stream, retries_after_initial=2):
            emitted.append(chunk)

    assert raised.value is provider_error
    assert attempts == 1
    assert emitted == [answer]
    assert stream.close_calls == 1


def test_sync_provider_stream_exhaustion_raises_original_error_and_closes_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    provider_error = _timeout()
    streams = [_CloseSpyIterator([provider_error]) for _ in range(3)]
    attempts = 0
    observed_retries: list[ProviderRetryKind] = []

    def create_stream() -> Iterator[dict]:
        nonlocal attempts
        stream = streams[attempts]
        attempts += 1
        return stream

    with observe_provider_retries(observed_retries.append):
        with pytest.raises(Timeout) as raised:
            list(stream_provider_call(create_stream, retries_after_initial=2))

    assert raised.value is provider_error
    assert attempts == 3
    assert [stream.close_calls for stream in streams] == [1, 1, 1]
    assert observed_retries == [
        ProviderRetryKind.TRANSIENT_SAME_ROUTE,
        ProviderRetryKind.TRANSIENT_SAME_ROUTE,
    ]


async def test_transient_failure_before_usable_chunk_retries_one_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    attempts = 0
    closed_attempts = 0

    async def create_stream() -> AsyncIterator[dict]:
        nonlocal attempts, closed_attempts
        attempts += 1
        attempt = attempts

        async def stream() -> AsyncIterator[dict]:
            nonlocal closed_attempts
            try:
                if attempt == 1:
                    yield {"choices": [], "usage": {"total_tokens": 0}}
                    raise _timeout()
                yield {"choices": [{"delta": {"content": "answer"}}]}
            finally:
                closed_attempts += 1

        return stream()

    chunks = [
        chunk
        async for chunk in astream_provider_call(
            create_stream,
            retries_after_initial=2,
        )
    ]

    assert attempts == 2
    assert closed_attempts == 2
    assert chunks == [{"choices": [{"delta": {"content": "answer"}}]}]


async def test_retry_observer_records_only_retries_that_will_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    attempts = 0
    observed_retries: list[ProviderRetryKind] = []

    async def create_stream() -> AsyncIterator[dict]:
        nonlocal attempts
        attempts += 1
        attempt = attempts

        async def stream() -> AsyncIterator[dict]:
            if attempt == 1:
                raise _timeout()
            yield {"choices": [{"delta": {"content": "answer"}}]}

        return stream()

    with observe_provider_retries(observed_retries.append):
        chunks = [
            chunk
            async for chunk in astream_provider_call(
                create_stream,
                retries_after_initial=2,
            )
        ]

    assert chunks == [{"choices": [{"delta": {"content": "answer"}}]}]
    assert attempts == 2
    assert observed_retries == [ProviderRetryKind.TRANSIENT_SAME_ROUTE]


async def test_transient_failure_after_usable_chunk_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    attempts = 0
    emitted: list[dict] = []

    async def create_stream() -> AsyncIterator[dict]:
        nonlocal attempts
        attempts += 1

        async def stream() -> AsyncIterator[dict]:
            yield {"choices": [{"delta": {"reasoning_content": "started"}}]}
            raise _timeout()

        return stream()

    with pytest.raises(Timeout):
        async for chunk in astream_provider_call(
            create_stream,
            retries_after_initial=2,
        ):
            emitted.append(chunk)

    assert attempts == 1
    assert emitted == [{"choices": [{"delta": {"reasoning_content": "started"}}]}]


async def test_post_tool_model_call_retries_without_repeating_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    provider_attempts = 0
    tool_invocations = 0
    request_retry_counts: list[int] = []

    class SequencedClient:
        async def acompletion(self, **kwargs) -> AsyncIterator[dict]:
            nonlocal provider_attempts
            provider_attempts += 1
            request_retry_counts.append(kwargs["max_retries"])
            attempt = provider_attempts

            async def stream() -> AsyncIterator[dict]:
                if attempt == 1:
                    yield {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call-once",
                                            "type": "function",
                                            "function": {
                                                "name": "count_once",
                                                "arguments": "{}",
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                    return
                if attempt == 2:
                    raise _timeout()
                yield {"choices": [{"delta": {"content": "finished"}}]}

            return stream()

    @tool
    def count_once() -> str:
        """Count one tool execution."""
        nonlocal tool_invocations
        tool_invocations += 1
        return "counted"

    model = ProviderRetryChatLiteLLM(
        model="openai/test-model",
        api_key="test-key",
        custom_llm_provider="openai",
        streaming=True,
        max_retries=0,
        retries_after_initial=2,
    )
    model.client = SequencedClient()
    agent = create_agent(model=model, tools=[count_once])

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "use the tool"}]}
    )

    assert provider_attempts == 3
    assert request_retry_counts == [0, 0, 0]
    assert tool_invocations == 1
    assert result["messages"][-1].content == "finished"


async def test_chat_litellm_adapter_exhausts_exact_attempt_count_without_hidden_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    request_retry_counts: list[int] = []
    request_credentials: list[object] = []
    credential = "retry-attempt-credential-sentinel"

    class FailingClient:
        async def acompletion(self, **kwargs) -> AsyncIterator[dict]:
            request_retry_counts.append(kwargs["max_retries"])
            request_credentials.append(kwargs["api_key"])

            async def stream() -> AsyncIterator[dict]:
                if False:
                    yield {}
                raise _timeout()

            return stream()

    model = ProviderRetryChatLiteLLM(
        model="openai/test-model",
        api_key=credential,
        custom_llm_provider="openai",
        streaming=True,
        max_retries=0,
        retries_after_initial=2,
    )
    model.client = FailingClient()

    with pytest.raises(Timeout):
        async for _ in model._astream([HumanMessage(content="question")]):
            pass

    assert model.max_retries == 0
    assert request_retry_counts == [0, 0, 0]
    if any(actual != credential for actual in request_credentials):
        raise AssertionError("A retry attempt received an incorrect credential.")
    assert len(request_credentials) == 3


async def test_provider_stream_uses_exact_maximum_attempt_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    attempts = 0

    async def create_stream() -> AsyncIterator[dict]:
        nonlocal attempts
        attempts += 1

        async def stream() -> AsyncIterator[dict]:
            if False:
                yield {}
            raise _timeout()

        return stream()

    with pytest.raises(Timeout):
        async for _ in astream_provider_call(
            create_stream,
            retries_after_initial=2,
        ):
            pass

    assert attempts == 3


async def test_empty_successful_provider_stream_is_not_retried() -> None:
    attempts = 0

    async def create_stream() -> AsyncIterator[dict]:
        nonlocal attempts
        attempts += 1

        async def stream() -> AsyncIterator[dict]:
            yield {"choices": [], "usage": {"total_tokens": 0}}

        return stream()

    chunks = [
        chunk
        async for chunk in astream_provider_call(
            create_stream,
            retries_after_initial=2,
        )
    ]

    assert attempts == 1
    assert chunks == [{"choices": [], "usage": {"total_tokens": 0}}]


def test_early_close_closes_provider_stream_without_retry() -> None:
    attempts = 0
    provider_stream = _CloseSpyIterator(
        [
            {"choices": [{"delta": {"content": "answer"}}]},
            {"choices": [{"delta": {"content": "more"}}]},
        ]
    )

    def create_stream() -> Iterator[dict]:
        nonlocal attempts
        attempts += 1
        return provider_stream

    stream = stream_provider_call(create_stream, retries_after_initial=2)

    assert next(stream) == {"choices": [{"delta": {"content": "answer"}}]}
    assert provider_stream.close_calls == 0
    stream.close()

    assert attempts == 1
    assert provider_stream.close_calls == 1


async def test_early_aclose_closes_provider_stream_without_retry() -> None:
    attempts = 0

    class AsyncCloseSpyIterator:
        def __init__(self) -> None:
            self._chunks = iter(
                [
                    {"choices": [{"delta": {"content": "answer"}}]},
                    {"choices": [{"delta": {"content": "more"}}]},
                ]
            )
            self.aclose_calls = 0

        def __aiter__(self) -> AsyncIterator[dict]:
            return self

        async def __anext__(self) -> dict:
            try:
                return next(self._chunks)
            except StopIteration:
                raise StopAsyncIteration from None

        async def aclose(self) -> None:
            self.aclose_calls += 1

    provider_stream = AsyncCloseSpyIterator()

    async def create_stream() -> AsyncIterator[dict]:
        nonlocal attempts
        attempts += 1
        return provider_stream

    stream = astream_provider_call(create_stream, retries_after_initial=2)

    assert await anext(stream) == {"choices": [{"delta": {"content": "answer"}}]}
    assert provider_stream.aclose_calls == 0
    await stream.aclose()

    assert attempts == 1
    assert provider_stream.aclose_calls == 1


async def test_cancellation_closes_provider_stream_without_retry() -> None:
    attempts = 0
    started = asyncio.Event()
    closed = asyncio.Event()

    async def create_stream() -> AsyncIterator[dict]:
        nonlocal attempts
        attempts += 1

        async def stream() -> AsyncIterator[dict]:
            try:
                started.set()
                await asyncio.Event().wait()
                yield {}
            finally:
                closed.set()

        return stream()

    async def consume() -> None:
        async for _ in astream_provider_call(
            create_stream,
            retries_after_initial=2,
        ):
            pass

    task = asyncio.create_task(consume())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert attempts == 1
    assert closed.is_set()
