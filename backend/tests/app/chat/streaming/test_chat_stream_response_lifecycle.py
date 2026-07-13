from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.runs.turn_locks import ThreadTurnLockManager
from app.chat.streaming.controller import prepare_locked_stream_response
from app.chat.streaming import response as streaming_response
from app.chat.streaming.tool_parts import ChatStreamArtifactContractError
from app.observability.service import ObservabilityService
from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.chat_streaming_helpers import _ui_chunks


_DEFAULT_OBSERVABILITY_SERVICE = object()


class _CanonicalCheckpointHistory:
    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        del thread_id
        return CanonicalCheckpointRef(
            checkpoint_id="completed-checkpoint",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_run_id,
        )


def _stream_test_request(
    request_id: str,
    *,
    observability_service: object = _DEFAULT_OBSERVABILITY_SERVICE,
):
    app_state = SimpleNamespace(
        pdf_chat_checkpoint_history=_CanonicalCheckpointHistory()
    )
    if observability_service is _DEFAULT_OBSERVABILITY_SERVICE:
        app_state.observability_service = object.__new__(ObservabilityService)
    elif observability_service is not None:
        app_state.observability_service = observability_service
    return SimpleNamespace(
        app=SimpleNamespace(state=app_state),
        state=SimpleNamespace(request_id=request_id),
    )


def _prepared_stream_test_run(
    *,
    thread_id: UUID,
) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )


async def _assert_thread_lock_released(
    manager: ThreadTurnLockManager,
    thread_id: UUID,
) -> None:
    reacquired_lock = await manager.acquire(thread_id)
    await reacquired_lock.release()


class _LifecycleAgent:
    def __init__(
        self,
        *,
        chunks: list[dict] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.chunks = chunks or []
        self.error = error

    async def astream(
        self,
        agent_input: dict,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, config, context, stream_mode, version
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error


def _install_lifecycle_agent(request: SimpleNamespace, agent: _LifecycleAgent) -> None:
    request.app.state.pdf_chat_agent = agent


async def _noop_persist_assistant_message(**kwargs: Any) -> None:
    del kwargs


async def _noop_record_chat_stream_timing(**kwargs: Any) -> None:
    del kwargs


async def _wait_for_agent_stream_close_tasks() -> None:
    while streaming_response._AGENT_STREAM_CLOSE_TASKS:
        await asyncio.sleep(0)


async def test_prepared_response_body_close_before_iteration_releases_lock() -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    request = _stream_test_request("req_unstarted_body_close")
    request.app.state.thread_turn_lock_manager = manager
    prepared = _prepared_stream_test_run(thread_id=thread_id)

    async def prepare() -> PreparedChatRun:
        return prepared

    response = await prepare_locked_stream_response(
        request=request,
        thread_id=thread_id,
        prepare=prepare,
    )
    body = response.body_iterator
    assert callable(getattr(body, "aclose", None))

    await body.aclose()
    await body.aclose()

    await _assert_thread_lock_released(manager, thread_id)


async def test_disconnect_before_body_iteration_releases_lock() -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    request = _stream_test_request("req_disconnect_before_body_iteration")
    request.app.state.thread_turn_lock_manager = manager
    prepared = _prepared_stream_test_run(thread_id=thread_id)

    async def prepare() -> PreparedChatRun:
        return prepared

    async def receive() -> dict[str, str]:
        return {"type": "http.disconnect"}

    async def send(_message: dict[str, object]) -> None:
        await asyncio.Event().wait()

    response = await prepare_locked_stream_response(
        request=request,
        thread_id=thread_id,
        prepare=prepare,
    )
    await response(
        {"type": "http", "asgi": {"spec_version": "2.3"}},
        receive,
        send,
    )

    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_finalization_releases_thread_turn_lock_when_timing_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_cleanup")
    prepared = _prepared_stream_test_run(thread_id=thread_id)

    async def cancelled_record_chat_stream_timing(**kwargs):
        del kwargs
        raise asyncio.CancelledError()

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "persist_assistant_message",
        _noop_persist_assistant_message,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        cancelled_record_chat_stream_timing,
    )

    with pytest.raises(asyncio.CancelledError):
        [
            chunk
            async for chunk in streaming_response.stream_chat_response(
                request=request,
                prepared=prepared,
                release_turn_lock=turn_lock.release,
            )
        ]

    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_finalization_duration_contract_failure_propagates(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_negative_duration")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    timing_called = False

    async def capture_record_chat_stream_timing(**kwargs):
        nonlocal timing_called
        timing_called = True
        del kwargs

    def reject_duration(_started_at: float) -> int:
        raise ValueError("Impossible negative duration_ms from perf_counter().")

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "persist_assistant_message",
        _noop_persist_assistant_message,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )
    monkeypatch.setattr(streaming_response, "duration_ms_since", reject_duration)

    with pytest.raises(ValueError, match="Impossible negative duration_ms"):
        [
            chunk
            async for chunk in streaming_response.stream_chat_response(
                request=request,
                prepared=prepared,
                release_turn_lock=turn_lock.release,
            )
        ]

    assert timing_called is False
    await _assert_thread_lock_released(manager, thread_id)


@pytest.mark.parametrize(
    ("observability_service", "request_id"),
    (
        (None, "req_missing_observability_service"),
        (object(), "req_invalid_observability_service"),
    ),
)
async def test_missing_or_invalid_observability_service_raises_after_releasing_lock(
    monkeypatch,
    observability_service: object | None,
    request_id: str,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request(
        request_id,
        observability_service=observability_service,
    )
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    timing_called = False

    async def capture_record_chat_stream_timing(**kwargs):
        nonlocal timing_called
        timing_called = True
        del kwargs

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "persist_assistant_message",
        _noop_persist_assistant_message,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    with pytest.raises(RuntimeError, match="observability_service"):
        [
            chunk
            async for chunk in streaming_response.stream_chat_response(
                request=request,
                prepared=prepared,
                release_turn_lock=turn_lock.release,
            )
        ]

    assert timing_called is False
    await _assert_thread_lock_released(manager, thread_id)


@pytest.mark.parametrize(
    "request_state",
    (
        SimpleNamespace(),
        SimpleNamespace(request_id="   "),
    ),
)
async def test_missing_or_blank_request_id_raises_before_agent_and_releases_lock(
    monkeypatch,
    request_state: SimpleNamespace,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_placeholder")
    request.state = request_state
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []
    stream_called = False

    async def fake_get_pdf_chat_agent(request):
        nonlocal stream_called
        stream_called = True
        del request
        return _LifecycleAgent()

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "get_pdf_chat_agent",
        fake_get_pdf_chat_agent,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    with pytest.raises(RuntimeError, match="request.state.request_id"):
        [
            chunk
            async for chunk in streaming_response.stream_chat_response(
                request=request,
                prepared=prepared,
                release_turn_lock=turn_lock.release,
            )
        ]

    assert stream_called is False
    assert recorded_calls == []
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_cancellation_before_first_chunk_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_before_chunk")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def fake_get_pdf_chat_agent(request):
        del request
        raise asyncio.CancelledError("client disconnected")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "get_pdf_chat_agent",
        fake_get_pdf_chat_agent,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    chunks = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            release_turn_lock=turn_lock.release,
        ):
            chunks.append(chunk)

    assert chunks == []
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "CancelledError"
    assert recorded_calls[0]["error_message"] == "client disconnected"
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_cancellation_after_chunk_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_after_chunk")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    _install_lifecycle_agent(request, _LifecycleAgent(error=asyncio.CancelledError()))
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    chunks = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            release_turn_lock=turn_lock.release,
        ):
            chunks.append(chunk)

    assert len(chunks) == 1
    assert '"type":"start"' in chunks[0]
    assert "[DONE]" not in "".join(chunks)
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "CancelledError"
    assert recorded_calls[0]["error_message"] is None
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_cancellation_thrown_into_generator_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_thrown")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "persist_assistant_message",
        _noop_persist_assistant_message,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=prepared,
        release_turn_lock=turn_lock.release,
    )
    first_chunk = await anext(generator)

    with pytest.raises(asyncio.CancelledError):
        await generator.athrow(asyncio.CancelledError("consumer cancelled"))

    assert '"type":"start"' in first_chunk
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "CancelledError"
    assert recorded_calls[0]["error_message"] == "consumer cancelled"
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_generator_close_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_generator_close")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "persist_assistant_message",
        _noop_persist_assistant_message,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=prepared,
        release_turn_lock=turn_lock.release,
    )
    first_chunk = await anext(generator)
    await generator.aclose()

    assert '"type":"start"' in first_chunk
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "GeneratorExit"
    assert recorded_calls[0]["error_message"] is None
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_disconnect_does_not_wait_for_hanging_provider_close(
    monkeypatch,
) -> None:
    class HangingCloseStream:
        def __init__(self) -> None:
            self.close_attempted = asyncio.Event()
            self.chunk_sent = False

        def __aiter__(self):
            return self

        async def __anext__(self) -> dict:
            if not self.chunk_sent:
                self.chunk_sent = True
                return {
                    "type": "messages",
                    "data": (AIMessageChunk(content="partial answer"), {}),
                }
            await asyncio.Event().wait()
            raise StopAsyncIteration

        async def aclose(self) -> None:
            self.close_attempted.set()
            await asyncio.Event().wait()

    class HangingCloseAgent:
        def __init__(self) -> None:
            self.stream = HangingCloseStream()

        def astream(self, *args, **kwargs) -> HangingCloseStream:
            del args, kwargs
            return self.stream

    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_disconnect_hanging_provider_close")
    agent = HangingCloseAgent()
    request.app.state.pdf_chat_agent = agent

    monkeypatch.setattr(
        streaming_response,
        "AGENT_STREAM_CLOSE_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        _noop_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=_prepared_stream_test_run(thread_id=thread_id),
        release_turn_lock=turn_lock.release,
    )
    assert '"type":"start"' in await anext(generator)
    await anext(generator)

    await asyncio.wait_for(generator.aclose(), timeout=0.5)

    await asyncio.wait_for(agent.stream.close_attempted.wait(), timeout=0.5)
    await _assert_thread_lock_released(manager, thread_id)
    await asyncio.wait_for(_wait_for_agent_stream_close_tasks(), timeout=0.5)


async def test_stream_error_is_not_masked_by_provider_close_error(
    monkeypatch,
) -> None:
    class ProviderStreamError(RuntimeError):
        pass

    class RaisingCloseStream:
        def __aiter__(self):
            return self

        async def __anext__(self) -> dict:
            raise ProviderStreamError("provider stream failed")

        async def aclose(self) -> None:
            raise RuntimeError("provider close failed")

    class RaisingCloseAgent:
        def __init__(self) -> None:
            self.stream = RaisingCloseStream()

        def astream(self, *args, **kwargs) -> RaisingCloseStream:
            del args, kwargs
            return self.stream

    warning_recorded = asyncio.Event()
    warnings: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def capture_warning(*args: Any, **kwargs: Any) -> None:
        warnings.append((args, kwargs))
        warning_recorded.set()

    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_provider_and_close_error")
    request.app.state.pdf_chat_agent = RaisingCloseAgent()

    monkeypatch.setattr(streaming_response.logger, "warning", capture_warning)
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        _noop_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=_prepared_stream_test_run(thread_id=thread_id),
        release_turn_lock=turn_lock.release,
    )
    assert '"type":"start"' in await anext(generator)

    with pytest.raises(ProviderStreamError, match="provider stream failed"):
        await anext(generator)

    await _assert_thread_lock_released(manager, thread_id)
    await asyncio.wait_for(warning_recorded.wait(), timeout=0.5)
    assert len(warnings) == 1
    assert "Agent stream close failed" in warnings[0][0][0]
    await asyncio.wait_for(_wait_for_agent_stream_close_tasks(), timeout=0.5)


async def test_stream_escaped_exception_records_failed_and_releases_lock(
    monkeypatch,
) -> None:
    class StreamBoom(RuntimeError):
        pass

    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_escaped_failure")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    def failing_encode_ui_sse_chunk(chunk):
        del chunk
        raise StreamBoom("stream encoder failed")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "encode_ui_sse_chunk",
        failing_encode_ui_sse_chunk,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    chunks = []
    with pytest.raises(StreamBoom, match="stream encoder failed"):
        async for chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            release_turn_lock=turn_lock.release,
        ):
            chunks.append(chunk)

    assert chunks == []
    assert "[DONE]" not in "".join(chunks)
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "failed"
    assert recorded_calls[0]["error_type"] == "StreamBoom"
    assert recorded_calls[0]["error_message"] == "stream encoder failed"
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_artifact_contract_error_propagates_without_ui_error_chunks(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_artifact_contract_failure")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []
    chunks = []

    _install_lifecycle_agent(
        request,
        _LifecycleAgent(
            chunks=[
                {
                    "type": "updates",
                    "data": {
                        "agent": {
                            "messages": [
                                AIMessage(
                                    content="",
                                    tool_calls=[
                                        {
                                            "name": "retrieve_project_context",
                                            "args": {"query": "compactness"},
                                            "id": "call-rag",
                                            "type": "tool_call",
                                        }
                                    ],
                                )
                            ]
                        }
                    },
                },
                {
                    "type": "updates",
                    "data": {
                        "tools": {
                            "messages": [
                                ToolMessage(
                                    content='[{"chunk_id":"chunk_001","statements":[]}]',
                                    name="retrieve_project_context",
                                    tool_call_id="call-rag",
                                    artifact={
                                        "toolCallId": None,
                                        "sources": [
                                            {
                                                "sourceId": "doc-1:chunk:chunk_001",
                                                "sourceRef": "chunk_001",
                                                "documentId": "doc-1",
                                                "documentRef": "D1",
                                                "documentTitle": "Doc One",
                                                "chunkId": "chunk_001",
                                                "citationId": "doc-1:chunk:chunk_001",
                                                "title": "Doc One",
                                                "pageIndices": [True],
                                                "markdownStartLine": 20,
                                                "markdownEndLine": 30,
                                                "line_regions": [],
                                                "pdf_regions": [],
                                                "snippet": "Chunk preview",
                                            }
                                        ],
                                    },
                                )
                            ]
                        }
                    },
                },
            ]
        ),
    )

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    with pytest.raises(ChatStreamArtifactContractError):
        async for chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            release_turn_lock=turn_lock.release,
        ):
            chunks.append(chunk)

    parsed_chunks = _ui_chunks("".join(chunks))
    assert not any(
        isinstance(chunk, dict) and chunk.get("type") == "error"
        for chunk in parsed_chunks
    )
    assert not any(
        isinstance(chunk, dict)
        and chunk.get("type") == "finish"
        and chunk.get("finishReason") == "error"
        for chunk in parsed_chunks
    )
    assert "[DONE]" not in parsed_chunks
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "failed"
    assert recorded_calls[0]["error_type"] == "ChatStreamArtifactContractError"
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_persistence_error_propagates_and_records_failed(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_persistence_failure")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []
    chunks = []

    async def failing_persist_assistant_message(**kwargs: Any) -> None:
        del kwargs
        raise RuntimeError("assistant persistence failed")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "persist_assistant_message",
        failing_persist_assistant_message,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    with pytest.raises(RuntimeError, match="assistant persistence failed"):
        async for chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            release_turn_lock=turn_lock.release,
        ):
            chunks.append(chunk)

    parsed_chunks = _ui_chunks("".join(chunks))
    assert not any(
        isinstance(chunk, dict) and chunk.get("type") == "error"
        for chunk in parsed_chunks
    )
    assert "[DONE]" not in parsed_chunks
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "failed"
    assert recorded_calls[0]["error_type"] == "RuntimeError"
    assert recorded_calls[0]["error_message"] == "assistant persistence failed"
    await _assert_thread_lock_released(manager, thread_id)


async def test_terminal_delivery_error_is_recorded_as_stream_failure(
    monkeypatch,
) -> None:
    class TerminalDeliveryError(RuntimeError):
        pass

    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_terminal_delivery_failure")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []
    persist_calls = 0
    encode_ui_sse_chunk = streaming_response.encode_ui_sse_chunk

    async def capture_persist_assistant_message(**kwargs: Any) -> None:
        nonlocal persist_calls
        persist_calls += 1
        del kwargs

    async def capture_record_chat_stream_timing(**kwargs: Any) -> None:
        recorded_calls.append(kwargs)

    def fail_terminal_metadata(chunk: Any) -> str:
        if isinstance(chunk, streaming_response.MessageMetadataChunk):
            raise TerminalDeliveryError("terminal metadata delivery failed")
        return encode_ui_sse_chunk(chunk)

    _install_lifecycle_agent(request, _LifecycleAgent())
    monkeypatch.setattr(
        streaming_response,
        "persist_assistant_message",
        capture_persist_assistant_message,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )
    monkeypatch.setattr(
        streaming_response,
        "encode_ui_sse_chunk",
        fail_terminal_metadata,
    )

    with pytest.raises(TerminalDeliveryError, match="terminal metadata"):
        async for _chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            release_turn_lock=turn_lock.release,
        ):
            pass

    assert persist_calls == 1
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "failed"
    assert recorded_calls[0]["error_type"] == "TerminalDeliveryError"
    assert recorded_calls[0]["error_message"] == "terminal metadata delivery failed"
    await _assert_thread_lock_released(manager, thread_id)


@pytest.mark.parametrize("project_id_value", ("not-a-project-uuid", "", "   "))
async def test_invalid_stream_correlation_skips_timing_and_releases_lock(
    monkeypatch,
    project_id_value: str,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_invalid_correlation")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    prepared.context["project_id"] = project_id_value
    recorded_calls = []
    stream_called = False

    async def fake_get_pdf_chat_agent(request):
        nonlocal stream_called
        stream_called = True
        del request
        return _LifecycleAgent()

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "get_pdf_chat_agent",
        fake_get_pdf_chat_agent,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    with pytest.raises(ValueError, match="project_id"):
        [
            chunk
            async for chunk in streaming_response.stream_chat_response(
                request=request,
                prepared=prepared,
                release_turn_lock=turn_lock.release,
            )
        ]

    assert stream_called is False
    assert recorded_calls == []
    await _assert_thread_lock_released(manager, thread_id)
