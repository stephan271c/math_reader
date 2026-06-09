from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.chat.runs.service import PreparedChatRun
from app.chat.runs.turn_locks import ThreadTurnLockManager
from app.chat.streaming import response as streaming_response
from app.chat.streaming.protocol import FinishChunk, StartChunk


def _stream_test_request(request_id: str):
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(observability_service=object())),
        state=SimpleNamespace(request_id=request_id),
    )


def _prepared_stream_test_run(
    *,
    thread_id: UUID,
    title_text: str = "Stream test",
) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        title_text=title_text,
        context={
            "project_id": str(uuid4()),
            "selection": None,
            "agentModel": None,
            "agentApiKey": None,
            "agentBaseUrl": None,
        },
    )


async def _assert_thread_lock_released(
    manager: ThreadTurnLockManager,
    thread_id: UUID,
) -> None:
    reacquired_lock = await manager.acquire(thread_id)
    await reacquired_lock.release()


async def test_stream_finalization_releases_thread_turn_lock_when_timing_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_cleanup")
    prepared = _prepared_stream_test_run(
        thread_id=thread_id,
        title_text="Cancelled cleanup",
    )

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield FinishChunk(finish_reason="stop")

    async def cancelled_record_chat_stream_timing(**kwargs):
        del kwargs
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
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
                turn_lock=turn_lock,
            )
        ]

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

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        if False:
            yield StartChunk()
        raise asyncio.CancelledError("client disconnected")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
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
            turn_lock=turn_lock,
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

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield StartChunk(message_id=str(uuid4()))
        raise asyncio.CancelledError()

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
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
            turn_lock=turn_lock,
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

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield StartChunk(message_id=str(uuid4()))
        yield FinishChunk(finish_reason="stop")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=prepared,
        turn_lock=turn_lock,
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

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield StartChunk(message_id=str(uuid4()))
        yield FinishChunk(finish_reason="stop")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=prepared,
        turn_lock=turn_lock,
    )
    first_chunk = await anext(generator)
    await generator.aclose()

    assert '"type":"start"' in first_chunk
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "GeneratorExit"
    assert recorded_calls[0]["error_message"] is None
    await _assert_thread_lock_released(manager, thread_id)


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

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield StartChunk(message_id=str(uuid4()))
        yield FinishChunk(finish_reason="stop")

    def failing_encode_ui_sse_chunk(chunk):
        del chunk
        raise StreamBoom("stream encoder failed")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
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
            turn_lock=turn_lock,
        ):
            chunks.append(chunk)

    assert chunks == []
    assert "[DONE]" not in "".join(chunks)
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "failed"
    assert recorded_calls[0]["error_type"] == "StreamBoom"
    assert recorded_calls[0]["error_message"] == "stream encoder failed"
    await _assert_thread_lock_released(manager, thread_id)


@pytest.mark.parametrize("project_id_value", ("not-a-project-uuid", "", "   "))
async def test_invalid_stream_correlation_records_timing_and_releases_lock(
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

    async def fake_stream_agent_chunks(**kwargs):
        nonlocal stream_called
        stream_called = True
        del kwargs
        yield FinishChunk(finish_reason="stop")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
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
                turn_lock=turn_lock,
            )
        ]

    assert stream_called is False
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "failed"
    assert recorded_calls[0]["error_type"] == "ValueError"
    correlation = recorded_calls[0]["correlation"]
    assert correlation.request_id == "req_invalid_correlation"
    assert correlation.thread_id == thread_id
    assert correlation.chat_message_id is not None
    assert correlation.chat_turn_id == prepared.turn_id
    assert correlation.project_id is None
    await _assert_thread_lock_released(manager, thread_id)
