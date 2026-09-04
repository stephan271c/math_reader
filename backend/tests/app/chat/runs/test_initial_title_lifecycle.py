from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession

import pytest

from app.chat.initial_title import (
    InitialChatTitleService,
    InitialTitleGenerationRequest,
)
from app.chat.routes import _sample_chat_thread_observation
from app.core.config import Settings
from app.llm_registry.route_authority import LlmTaskRouter
from app.chat.runs.execution import RetainedChatRunExecution, RetainedChatRunOutcome
from app.chat.runs.retained import (
    RetainedChatRunLimits,
    RetainedChatRunManager,
    RetainedChatRunReader,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.protocol import (
    StartChunk,
    StreamChunk,
    TextDeltaChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.factories import AppTestFactory


class _PreparationAuthority:
    async def prepare_stream(self, *, thread_id, prepare):
        prepared = await prepare(cast(AsyncSession, object()))
        if prepared.thread_id != thread_id:
            raise RuntimeError("test preparation changed thread")
        return prepared


class _TitleGenerator:
    def __init__(
        self,
        generate: Callable[[InitialTitleGenerationRequest], Awaitable[bool]],
    ) -> None:
        self._generate = generate

    async def generate(self, request: InitialTitleGenerationRequest) -> bool:
        return await self._generate(request)


def _prepared(thread_id: UUID, *, project_id: UUID | None = None) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=project_id or uuid4()),
        canonical_base=CanonicalRunBase.initial(),
        initial_title_request=InitialTitleGenerationRequest(
            thread_id=thread_id,
            message="Explain the spectral theorem",
            fallback_route=cast(Any, object()),
        ),
    )


async def _start(manager: RetainedChatRunManager, prepared: PreparedChatRun, stream):
    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        return prepared

    def stream_factory(
        run: PreparedChatRun,
        _execution: RetainedChatRunExecution,
    ) -> AsyncGenerator[StreamChunk, None]:
        return stream(run)

    return await manager.start(
        thread_id=prepared.thread_id,
        project_id=prepared.context.project_id,
        request_id=f"req-{prepared.thread_id}",
        prepare=prepare,
        stream_factory=stream_factory,
    )


async def _bytes(reader: RetainedChatRunReader) -> bytes:
    return b"".join([chunk async for chunk in reader])


async def test_assistant_done_and_idle_do_not_wait_for_initial_title() -> None:
    title_started = asyncio.Event()
    release_title = asyncio.Event()
    title_finished = asyncio.Event()

    async def generate_title(_request: InitialTitleGenerationRequest) -> bool:
        title_started.set()
        await release_title.wait()
        title_finished.set()
        return True

    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        initial_title_generator=_TitleGenerator(generate_title),
    )
    prepared = _prepared(uuid4())
    chunk = TextDeltaChunk(id="text", delta="answer")

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        await title_started.wait()
        yield chunk

    admitted = await _start(manager, prepared, stream)

    assert (
        await asyncio.wait_for(_bytes(admitted.reader), timeout=1)
        == (encode_ui_sse_chunk(chunk) + encode_ui_done()).encode()
    )
    assert not title_finished.is_set()
    assert not await manager.is_thread_active(prepared.thread_id)

    release_title.set()
    await asyncio.wait_for(title_finished.wait(), timeout=1)
    await manager.shutdown()


async def test_pending_title_route_discovery_does_not_delay_done_or_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route_discovery_started = asyncio.Event()

    @asynccontextmanager
    async def title_session_factory():
        yield cast(Any, object())

    async def blocked_route_discovery(*_args, **_kwargs):
        route_discovery_started.set()
        await asyncio.Event().wait()

    def unexpected_model_factory(**_kwargs):
        raise AssertionError("Blocked route discovery must not invoke a model.")

    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        blocked_route_discovery,
    )
    title_service = InitialChatTitleService(
        cast(Any, title_session_factory),
        cast(Any, object()),
        settings=Settings(_env_file=None),
        model_factory=unexpected_model_factory,
    )
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        initial_title_generator=title_service,
    )
    prepared = _prepared(uuid4())

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        await route_discovery_started.wait()
        yield TextDeltaChunk(id="text", delta="answer")

    admitted = await _start(manager, prepared, stream)
    assert (
        await asyncio.wait_for(_bytes(admitted.reader), timeout=1)
        == (
            encode_ui_sse_chunk(TextDeltaChunk(id="text", delta="answer"))
            + encode_ui_done()
        ).encode()
    )
    assert not await manager.is_thread_active(prepared.thread_id)
    await manager.shutdown()


async def test_late_title_update_publishes_duplicate_public_observation(
    session_factory,
    app_factory: AppTestFactory,
) -> None:
    title_started = asyncio.Event()
    release_title = asyncio.Event()

    async def generate_title(_request: InitialTitleGenerationRequest) -> bool:
        title_started.set()
        await release_title.wait()
        return True

    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        initial_title_generator=_TitleGenerator(generate_title),
    )
    project_id, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id, project_id=project_id)

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        if False:
            yield cast(StreamChunk, object())

    admitted = await _start(manager, prepared, stream)
    assert await _bytes(admitted.reader) == encode_ui_done().encode()
    await asyncio.wait_for(title_started.wait(), timeout=1)
    generation, running = await manager.observation_sample(prepared.thread_id)
    assert not running
    _, observation = await _sample_chat_thread_observation(
        manager=manager,
        session_factory=session_factory,
        thread_id=prepared.thread_id,
    )

    changed = asyncio.create_task(
        manager.wait_for_observation_change(prepared.thread_id, generation)
    )
    release_title.set()
    await asyncio.wait_for(changed, timeout=1)
    next_generation, next_running = await manager.observation_sample(prepared.thread_id)
    assert next_generation == generation + 1
    assert not next_running
    _, next_observation = await _sample_chat_thread_observation(
        manager=manager,
        session_factory=session_factory,
        thread_id=prepared.thread_id,
    )
    assert next_observation == observation
    assert next_observation.model_dump() == {
        "canonical_revision": 0,
        "activity": "idle",
    }
    await manager.shutdown()


async def test_stop_cancels_assistant_but_title_continues() -> None:
    title_started = asyncio.Event()
    release_title = asyncio.Event()
    title_finished = asyncio.Event()
    title_cancelled = asyncio.Event()

    async def generate_title(_request: InitialTitleGenerationRequest) -> bool:
        title_started.set()
        try:
            await release_title.wait()
        except asyncio.CancelledError:
            title_cancelled.set()
            raise
        title_finished.set()
        return True

    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        initial_title_generator=_TitleGenerator(generate_title),
    )
    prepared = _prepared(uuid4())
    first_chunk = StartChunk(messageId=str(uuid4()))

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield first_chunk
        await asyncio.Event().wait()

    admitted = await _start(manager, prepared, stream)
    assert await anext(admitted.reader) == encode_ui_sse_chunk(first_chunk).encode()
    await asyncio.wait_for(title_started.wait(), timeout=1)

    assert (
        await asyncio.wait_for(
            manager.cancel_active(thread_id=prepared.thread_id), timeout=1
        )
        is RetainedChatRunOutcome.CANCELLED
    )
    assert await _bytes(admitted.reader) == b""
    assert not title_cancelled.is_set()

    release_title.set()
    await asyncio.wait_for(title_finished.wait(), timeout=1)
    await manager.shutdown()


async def test_thread_deletion_quiescence_cancels_late_title() -> None:
    title_started = asyncio.Event()
    title_cancelled = asyncio.Event()

    async def generate_title(_request: InitialTitleGenerationRequest) -> bool:
        title_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            title_cancelled.set()
            raise

    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        initial_title_generator=_TitleGenerator(generate_title),
    )
    prepared = _prepared(uuid4())

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        if False:
            yield cast(StreamChunk, object())

    admitted = await _start(manager, prepared, stream)
    assert await _bytes(admitted.reader) == encode_ui_done().encode()
    await asyncio.wait_for(title_started.wait(), timeout=1)

    async with manager.quiesce_thread(
        thread_id=prepared.thread_id,
        project_id=prepared.context.project_id,
    ):
        assert title_cancelled.is_set()

    await manager.shutdown()


async def test_project_deletion_and_shutdown_settle_title_tasks() -> None:
    for operation in ("project", "shutdown"):
        title_started = asyncio.Event()
        title_cancelled = asyncio.Event()

        async def generate_title(_request: InitialTitleGenerationRequest) -> bool:
            title_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                title_cancelled.set()
                raise

        manager = RetainedChatRunManager(
            _PreparationAuthority(),
            initial_title_generator=_TitleGenerator(generate_title),
        )
        prepared = _prepared(uuid4())

        async def stream(
            _prepared: PreparedChatRun,
        ) -> AsyncGenerator[StreamChunk, None]:
            if False:
                yield cast(StreamChunk, object())

        admitted = await _start(manager, prepared, stream)
        assert await _bytes(admitted.reader) == encode_ui_done().encode()
        await asyncio.wait_for(title_started.wait(), timeout=1)

        if operation == "project":
            async with manager.quiesce_project_deletion(prepared.context.project_id):
                assert title_cancelled.is_set()
            await manager.shutdown()
        else:
            await manager.shutdown()
            assert title_cancelled.is_set()


async def test_title_registry_cleanup_survives_cancellation_during_finalization() -> (
    None
):
    title_started = asyncio.Event()
    release_title = asyncio.Event()

    async def generate_title(_request: InitialTitleGenerationRequest) -> bool:
        title_started.set()
        await release_title.wait()
        return False

    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        initial_title_generator=_TitleGenerator(generate_title),
    )
    prepared = _prepared(uuid4())

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        if False:
            yield cast(StreamChunk, object())

    admitted = await _start(manager, prepared, stream)
    assert await _bytes(admitted.reader) == encode_ui_done().encode()
    await asyncio.wait_for(title_started.wait(), timeout=1)

    async with manager._changed:
        title_task = manager._title_tasks_by_thread[prepared.thread_id][1]
        release_title.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        title_task.cancel()
        await asyncio.sleep(0)
        assert not title_task.done()

    await asyncio.wait_for(
        asyncio.gather(title_task, return_exceptions=True),
        timeout=1,
    )
    assert prepared.thread_id not in manager._title_tasks_by_thread
    await manager.shutdown()


async def test_title_task_capacity_keeps_assistant_admission_available() -> None:
    release_title = asyncio.Event()
    title_calls = 0

    async def generate_title(_request: InitialTitleGenerationRequest) -> bool:
        nonlocal title_calls
        title_calls += 1
        await release_title.wait()
        return False

    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        initial_title_generator=_TitleGenerator(generate_title),
        limits=RetainedChatRunLimits(max_active_title_tasks=1),
    )

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        if False:
            yield cast(StreamChunk, object())

    first = await _start(manager, _prepared(uuid4()), stream)
    assert await _bytes(first.reader) == encode_ui_done().encode()
    for _ in range(100):
        if title_calls == 1:
            break
        await asyncio.sleep(0)
    assert title_calls == 1

    second = await _start(manager, _prepared(uuid4()), stream)
    assert await _bytes(second.reader) == encode_ui_done().encode()
    assert title_calls == 1

    release_title.set()
    await manager.shutdown()
