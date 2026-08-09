from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

import app.documents.ocr_source as ocr_source_module
from app.documents.ocr_source import (
    clear_ocr_layout_source_cache,
    load_pdf_backed_ocr_layout_source,
)
from tests.app.documents.ocr_source_test_support import seed_ocr_document


_CONCURRENCY_TIMEOUT_SECONDS = 2


async def _wait_for_event(event: asyncio.Event, *, description: str) -> None:
    try:
        await asyncio.wait_for(
            event.wait(),
            timeout=_CONCURRENCY_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        raise AssertionError(f"Timed out waiting for {description}.") from None


async def _wait_for_task(task, *, description: str):
    try:
        return await asyncio.wait_for(
            asyncio.shield(task),
            timeout=_CONCURRENCY_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        raise AssertionError(
            f"Timed out waiting for {description} to settle."
        ) from None


async def _cancel_and_settle_tasks(
    tasks: list[asyncio.Task],
    *,
    description: str,
) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    settlement = asyncio.gather(*tasks, return_exceptions=True)
    try:
        await asyncio.wait_for(
            asyncio.shield(settlement),
            timeout=_CONCURRENCY_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        raise AssertionError(
            f"Timed out waiting for {description} to settle during cleanup."
        ) from None


@pytest.fixture(autouse=True)
def isolate_ocr_layout_source_cache():
    clear_ocr_layout_source_cache()
    try:
        yield
    finally:
        clear_ocr_layout_source_cache()


async def test_layout_source_cache_coalesces_concurrent_misses(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)
    original_load = ocr_source_module.load_document_ocr_source
    entered = asyncio.Event()
    release = asyncio.Event()
    build_calls = 0

    async def counted_load(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        entered.set()
        await release.wait()
        return await original_load(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "load_document_ocr_source", counted_load)
    first_task = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await entered.wait()
    second_task = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await asyncio.sleep(0)
    release.set()
    first, second = await asyncio.gather(first_task, second_task)

    assert build_calls == 1
    assert first.layout_context is second.layout_context


async def test_cancelled_waiter_does_not_cancel_shared_layout_build(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)
    original_load = ocr_source_module.load_document_ocr_source
    entered = asyncio.Event()
    release = asyncio.Event()
    build_calls = 0

    async def blocked_load(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        entered.set()
        await release.wait()
        return await original_load(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "load_document_ocr_source", blocked_load)
    tasks: list[asyncio.Task] = []
    try:
        cancelled_waiter = asyncio.create_task(
            load_pdf_backed_ocr_layout_source(
                session_factory,
                document_id=document_id,
            )
        )
        tasks.append(cancelled_waiter)
        await _wait_for_event(entered, description="the shared OCR build to enter")
        surviving_waiter = asyncio.create_task(
            load_pdf_backed_ocr_layout_source(
                session_factory,
                document_id=document_id,
            )
        )
        tasks.append(surviving_waiter)
        await asyncio.sleep(0)
        cancelled_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _wait_for_task(
                cancelled_waiter,
                description="the cancelled OCR cache waiter",
            )
        release.set()
        shared = await _wait_for_task(
            surviving_waiter,
            description="the surviving OCR cache waiter",
        )

        assert build_calls == 1
        cached = await asyncio.wait_for(
            load_pdf_backed_ocr_layout_source(
                session_factory,
                document_id=document_id,
            ),
            timeout=_CONCURRENCY_TIMEOUT_SECONDS,
        )
        assert cached.load_metrics.cache_hit is True
        assert cached.layout_context is shared.layout_context
    finally:
        release.set()
        await _cancel_and_settle_tasks(
            tasks,
            description="cancelled-waiter OCR tasks",
        )


async def test_failed_layout_build_can_be_retried_and_then_cached(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)
    original_build = ocr_source_module.build_document_layout_context
    should_fail = True

    def fail_once(*args, **kwargs):
        nonlocal should_fail
        if should_fail:
            should_fail = False
            raise ValueError("layout build failed")
        return original_build(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "build_document_layout_context", fail_once)
    with pytest.raises(ValueError, match="layout build failed"):
        await load_pdf_backed_ocr_layout_source(
            session_factory,
            document_id=document_id,
        )

    recovered = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    cached = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    assert recovered.load_metrics.cache_hit is False
    assert cached.load_metrics.cache_hit is True
    assert cached.layout_context is recovered.layout_context


async def test_cache_clear_during_build_prevents_late_snapshot_promotion(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_document(session_factory, document_id=document_id)
    original_load = ocr_source_module.load_document_ocr_source
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    release = asyncio.Event()
    build_calls = 0

    async def blocked_load(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        if build_calls == 1:
            first_entered.set()
        else:
            second_entered.set()
        await release.wait()
        return await original_load(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "load_document_ocr_source", blocked_load)
    tasks: list[asyncio.Task] = []
    try:
        active_build = asyncio.create_task(
            load_pdf_backed_ocr_layout_source(
                session_factory,
                document_id=document_id,
            )
        )
        tasks.append(active_build)
        await _wait_for_event(
            first_entered,
            description="the pre-clear OCR build to enter",
        )
        clear_ocr_layout_source_cache()
        after_clear_build = asyncio.create_task(
            load_pdf_backed_ocr_layout_source(
                session_factory,
                document_id=document_id,
            )
        )
        tasks.append(after_clear_build)
        await _wait_for_event(
            second_entered,
            description="the post-clear OCR build to enter",
        )
        release.set()
        before_clear, after_clear = await _wait_for_task(
            asyncio.gather(active_build, after_clear_build),
            description="the pre-clear and post-clear OCR builds",
        )

        assert after_clear.load_metrics.cache_hit is False
        assert after_clear.layout_context is not before_clear.layout_context
        cached_after_clear = await asyncio.wait_for(
            load_pdf_backed_ocr_layout_source(
                session_factory,
                document_id=document_id,
            ),
            timeout=_CONCURRENCY_TIMEOUT_SECONDS,
        )
        assert cached_after_clear.load_metrics.cache_hit is True
        assert cached_after_clear.layout_context is after_clear.layout_context
    finally:
        release.set()
        await _cancel_and_settle_tasks(
            tasks,
            description="cache-clear OCR build tasks",
        )
