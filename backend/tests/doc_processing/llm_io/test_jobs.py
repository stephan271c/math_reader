from __future__ import annotations

import asyncio
from pathlib import Path
from time import monotonic
from unittest.mock import AsyncMock, patch

import pytest

from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs


def test_load_prompt_file_validates_missing_and_empty_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing.md"
    with pytest.raises(FileNotFoundError, match="Prompt file not found"):
        load_prompt_file(missing)

    empty = tmp_path / "empty.md"
    empty.write_text(" \n\t", encoding="utf-8")
    with pytest.raises(ValueError, match="Prompt file is empty"):
        load_prompt_file(empty)


def test_load_prompt_file_returns_stripped_text(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.md"
    prompt.write_text("\n system prompt \n", encoding="utf-8")

    assert load_prompt_file(prompt) == "system prompt"


async def test_run_llm_jobs_limits_concurrency() -> None:
    active = 0
    max_active = 0

    async def worker(item: int, _idx: int, _total: int) -> int:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return item * 2

    results = await run_llm_jobs([1, 2, 3, 4], worker, concurrency=2)

    assert max_active == 2
    assert [result.value for result in results] == [2, 4, 6, 8]
    assert all(result.succeeded for result in results)


async def test_run_llm_jobs_clamps_zero_concurrency_to_one() -> None:
    active = 0
    max_active = 0

    async def worker(item: int, _idx: int, _total: int) -> int:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return item

    results = await run_llm_jobs([1, 2, 3], worker, concurrency=0)

    assert max_active == 1
    assert [result.value for result in results] == [1, 2, 3]


async def test_run_llm_jobs_applies_start_and_success_delays() -> None:
    async def worker(item: int, _idx: int, _total: int) -> int:
        return item

    sleep = AsyncMock()
    start_delay = AsyncMock(return_value=False)
    with (
        patch("doc_processing.llm_io.jobs.asyncio.sleep", sleep),
        patch(
            "doc_processing.llm_io.jobs._wait_for_abort_or_delay",
            start_delay,
        ),
    ):
        results = await run_llm_jobs(
            [1, 2, 3],
            worker,
            concurrency=3,
            delay_between_starts=1.5,
            delay_after_success=0.25,
        )

    assert [result.value for result in results] == [1, 2, 3]
    assert start_delay.await_count == 2
    assert all(call.args[1] == 1.5 for call in start_delay.await_args_list)
    assert [call.args for call in sleep.await_args_list] == [
        (0.25,),
        (0.25,),
        (0.25,),
    ]


async def test_run_llm_jobs_returns_structured_exception_results() -> None:
    async def worker(item: int, _idx: int, _total: int) -> int:
        if item == 2:
            raise RuntimeError("boom")
        return item

    results = await run_llm_jobs([1, 2, 3], worker, concurrency=2)

    assert [result.value for result in results] == [1, None, 3]
    assert results[1].error == "boom"
    assert isinstance(results[1].exception, RuntimeError)
    assert not results[1].succeeded


async def test_run_llm_jobs_notifies_when_each_job_finishes() -> None:
    notifications: list[tuple[int, bool]] = []

    async def worker(item: int, _idx: int, _total: int) -> int:
        await asyncio.sleep(0)
        return item * 10

    async def required_on_result(result) -> None:
        notifications.append((result.item, result.succeeded))

    results = await run_llm_jobs(
        [1, 2, 3],
        worker,
        concurrency=2,
        required_on_result=required_on_result,
    )

    assert [result.value for result in results] == [10, 20, 30]
    assert sorted(notifications) == [(1, True), (2, True), (3, True)]


async def test_run_llm_jobs_propagates_result_callback_failures() -> None:
    calls: list[int] = []

    async def worker(item: int, _idx: int, _total: int) -> int:
        calls.append(item)
        await asyncio.sleep(0)
        return item * 10

    async def required_on_result(_result) -> None:
        raise RuntimeError("progress backend unavailable")

    with pytest.raises(RuntimeError, match="progress backend unavailable"):
        await run_llm_jobs(
            [1],
            worker,
            concurrency=1,
            required_on_result=required_on_result,
        )

    assert calls == [1]


async def test_run_llm_jobs_cancels_remaining_jobs_after_result_callback_failure() -> (
    None
):
    started: list[int] = []
    cancelled: list[int] = []
    notifications: list[int] = []
    second_worker_started = asyncio.Event()
    never_release = asyncio.Event()

    async def worker(item: int, _idx: int, _total: int) -> int:
        started.append(item)
        if item == 1:
            await second_worker_started.wait()
            return item * 10
        if item == 2:
            second_worker_started.set()
            try:
                await never_release.wait()
            except asyncio.CancelledError:
                cancelled.append(item)
                raise
        return item * 10

    async def required_on_result(result) -> None:
        notifications.append(result.item)
        if result.item == 1:
            raise RuntimeError("progress backend unavailable")

    with pytest.raises(RuntimeError, match="progress backend unavailable"):
        await run_llm_jobs(
            [1, 2, 3, 4],
            worker,
            concurrency=2,
            required_on_result=required_on_result,
        )

    assert started == [1, 2]
    assert cancelled == [2]
    assert notifications == [1]


async def test_run_llm_jobs_result_callbacks_can_run_concurrently() -> None:
    started: list[int] = []
    notifications: list[int] = []
    both_workers_started = asyncio.Event()
    both_callbacks_started = asyncio.Event()
    release_callbacks = asyncio.Event()

    async def worker(item: int, _idx: int, _total: int) -> int:
        started.append(item)
        if len(started) == 2:
            both_workers_started.set()
        await both_workers_started.wait()
        return item * 10

    async def required_on_result(result) -> None:
        notifications.append(result.item)
        if len(notifications) == 2:
            both_callbacks_started.set()
        await release_callbacks.wait()

    run_task = asyncio.create_task(
        run_llm_jobs(
            [1, 2],
            worker,
            concurrency=2,
            required_on_result=required_on_result,
        )
    )
    try:
        await asyncio.wait_for(both_callbacks_started.wait(), timeout=1)
    finally:
        release_callbacks.set()

    results = await run_task

    assert sorted(started) == [1, 2]
    assert sorted(notifications) == [1, 2]
    assert [result.value for result in results] == [10, 20]


async def test_run_llm_jobs_result_callbacks_do_not_hold_worker_semaphore() -> None:
    started: list[int] = []
    first_callback_started = asyncio.Event()
    second_worker_finished = asyncio.Event()
    release_first_callback = asyncio.Event()

    async def worker(item: int, _idx: int, _total: int) -> int:
        started.append(item)
        if item == 2:
            second_worker_finished.set()
        return item * 10

    async def required_on_result(result) -> None:
        if result.item == 1:
            first_callback_started.set()
            await release_first_callback.wait()

    run_task = asyncio.create_task(
        run_llm_jobs(
            [1, 2],
            worker,
            concurrency=1,
            required_on_result=required_on_result,
        )
    )
    try:
        await asyncio.wait_for(first_callback_started.wait(), timeout=1)
        await asyncio.wait_for(second_worker_finished.wait(), timeout=1)
    finally:
        release_first_callback.set()

    results = await run_task

    assert started == [1, 2]
    assert [result.value for result in results] == [10, 20]


async def test_run_llm_jobs_result_callback_failure_interrupts_start_delay() -> None:
    async def worker(item: int, _idx: int, _total: int) -> int:
        return item

    async def required_on_result(_result) -> None:
        raise RuntimeError("progress backend unavailable")

    started_at = monotonic()
    with pytest.raises(RuntimeError, match="progress backend unavailable"):
        await asyncio.wait_for(
            run_llm_jobs(
                [1, 2],
                worker,
                concurrency=1,
                delay_between_starts=5,
                required_on_result=required_on_result,
            ),
            timeout=0.5,
        )

    assert monotonic() - started_at < 0.5


async def test_run_llm_jobs_stops_scheduling_when_requested() -> None:
    calls = 0

    def stop_requested() -> bool:
        return calls >= 2

    async def worker(item: int, _idx: int, _total: int) -> int:
        nonlocal calls
        calls += 1
        return item

    results = await run_llm_jobs(
        [1, 2, 3, 4],
        worker,
        concurrency=1,
        delay_between_starts=0.001,
        stop_requested=stop_requested,
    )

    assert [result.value for result in results] == [1, 2]


async def test_run_llm_jobs_reports_shutdown_before_worker_runs() -> None:
    stop_checks = 0
    worker = AsyncMock()

    def stop_requested() -> bool:
        nonlocal stop_checks
        stop_checks += 1
        return stop_checks > 2

    results = await run_llm_jobs(
        [1, 2],
        worker,
        concurrency=1,
        stop_requested=stop_requested,
        stop_error="stopped",
    )

    assert [result.error for result in results] == ["stopped", "stopped"]
    worker.assert_not_awaited()
