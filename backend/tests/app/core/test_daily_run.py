from __future__ import annotations

import asyncio
from datetime import date

from app.core.daily_run import DailyRunGate


async def test_daily_run_gate_coalesces_concurrent_calls_after_owned_completion() -> (
    None
):
    gate = DailyRunGate()
    operation_started = asyncio.Event()
    release_operation = asyncio.Event()
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        operation_started.set()
        await release_operation.wait()
        return "completed"

    first = asyncio.create_task(gate.run(date(2026, 7, 26), operation))
    await operation_started.wait()
    second = asyncio.create_task(gate.run(date(2026, 7, 26), operation))
    await asyncio.sleep(0)

    assert calls == 1
    assert not first.done()
    assert not second.done()

    release_operation.set()

    assert await asyncio.gather(first, second) == ["completed", None]
    assert calls == 1


async def test_daily_run_gate_retries_after_unsuccessful_result() -> None:
    gate = DailyRunGate()
    results = iter((None, "completed"))

    async def operation() -> str | None:
        return next(results)

    assert await gate.run(date(2026, 7, 26), operation) is None
    assert await gate.run(date(2026, 7, 26), operation) == "completed"
    assert await gate.run(date(2026, 7, 26), operation) is None
