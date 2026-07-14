from __future__ import annotations

import asyncio

import pytest

from tests.app import chat_streaming_helpers


async def test_cancel_unsettled_task_waits_for_settlement_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child_started = asyncio.Event()
    first_cancel_blocker = asyncio.Event()
    first_cancel_received = asyncio.Event()
    second_cancel_blocker = asyncio.Event()
    second_cancel_received = asyncio.Event()
    allow_terminal_settlement = asyncio.Event()
    child_settled = asyncio.Event()
    diagnostic_timed_out = asyncio.Event()

    async def cancellation_resistant_child() -> None:
        child_started.set()
        try:
            await first_cancel_blocker.wait()
        except asyncio.CancelledError:
            first_cancel_received.set()
        try:
            await second_cancel_blocker.wait()
        except asyncio.CancelledError:
            second_cancel_received.set()
            await allow_terminal_settlement.wait()
        finally:
            child_settled.set()

    child = asyncio.create_task(cancellation_resistant_child())
    await asyncio.wait_for(child_started.wait(), timeout=1)

    async def report_diagnostic_timeout(tasks, *, timeout):
        assert tuple(tasks) == (child,)
        assert timeout == 1
        await asyncio.wait_for(first_cancel_received.wait(), timeout=1)
        diagnostic_timed_out.set()
        return set(), {child}

    monkeypatch.setattr(
        chat_streaming_helpers.asyncio,
        "wait",
        report_diagnostic_timeout,
    )
    owner = asyncio.create_task(chat_streaming_helpers._cancel_unsettled_task(child))
    try:
        await asyncio.wait_for(diagnostic_timed_out.wait(), timeout=1)
        await asyncio.wait_for(second_cancel_received.wait(), timeout=1)

        assert not child.done()
        assert not owner.done()

        allow_terminal_settlement.set()
        with pytest.raises(
            AssertionError,
            match="cancelled task did not settle within 1 second",
        ):
            await owner
        assert child.done()
        assert child_settled.is_set()
    finally:
        first_cancel_blocker.set()
        second_cancel_blocker.set()
        allow_terminal_settlement.set()
        child.cancel()
        owner.cancel()
        await asyncio.gather(child, owner, return_exceptions=True)
