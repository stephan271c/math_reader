"""Shared scheduling helpers for batches of independent LLM jobs.

The runner reports worker failures as ``LLMJobResult`` values so batch callers
can keep partial results. Required result callbacks are orchestration-critical:
their failures abort pending work and propagate to the caller.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Generic, TypeVar

InputT = TypeVar("InputT")
ResultT = TypeVar("ResultT")


@dataclass(frozen=True, slots=True)
class LLMJobResult(Generic[InputT, ResultT]):
    """Result for one scheduled LLM job.

    ``succeeded`` means the worker completed without orchestration or worker
    errors. ``value`` may still be ``None`` if the worker returns ``None``.
    """

    item: InputT
    value: ResultT | None
    error: str | None
    exception: BaseException | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and self.exception is None


def load_prompt_file(prompt_file: Path) -> str:
    """Load a required prompt file and reject missing or blank prompt text."""

    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    prompt_text = prompt_file.read_text(encoding="utf-8").strip()
    if not prompt_text:
        raise ValueError(f"Prompt file is empty: {prompt_file}")
    return prompt_text


async def _run_llm_job(
    *,
    item: InputT,
    worker: Callable[[], Awaitable[ResultT]],
    success_cooldown_seconds: float = 0,
    stop_requested: Callable[[], bool] | None = None,
    stop_error: str = "Shutdown requested",
) -> LLMJobResult[InputT, ResultT]:
    if stop_requested is not None and stop_requested():
        return LLMJobResult(item=item, value=None, error=stop_error)

    try:
        value = await worker()
    except Exception as exc:  # noqa: BLE001
        return LLMJobResult(item=item, value=None, error=str(exc), exception=exc)

    if success_cooldown_seconds > 0:
        await asyncio.sleep(success_cooldown_seconds)

    return LLMJobResult(item=item, value=value, error=None)


async def _run_llm_job_and_notify(
    *,
    item: InputT,
    worker: Callable[[], Awaitable[ResultT]],
    semaphore: asyncio.Semaphore,
    success_cooldown_seconds: float = 0,
    stop_requested: Callable[[], bool] | None = None,
    stop_error: str = "Shutdown requested",
    abort_event: asyncio.Event,
    required_on_result: Callable[
        [LLMJobResult[InputT, ResultT]], Awaitable[None] | None
    ]
    | None = None,
) -> LLMJobResult[InputT, ResultT]:
    async with semaphore:
        if abort_event.is_set():
            return LLMJobResult(item=item, value=None, error=stop_error)

        result = await _run_llm_job(
            item=item,
            worker=worker,
            success_cooldown_seconds=success_cooldown_seconds,
            stop_requested=stop_requested,
            stop_error=stop_error,
        )

    if required_on_result is not None and not abort_event.is_set():
        try:
            maybe_awaitable = required_on_result(result)
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        except Exception:
            abort_event.set()
            raise
    return result


async def _cancel_and_drain_tasks(
    tasks: Sequence[asyncio.Task[LLMJobResult[InputT, ResultT]]],
) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _wait_for_abort_or_delay(
    abort_event: asyncio.Event,
    delay: float,
) -> bool:
    try:
        await asyncio.wait_for(abort_event.wait(), timeout=delay)
    except TimeoutError:
        return False
    return True


async def run_llm_jobs(
    items: Sequence[InputT],
    worker: Callable[[InputT, int, int], Awaitable[ResultT]],
    *,
    concurrency: int,
    delay_between_starts: float = 0,
    success_cooldown_seconds: float = 0,
    stop_requested: Callable[[], bool] | None = None,
    stop_error: str = "Shutdown requested",
    required_on_result: Callable[
        [LLMJobResult[InputT, ResultT]], Awaitable[None] | None
    ]
    | None = None,
) -> list[LLMJobResult[InputT, ResultT]]:
    """Run LLM jobs with bounded concurrency.

    Worker exceptions are returned as structured ``LLMJobResult`` failures.
    ``required_on_result`` is part of orchestration: if it raises, the original
    exception propagates after unfinished jobs are cancelled and drained. Once
    such a failure is observed, new scheduling stops and any pending start delay
    is interrupted.

    Result callbacks run after the worker semaphore is released and may run
    concurrently. Callers that need ordered or mutually exclusive callbacks must
    provide that ordering in their callback adapter.
    """

    semaphore = asyncio.Semaphore(max(1, concurrency))
    abort_event = asyncio.Event()
    tasks: list[asyncio.Task[LLMJobResult[InputT, ResultT]]] = []
    total = len(items)

    for position, item in enumerate(items, start=1):
        if abort_event.is_set():
            break
        if stop_requested is not None and stop_requested():
            break

        tasks.append(
            asyncio.create_task(
                _run_llm_job_and_notify(
                    item=item,
                    worker=lambda item=item, position=position: worker(
                        item, position, total
                    ),
                    semaphore=semaphore,
                    success_cooldown_seconds=success_cooldown_seconds,
                    stop_requested=stop_requested,
                    stop_error=stop_error,
                    required_on_result=required_on_result,
                    abort_event=abort_event,
                )
            )
        )

        if position < total and delay_between_starts > 0:
            if await _wait_for_abort_or_delay(abort_event, delay_between_starts):
                break

    if not tasks:
        return []
    try:
        return await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        await _cancel_and_drain_tasks(tasks)
        raise
    except Exception:
        await _cancel_and_drain_tasks(tasks)
        raise


__all__ = [
    "LLMJobResult",
    "load_prompt_file",
    "run_llm_jobs",
]
