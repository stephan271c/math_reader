from __future__ import annotations

from dataclasses import asdict

import pytest

from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
)
from doc_processing.extraction.progress import (
    is_progress_milestone,
    report_required_progress,
)


class _RecordingObserver:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def record(self, record: StatementPipelineTelemetryRecord) -> None:
        self.events.append(asdict(record))


def test_progress_milestones_report_every_large_job_completion() -> None:
    reported = [0]
    last_reported = 0
    for completed in range(1, 101):
        if is_progress_milestone(
            last_reported=last_reported,
            completed=completed,
            total=100,
        ):
            reported.append(completed)
            last_reported = completed

    assert reported == list(range(101))


def test_progress_milestones_report_every_small_job_completion() -> None:
    reported = [0]
    last_reported = 0
    for completed in range(1, 5):
        if is_progress_milestone(
            last_reported=last_reported,
            completed=completed,
            total=4,
        ):
            reported.append(completed)
            last_reported = completed

    assert reported == [0, 1, 2, 3, 4]


def test_progress_milestones_reject_duplicates_and_counts_beyond_total() -> None:
    assert not is_progress_milestone(last_reported=3, completed=3, total=17)
    assert not is_progress_milestone(last_reported=3, completed=18, total=17)


async def test_report_required_progress_accepts_sync_callback() -> None:
    calls: list[tuple[int, int]] = []

    def progress_callback(completed: int, total: int) -> None:
        calls.append((completed, total))

    await report_required_progress(
        progress_callback=progress_callback,
        observer=None,
        completed=2,
        total=5,
    )

    assert calls == [(2, 5)]


async def test_report_required_progress_accepts_async_callback() -> None:
    calls: list[tuple[int, int]] = []

    async def progress_callback(completed: int, total: int) -> None:
        calls.append((completed, total))

    await report_required_progress(
        progress_callback=progress_callback,
        observer=None,
        completed=3,
        total=5,
    )

    assert calls == [(3, 5)]


async def test_report_required_progress_records_failure_and_reraises_original() -> None:
    observer = _RecordingObserver()
    original_error = RuntimeError("progress backend unavailable")

    async def progress_callback(_completed: int, _total: int) -> None:
        raise original_error

    with pytest.raises(RuntimeError) as exc_info:
        await report_required_progress(
            progress_callback=progress_callback,
            observer=observer,
            completed=4,
            total=9,
        )

    assert exc_info.value is original_error
    assert observer.events == [
        {
            "stage": StatementTelemetryStage.PROGRESS,
            "status": StatementTelemetryStatus.FAILED,
            "level": "error",
            "duration_ms": None,
            "error_type": "RuntimeError",
            # Framework-neutral callbacks no longer carry exception text; the
            # plain log record retains it.
            "error_message": None,
            "fields": {"completed": 4, "total": 9},
        }
    ]
