from __future__ import annotations

from dataclasses import asdict

import pytest

from doc_processing.extraction.observability import StatementPipelineTelemetryRecord
from doc_processing.extraction.progress import report_required_progress


class _RecordingObserver:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def record(self, record: StatementPipelineTelemetryRecord) -> None:
        self.events.append(asdict(record))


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
            "stage": "progress",
            "status": "failed",
            "level": "error",
            "duration_ms": None,
            "error_type": "RuntimeError",
            "error_message": "progress backend unavailable",
            "payload_json": {"completed": 4, "total": 9},
        }
    ]
