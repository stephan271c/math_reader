"""Process-local telemetry capture used by behavior tests after SQL removal."""

from __future__ import annotations

from typing import Any

from app.observability.contracts import DiagnosticEvent, LlmUsageRecord
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.llm_usage import NormalizedLlmUsageRecorder


diagnostic_events: list[DiagnosticEvent] = []
llm_usage_records: list[LlmUsageRecord] = []


class CapturedDiagnostic:
    def __init__(self, event: DiagnosticEvent) -> None:
        self._event = event

    def __getattr__(self, name: str) -> Any:
        if name == "event_type":
            return self._event.event_name
        if name == "payload_json":
            return self._event.fields or {}
        if name == "correlation_json":
            return {
                key: str(value)
                for key, value in self._event.correlation.to_mapping().items()
            }
        return getattr(self._event, name)


class CapturedUsage:
    def __init__(self, record: LlmUsageRecord) -> None:
        self._record = record

    def __getattr__(self, name: str) -> Any:
        if hasattr(self._record.metrics, name):
            return getattr(self._record.metrics, name)
        if hasattr(self._record.correlation, name):
            return getattr(self._record.correlation, name)
        return getattr(self._record, name)


def install_telemetry_capture(monkeypatch: Any) -> None:
    diagnostic_events.clear()
    llm_usage_records.clear()
    original_diagnostic_record = DiagnosticRecorder.record
    original_usage_record = NormalizedLlmUsageRecorder.record

    async def capture_diagnostic(self, event, *, exception=None) -> None:
        diagnostic_events.append(event)
        await original_diagnostic_record(self, event, exception=exception)

    async def capture_usage(self, record) -> None:
        llm_usage_records.append(record)
        await original_usage_record(self, record)

    monkeypatch.setattr(DiagnosticRecorder, "record", capture_diagnostic)
    monkeypatch.setattr(NormalizedLlmUsageRecorder, "record", capture_usage)
