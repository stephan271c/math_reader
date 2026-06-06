from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class OcrTaskCall:
    document_id: str
    extraction_config: dict[str, Any] | None
    thread_id: int


@dataclass(frozen=True, slots=True)
class StatementTaskCall:
    document_id: str
    extraction_config: dict[str, Any] | None
    force_refresh: bool
    thread_id: int


class CapturedDocumentTasks:
    def __init__(self) -> None:
        self.ocr_calls: list[OcrTaskCall] = []
        self.statement_calls: list[StatementTaskCall] = []
        self._ocr_failure: Exception | None = None
        self._statement_failure: Exception | None = None

    def record_ocr(
        self,
        document_id: object,
        extraction_config: dict[str, Any] | None = None,
        *,
        thread_id: int,
    ) -> None:
        if self._ocr_failure is not None:
            raise self._ocr_failure
        self.ocr_calls.append(
            OcrTaskCall(
                document_id=str(document_id),
                extraction_config=extraction_config,
                thread_id=thread_id,
            )
        )

    def record_statements(
        self,
        document_id: object,
        extraction_config: dict[str, Any] | None = None,
        force_refresh: bool = False,
        *,
        thread_id: int,
    ) -> None:
        if self._statement_failure is not None:
            raise self._statement_failure
        self.statement_calls.append(
            StatementTaskCall(
                document_id=str(document_id),
                extraction_config=extraction_config,
                force_refresh=force_refresh,
                thread_id=thread_id,
            )
        )

    def fail_ocr_with(self, exc: Exception) -> None:
        self._ocr_failure = exc

    def fail_statements_with(self, exc: Exception) -> None:
        self._statement_failure = exc

    def clear_failures(self) -> None:
        self._ocr_failure = None
        self._statement_failure = None

    def clear(self) -> None:
        self.ocr_calls.clear()
        self.statement_calls.clear()
        self.clear_failures()

    def ocr_payloads(self) -> list[tuple[str, dict[str, Any] | None]]:
        return [(call.document_id, call.extraction_config) for call in self.ocr_calls]

    def statement_payloads(self) -> list[tuple[str, dict[str, Any] | None, bool]]:
        return [
            (call.document_id, call.extraction_config, call.force_refresh)
            for call in self.statement_calls
        ]
