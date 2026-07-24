from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.extraction_config_handoff import (
    DatabaseExtractionConfigReference,
    ExtractionConfigReferencePayload,
    ExtractionTaskReference,
)


def _database_config_id(
    reference: ExtractionConfigReferencePayload | ExtractionTaskReference | None,
) -> str | None:
    if isinstance(reference, DatabaseExtractionConfigReference):
        return str(reference.config_id)
    if reference is None or reference.get("kind") != "database":
        return None
    return reference.get("config_id")


@dataclass(frozen=True, slots=True)
class OcrTaskCall:
    document_id: str
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionTaskReference | None
    )
    parent_request_id: str | None
    thread_id: int

    @property
    def extraction_config_id(self) -> str | None:
        return _database_config_id(self.extraction_config_reference)


@dataclass(frozen=True, slots=True)
class StatementTaskCall:
    document_id: str
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionTaskReference | None
    )
    force_refresh: bool
    parent_request_id: str | None
    thread_id: int

    @property
    def extraction_config_id(self) -> str | None:
        return _database_config_id(self.extraction_config_reference)


class CapturedDocumentTasks:
    def __init__(self) -> None:
        self.ocr_calls: list[OcrTaskCall] = []
        self.statement_calls: list[StatementTaskCall] = []
        self._ocr_failure: Exception | None = None
        self._statement_failure: Exception | None = None

    def record_ocr(
        self,
        document_id: object,
        extraction_config_reference: (
            ExtractionConfigReferencePayload | ExtractionTaskReference | None
        ) = None,
        *,
        parent_request_id: str | None,
        thread_id: int,
    ) -> None:
        if self._ocr_failure is not None:
            raise self._ocr_failure
        self.ocr_calls.append(
            OcrTaskCall(
                document_id=str(document_id),
                extraction_config_reference=extraction_config_reference,
                parent_request_id=parent_request_id,
                thread_id=thread_id,
            )
        )

    def record_statements(
        self,
        document_id: object,
        extraction_config_reference: (
            ExtractionConfigReferencePayload | ExtractionTaskReference | None
        ) = None,
        force_refresh: bool = False,
        *,
        parent_request_id: str | None,
        thread_id: int,
    ) -> None:
        if self._statement_failure is not None:
            raise self._statement_failure
        self.statement_calls.append(
            StatementTaskCall(
                document_id=str(document_id),
                extraction_config_reference=extraction_config_reference,
                force_refresh=force_refresh,
                parent_request_id=parent_request_id,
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

    def ocr_payloads(self) -> list[tuple[str, str | None]]:
        return [
            (call.document_id, call.extraction_config_id) for call in self.ocr_calls
        ]

    def statement_payloads(self) -> list[tuple[str, str | None, bool]]:
        return [
            (call.document_id, call.extraction_config_id, call.force_refresh)
            for call in self.statement_calls
        ]
