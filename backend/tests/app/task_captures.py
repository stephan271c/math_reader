from __future__ import annotations

from dataclasses import dataclass
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReferencePayload,
    ExtractionConfigReference,
    parse_extraction_config_reference,
)


def _symbolic_model_ref(
    reference: ExtractionConfigReferencePayload | ExtractionConfigReference | None,
) -> str | None:
    if reference is None:
        return None
    parsed = (
        reference
        if isinstance(reference, ExtractionConfigReference)
        else parse_extraction_config_reference(reference)
    )
    return f"{parsed.provider_slug}:{parsed.remote_model_id}"


@dataclass(frozen=True, slots=True)
class OcrTaskCall:
    document_id: str
    expected_generation_id: str
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionConfigReference | None
    )
    parent_request_id: str | None
    thread_id: int

    @property
    def extraction_model_ref(self) -> str | None:
        return _symbolic_model_ref(self.extraction_config_reference)


@dataclass(frozen=True, slots=True)
class StatementTaskCall:
    document_id: str
    expected_generation_id: str
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionConfigReference | None
    )
    parent_request_id: str | None
    thread_id: int

    @property
    def extraction_model_ref(self) -> str | None:
        return _symbolic_model_ref(self.extraction_config_reference)


@dataclass(frozen=True, slots=True)
class RagTaskCall:
    document_id: str
    expected_generation_id: str
    run_token: str
    parent_request_id: str | None
    thread_id: int


@dataclass(frozen=True, slots=True)
class MetadataTaskCall:
    document_id: str
    expected_generation_id: str
    extraction_config_reference: ExtractionConfigReferencePayload
    attempt_id: str
    parent_request_id: str | None


class CapturedDocumentTasks:
    def __init__(self) -> None:
        self.ocr_calls: list[OcrTaskCall] = []
        self.statement_calls: list[StatementTaskCall] = []
        self.rag_calls: list[RagTaskCall] = []
        self.metadata_calls: list[MetadataTaskCall] = []
        self.metadata_failure: Exception | None = None
        self._ocr_failure: Exception | None = None
        self._statement_failure: Exception | None = None
        self._rag_failure: Exception | None = None

    def record_ocr(
        self,
        document_id: object,
        extraction_config_reference: (
            ExtractionConfigReferencePayload | ExtractionConfigReference | None
        ) = None,
        *,
        expected_generation_id: object,
        parent_request_id: str | None,
        thread_id: int,
    ) -> None:
        if self._ocr_failure is not None:
            raise self._ocr_failure
        self.ocr_calls.append(
            OcrTaskCall(
                document_id=str(document_id),
                expected_generation_id=str(expected_generation_id),
                extraction_config_reference=extraction_config_reference,
                parent_request_id=parent_request_id,
                thread_id=thread_id,
            )
        )

    def record_statements(
        self,
        document_id: object,
        extraction_config_reference: (
            ExtractionConfigReferencePayload | ExtractionConfigReference | None
        ) = None,
        *,
        expected_generation_id: object,
        parent_request_id: str | None,
        thread_id: int,
    ) -> None:
        if self._statement_failure is not None:
            raise self._statement_failure
        self.statement_calls.append(
            StatementTaskCall(
                document_id=str(document_id),
                expected_generation_id=str(expected_generation_id),
                extraction_config_reference=extraction_config_reference,
                parent_request_id=parent_request_id,
                thread_id=thread_id,
            )
        )

    def fail_ocr_with(self, exc: Exception) -> None:
        self._ocr_failure = exc

    def fail_statements_with(self, exc: Exception) -> None:
        self._statement_failure = exc

    def record_rag(
        self,
        document_id: object,
        *,
        expected_generation_id: object,
        run_token: object,
        parent_request_id: str | None,
        thread_id: int,
    ) -> None:
        if self._rag_failure is not None:
            raise self._rag_failure
        self.rag_calls.append(
            RagTaskCall(
                document_id=str(document_id),
                expected_generation_id=str(expected_generation_id),
                run_token=str(run_token),
                parent_request_id=parent_request_id,
                thread_id=thread_id,
            )
        )

    def fail_rag_with(self, exc: Exception) -> None:
        self._rag_failure = exc

    def clear_failures(self) -> None:
        self._ocr_failure = None
        self._statement_failure = None
        self._rag_failure = None
        self.metadata_failure = None

    def clear(self) -> None:
        self.ocr_calls.clear()
        self.statement_calls.clear()
        self.rag_calls.clear()
        self.metadata_calls.clear()
        self.clear_failures()

    def ocr_payloads(self) -> list[tuple[str, str | None]]:
        return [
            (call.document_id, call.extraction_model_ref) for call in self.ocr_calls
        ]

    def statement_payloads(self) -> list[tuple[str, str | None]]:
        return [
            (call.document_id, call.extraction_model_ref)
            for call in self.statement_calls
        ]

    def rag_payloads(self) -> list[str]:
        return [call.document_id for call in self.rag_calls]
