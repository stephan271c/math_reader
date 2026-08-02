from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select

from app.core.config import get_settings
from app.documents.alignment.service import (
    AlignmentBuildOrReplaceResult,
    AlignmentIndexService,
)
from app.documents.alignment.sources import (
    AlignmentSourceOcrNotReadyError,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.ocr import (
    DocumentOcrService,
)
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProviderIdentity,
    OcrProviderMetadata,
)
from app.observability.models import ObservabilityEvent
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from tests.ocr_fixtures import canonical_ocr_payload

_SOURCE_PDF_SELECT_RE = re.compile(r"\bdocument_artifacts(?:_\d+)?\.source_pdf\b")


class _FakeGlmParseResponse:
    def __init__(self, markdown_result: str, json_result: object) -> None:
        self.markdown_result = markdown_result
        self.json_result = json_result


class _SuccessfulGlmParser:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def parse(self, path: str, save_layout_visualization: bool = False):
        assert Path(path).exists()
        assert Path(path).read_bytes() == b"%PDF-1.4 fake"
        assert save_layout_visualization is False
        return _FakeGlmParseResponse(
            markdown_result="# Parsed OCR",
            json_result=canonical_ocr_payload("Parsed OCR", index=1),
        )


class _FailingGlmParser(_SuccessfulGlmParser):
    def parse(self, path: str, save_layout_visualization: bool = False):
        raise RuntimeError("ocr failed")


class _SuccessfulAlignmentIndexService:
    async def build_or_replace_all_alignment_pages_from_source(
        self, **kwargs
    ) -> AlignmentBuildOrReplaceResult:
        source = kwargs["source"]
        assert source.source.content.markdown == "# Parsed OCR"
        assert source.source.content.copy_blocks() == canonical_ocr_payload(
            "Parsed OCR", index=1
        )
        assert source.source.source_pdf == b"%PDF-1.4 fake"
        assert kwargs["commit_on_success"] is False
        return AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=1)


class _SourceContractFailingAlignmentIndexService:
    async def build_or_replace_all_alignment_pages_from_source(
        self, **kwargs
    ) -> AlignmentBuildOrReplaceResult:
        del kwargs
        raise AlignmentSourceOcrNotReadyError("OCR source is not ready")


def _parser_returning_json_result(json_result: object) -> type[_SuccessfulGlmParser]:
    class _Parser(_SuccessfulGlmParser):
        def parse(self, path: str, save_layout_visualization: bool = False):
            assert Path(path).exists()
            assert Path(path).read_bytes() == b"%PDF-1.4 fake"
            assert save_layout_visualization is False
            return _FakeGlmParseResponse(
                markdown_result="# Parsed OCR",
                json_result=json_result,
            )

    return _Parser


class _FakeProvider:
    identity = OcrProviderIdentity(name="fake-ocr", version="1.0")

    def __init__(self) -> None:
        self.ready_calls = 0
        self.parse_calls = 0

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        assert verify_generation is False
        self.ready_calls += 1

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        assert source_pdf == b"%PDF-1.4 fake"
        self.parse_calls += 1
        return OcrParseResult(
            content=CanonicalOcrContent(
                markdown="# Parsed OCR",
                blocks=canonical_ocr_payload("Parsed OCR", index=1),
            ),
            provider_metadata=OcrProviderMetadata(model="fake-model"),
        )

    def runtime_diagnostic_fields(
        self,
        *,
        verify_generation: bool,
    ) -> dict[str, object]:
        return {
            "ocr_api_host": "127.0.0.1",
            "ocr_api_port": 8080,
            "ocr_manage_container": True,
            "verify_generation": verify_generation,
        }


class _PausedParseProvider(_FakeProvider):
    def __init__(self) -> None:
        super().__init__()
        self.parse_started = asyncio.Event()
        self.resume_parse = asyncio.Event()

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        self.parse_started.set()
        await self.resume_parse.wait()
        return await super().parse_pdf(source_pdf)


class _FailingReadyProvider(_FakeProvider):
    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        del verify_generation
        raise RuntimeError("runtime failed")


class _FailingParseProvider(_FakeProvider):
    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        del source_pdf
        raise RuntimeError("ocr failed")


class _BlocklessProvider(_FakeProvider):
    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        assert source_pdf == b"%PDF-1.4 fake"
        self.parse_calls += 1
        return OcrParseResult(
            content=CanonicalOcrContent(
                markdown="Caption remains in Markdown",
                blocks=[[]],
            ),
        )


class _FakeGlmRuntimeManager:
    def __init__(self) -> None:
        self.calls = 0

    async def ensure_runtime_async(self, *, verify_generation: bool = True) -> None:
        assert verify_generation is False
        self.calls += 1


async def _events_for_document(session_factory, document_id: UUID):
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id)
                )
            )
        ).all()


async def _event_by_type(session_factory, document_id: UUID, event_type: str):
    events = await _events_for_document(session_factory, document_id)
    return next(event for event in events if event.event_type == event_type)


async def _assert_document_status(
    session_factory,
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == status


def _ocr_service_with(
    monkeypatch,
    session_factory,
    *,
    alignment_build_or_replace=None,
    provider=None,
) -> DocumentOcrService:
    if alignment_build_or_replace is not None:
        monkeypatch.setattr(
            AlignmentIndexService,
            "build_or_replace_all_alignment_pages_from_source",
            alignment_build_or_replace,
        )
    return DocumentOcrService(
        session_factory,
        provider=provider or _FakeProvider(),
        settings=get_settings(),
    )


def _payload_subset(
    payload_json: dict[str, Any],
    expected_payload: dict[str, Any],
) -> bool:
    return {key: payload_json[key] for key in expected_payload} == expected_payload


__all__ = (
    "_BlocklessProvider",
    "_FailingParseProvider",
    "_FailingReadyProvider",
    "_FakeGlmRuntimeManager",
    "_FakeProvider",
    "_PausedParseProvider",
    "_SOURCE_PDF_SELECT_RE",
    "_SourceContractFailingAlignmentIndexService",
    "_SuccessfulAlignmentIndexService",
    "_SuccessfulGlmParser",
    "_assert_document_status",
    "_event_by_type",
    "_events_for_document",
    "_ocr_service_with",
    "_parser_returning_json_result",
    "_payload_subset",
)
