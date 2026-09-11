from __future__ import annotations

import json

import pytest

from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.contracts import OcrRawResult
from app.ingestion.ocr_providers.glm import normalize_glm_output
from app.observability.pipeline import PipelineTaskOutcome
from tests.app.ingestion.document_ocr.scenarios import _FakeProvider
from tests.ocr_fixtures import canonical_ocr_payload


class _RawProvider(_FakeProvider):
    normalize = staticmethod(normalize_glm_output)

    async def parse_pdf(self, source_pdf: bytes) -> OcrRawResult:
        self.parse_calls += 1
        return OcrRawResult(
            markdown="Paid\x00 OCR $x _ { 1 }$",
            blocks=canonical_ocr_payload("Paid\x00 OCR $x _ { 1 }$")
            + [[{"future_provider_field": "uninterpreted\x00data"}]],
        )


async def test_empty_response_is_retained_but_retry_runs_ocr_again(
    session_factory,
    app_factory,
) -> None:
    class EmptyProvider(_RawProvider):
        async def parse_pdf(self, source_pdf: bytes) -> OcrRawResult:
            return OcrRawResult(markdown="", blocks=[])

    document_id = await app_factory.create_ocr_pending_document()
    async with session_factory() as session:
        generation = (await session.get(Document, document_id)).pipeline_generation_id
    with pytest.raises(ValueError, match="markdown output was empty"):
        await DocumentOcrService(
            session_factory,
            provider=EmptyProvider(),
            settings=get_settings(),
        ).process_document(document_id, expected_generation_id=generation)
    async with session_factory() as session:
        saved = json.loads(
            await DocumentArtifactRepository(session).get_raw_ocr_result(document_id)
        )
        assert saved["markdown"] == ""
    provider = _RawProvider()
    outcome = await DocumentOcrService(
        session_factory,
        provider=provider,
        settings=get_settings(),
    ).process_document(document_id, expected_generation_id=generation)
    assert outcome is PipelineTaskOutcome.COMPLETED
    assert provider.parse_calls == 1


@pytest.mark.parametrize("failure_stage", ["normalize", "publication"])
async def test_retry_reuses_exact_raw_output_after_later_failure(
    session_factory,
    app_factory,
    monkeypatch,
    _use_readable_pdf_line_index_for_fake_pdf_bytes,
    failure_stage,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        generation = document.pipeline_generation_id
    provider = _RawProvider()
    service = DocumentOcrService(
        session_factory, provider=provider, settings=get_settings()
    )

    def fail_conversion(*args, **kwargs):
        raise RuntimeError("conversion failed")

    async def fail_publication(*args, **kwargs):
        raise RuntimeError("publication failed")

    with monkeypatch.context() as patch:
        if failure_stage == "normalize":
            patch.setattr(provider, "normalize", fail_conversion)
        else:
            patch.setattr(service, "_publish_ocr_with_alignment", fail_publication)
        with pytest.raises(RuntimeError, match="failed"):
            await service.process_document(
                document_id, expected_generation_id=generation
            )

    async with session_factory() as session:
        saved = json.loads(
            await DocumentArtifactRepository(session).get_raw_ocr_result(document_id)
        )
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact.ocr_markdown is None
        assert saved["markdown"] == "Paid\x00 OCR $x _ { 1 }$"
        assert saved["blocks"][1] == [
            {"future_provider_field": "uninterpreted\x00data"}
        ]

    # A fresh worker must recover without starting the runtime or invoking OCR.
    retry_provider = _RawProvider()
    result = await DocumentOcrService(
        session_factory,
        provider=retry_provider,
        settings=get_settings(),
    ).process_document(document_id, expected_generation_id=generation)
    assert result is PipelineTaskOutcome.COMPLETED
    assert provider.parse_calls == 1
    assert retry_provider.ready_calls == retry_provider.parse_calls == 0
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        document = await session.get(Document, document_id)
        assert document.status is DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "Paid OCR $x_{1}$"
        assert artifact.ocr_blocks_json[1] == []
        assert (
            json.loads(
                await DocumentArtifactRepository(session).get_raw_ocr_result(
                    document_id
                )
            )
            == saved
        )


@pytest.mark.parametrize("changed", ["provider", "source"])
async def test_raw_recovery_requires_matching_provider_and_source(
    session_factory,
    app_factory,
    _use_readable_pdf_line_index_for_fake_pdf_bytes,
    changed,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        generation = document.pipeline_generation_id
    provider = _RawProvider()
    await DocumentOcrService(
        session_factory, provider=provider, settings=get_settings()
    ).process_document(
        document_id,
        expected_generation_id=generation,
    )
    retry_provider = _RawProvider()
    if changed == "provider":
        retry_provider.name = "another-provider"
    else:
        async with session_factory() as session:
            artifact = await session.get(DocumentArtifact, document_id)
            artifact.source_pdf = b"different source PDF"
            await session.commit()
    await DocumentOcrService(
        session_factory, provider=retry_provider, settings=get_settings()
    ).process_document(
        document_id,
        expected_generation_id=generation,
    )
    assert retry_provider.parse_calls == 1
