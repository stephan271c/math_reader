from __future__ import annotations

import json

import pytest

from app.core.config import get_settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.contracts import OcrRawResult
from app.ingestion.ocr_providers.glm import normalize_glm_output
from app.observability.pipeline import PipelineTaskOutcome
from tests.app.ingestion.document_ocr.scenarios import _FakeProvider
from tests.ocr_fixtures import canonical_ocr_payload


class _RawProvider(_FakeProvider):
    normalize = staticmethod(normalize_glm_output)

    def __init__(self, markdown: str = "Paid\x00 OCR $x _ { 1 }$") -> None:
        super().__init__()
        self.markdown = markdown

    async def parse_pdf(self, source_pdf: bytes) -> OcrRawResult:
        self.parse_calls += 1
        return OcrRawResult(
            markdown=self.markdown,
            blocks=canonical_ocr_payload(self.markdown)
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
async def test_later_failure_retains_exact_output_and_retry_replaces_it(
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

    async with session_factory() as session:
        admission = await DocumentIngestService(session).admit_ocr_work(document_id)
        assert admission.should_enqueue
        await session.commit()

    retry_provider = _RawProvider("Replacement OCR $y _ { 2 }$")
    result = await DocumentOcrService(
        session_factory,
        provider=retry_provider,
        settings=get_settings(),
    ).process_document(document_id, expected_generation_id=generation)
    assert result is PipelineTaskOutcome.COMPLETED
    assert provider.parse_calls == 1
    assert retry_provider.ready_calls == retry_provider.parse_calls == 1
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        document = await session.get(Document, document_id)
        assert document.status is DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "Replacement OCR $y_{2}$"
        assert artifact.ocr_blocks_json[1] == []
        replacement = json.loads(
            await DocumentArtifactRepository(session).get_raw_ocr_result(document_id)
        )
        assert replacement == {
            "provider": retry_provider.name,
            "markdown": retry_provider.markdown,
            "blocks": canonical_ocr_payload(retry_provider.markdown)
            + [[{"future_provider_field": "uninterpreted\x00data"}]],
        }


@pytest.mark.parametrize("provider_fails", [False, True])
async def test_fresh_generation_runs_ocr_and_retains_old_output_until_replacement(
    session_factory,
    app_factory,
    _use_readable_pdf_line_index_for_fake_pdf_bytes,
    provider_fails,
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
    async with session_factory() as session:
        saved = await DocumentArtifactRepository(session).get_raw_ocr_result(
            document_id
        )
        generation = await DocumentPipelineStateService(
            session
        ).begin_fresh_pipeline_generation(document_id)
        await session.commit()

    class ReplacementProvider(_RawProvider):
        async def parse_pdf(self, source_pdf: bytes) -> OcrRawResult:
            async with session_factory() as session:
                assert (
                    await DocumentArtifactRepository(session).get_raw_ocr_result(
                        document_id
                    )
                    == saved
                )
            if provider_fails:
                self.parse_calls += 1
                raise RuntimeError("provider unavailable")
            return await super().parse_pdf(source_pdf)

    retry_provider = ReplacementProvider("Replacement OCR")
    service = DocumentOcrService(
        session_factory, provider=retry_provider, settings=get_settings()
    )
    if provider_fails:
        with pytest.raises(RuntimeError, match="provider unavailable"):
            await service.process_document(
                document_id, expected_generation_id=generation
            )
    else:
        result = await service.process_document(
            document_id, expected_generation_id=generation
        )
        assert result is PipelineTaskOutcome.COMPLETED
    assert retry_provider.parse_calls == 1
    async with session_factory() as session:
        retained = await DocumentArtifactRepository(session).get_raw_ocr_result(
            document_id
        )
        if provider_fails:
            assert retained == saved
        else:
            assert json.loads(retained)["markdown"] == "Replacement OCR"
