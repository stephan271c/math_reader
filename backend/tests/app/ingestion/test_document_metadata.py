from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact, DocumentSearchMetadata
from app.ingestion.document_metadata import (
    DocumentMetadataService,
    invalidate_document_metadata,
    metadata_retry_reference,
)
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from doc_processing.extraction.document_metadata import DocumentMetadataOutput
from tests.app.extraction_reference_fixtures import emergency_extraction_reference


@pytest.fixture
def service(session_factory):
    return DocumentMetadataService(session_factory, settings=Settings(_env_file=None))


@pytest.fixture
def provider(monkeypatch):
    calls = []

    async def resolve(self, reference_arg, *, document_id):
        return ResolvedExtractionPipelineConfig(
            api_key="test",
            provider_slug="openai",
            model=reference_arg["remote_model_id"],
            provider="openai",
            base_url="https://example.test",
            api_protocol=reference_arg["api_protocol"],
            chunk_limit=reference_arg["chunk_limit"],
            reasoning_effort=reference_arg["reasoning_effort"],
            reasoning_control_kind=reference_arg["reasoning_control_kind"],
        )

    async def extract(chunk, *, config, usage_observer):
        calls.append((chunk, config))
        return DocumentMetadataOutput(
            title="Yoneda Lemma",
            key_terms=["category theory"],
            concepts=["representable functors"],
        )

    monkeypatch.setattr(
        "app.ingestion.document_metadata.ExtractionConfigResolver.resolve_task_reference",
        resolve,
    )
    monkeypatch.setattr(
        "app.ingestion.document_metadata.extract_document_metadata", extract
    )
    return calls


@pytest.mark.parametrize(
    "title_origin,expected_title",
    [
        ("filename", "Yoneda Lemma"),
        ("arxiv", "Authoritative title"),
        ("user", "Authoritative title"),
    ],
)
async def test_metadata_success_authority_duplicate_and_retry_idempotency(
    session_factory, app_factory, service, provider, title_origin, expected_title
):
    document_id = await app_factory.create_ocr_ready_document(
        title="Authoritative title", original_filename="1234.56789v2.pdf"
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        generation = document.pipeline_generation_id
        document.title_origin = title_origin
        await session.commit()
    reference = emergency_extraction_reference()
    attempt = await service.admit(
        document_id, reference, expected_generation_id=generation
    )
    assert attempt is not None
    assert (
        await service.admit(document_id, reference, expected_generation_id=generation)
        is None
    )
    assert await service.run(
        document_id, reference, expected_generation_id=generation, attempt_id=attempt
    )
    assert not await service.run(
        document_id, reference, expected_generation_id=generation, attempt_id=attempt
    )
    assert (
        await service.admit(document_id, reference, expected_generation_id=generation)
        is None
    )
    assert len(provider) == 1
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        metadata = await session.get(DocumentSearchMetadata, document_id)
        assert document.title == expected_title
        assert document.status == DocumentStatus.ocr_ready
        assert document.original_filename == "1234.56789v2.pdf"
        assert metadata.status == "succeeded"
        assert metadata.extracted_title == "Yoneda Lemma"
        assert metadata.provenance["first_chunk_sha256"]
        assert metadata.provenance["prompt_version"]
        assert await metadata_retry_reference(session, document_id) == (
            generation,
            reference,
        )


async def test_failure_and_expired_attempt_retry_only_metadata(
    session_factory, app_factory, service, provider, monkeypatch
):
    document_id = await app_factory.create_ocr_ready_document()
    async with session_factory() as session:
        generation = (await session.get(Document, document_id)).pipeline_generation_id
    reference = emergency_extraction_reference()
    attempt = await service.admit(
        document_id, reference, expected_generation_id=generation
    )

    async def fail(*args, **kwargs):
        raise RuntimeError("sensitive provider details")

    monkeypatch.setattr(
        "app.ingestion.document_metadata.extract_document_metadata", fail
    )
    with pytest.raises(RuntimeError):
        await service.run(
            document_id,
            reference,
            expected_generation_id=generation,
            attempt_id=attempt,
        )
    async with session_factory() as session:
        metadata = await session.get(DocumentSearchMetadata, document_id)
        assert metadata.status == "failed"
        assert metadata.error == "RuntimeError"
        assert (
            await session.get(Document, document_id)
        ).status == DocumentStatus.ocr_ready
    retry = await service.admit(
        document_id, reference, expected_generation_id=generation
    )
    assert retry != attempt
    assert not await service.fail(document_id, attempt_id=attempt, error="old attempt")
    async with session_factory() as session:
        metadata = await session.get(DocumentSearchMetadata, document_id)
        metadata.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await session.commit()
    assert await service.admit(
        document_id, reference, expected_generation_id=generation
    ) not in (None, retry)


@pytest.mark.parametrize("replacement", ["ocr", "generation", "deleted"])
async def test_late_completion_cannot_publish_after_source_replacement(
    session_factory, app_factory, service, provider, monkeypatch, replacement
):
    document_id = await app_factory.create_ocr_ready_document()
    async with session_factory() as session:
        generation = (await session.get(Document, document_id)).pipeline_generation_id
    reference = emergency_extraction_reference()
    attempt = await service.admit(
        document_id, reference, expected_generation_id=generation
    )

    async def replace_during_llm(*args, **kwargs):
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            if replacement == "deleted":
                await session.delete(document)
            elif replacement == "generation":
                document.pipeline_generation_id = uuid4()
            else:
                artifact = await session.get(DocumentArtifact, document_id)
                artifact.ocr_revision += 1
                artifact.ocr_markdown = "# Replaced OCR"
                await invalidate_document_metadata(session, document)
            await session.commit()
        return DocumentMetadataOutput(
            title="Stale title", key_terms=["stale"], concepts=[]
        )

    monkeypatch.setattr(
        "app.ingestion.document_metadata.extract_document_metadata", replace_during_llm
    )
    assert not await service.run(
        document_id, reference, expected_generation_id=generation, attempt_id=attempt
    )
    async with session_factory() as session:
        metadata = await session.get(DocumentSearchMetadata, document_id)
        assert metadata is None or metadata.extracted_title is None


async def test_ocr_invalidation_restores_filename_and_removes_old_concepts(
    session_factory, app_factory, service, provider
):
    document_id = await app_factory.create_ocr_ready_document(
        original_filename="1234.pdf"
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        document.title_origin = "filename"
        generation = document.pipeline_generation_id
        await session.commit()
    reference = emergency_extraction_reference()
    attempt = await service.admit(
        document_id, reference, expected_generation_id=generation
    )
    await service.run(
        document_id, reference, expected_generation_id=generation, attempt_id=attempt
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        artifact.ocr_revision += 1
        await invalidate_document_metadata(session, document)
        await session.commit()
        metadata = await session.get(DocumentSearchMetadata, document_id)
        assert metadata.key_terms == []
        assert metadata.concepts == []
        assert metadata.extracted_title is None
        assert document.title == "1234.pdf"


@pytest.mark.parametrize(
    "metadata_fails,statements_fail", [(False, False), (True, False), (False, True)]
)
async def test_ocr_dispatches_siblings_independently(
    session_factory, app_factory, monkeypatch, metadata_fails, statements_fail
):
    from app.document_pipeline.flow import DocumentPipelineFlow, PipelinePhase
    from app.document_pipeline.tasks import build_celery_document_pipeline_publisher
    from app.observability.contracts import CorrelationSnapshot
    import app.document_pipeline.tasks as tasks

    calls = []

    def metadata_publish(**kwargs):
        calls.append(("metadata", kwargs))
        if metadata_fails:
            raise ConnectionError("metadata broker rejected")

    def statement_publish(**kwargs):
        calls.append(("statements", kwargs))
        if statements_fail:
            raise ConnectionError("statement broker rejected")

    monkeypatch.setattr(
        tasks.process_document_metadata_task, "apply_async", metadata_publish
    )
    monkeypatch.setattr(
        tasks.process_document_statements_task, "apply_async", statement_publish
    )
    document_id = await app_factory.create_ocr_ready_document()
    async with session_factory() as session:
        generation = (await session.get(Document, document_id)).pipeline_generation_id
    reference = emergency_extraction_reference().to_task_arg()
    publisher = build_celery_document_pipeline_publisher(
        session_factory, Settings(_env_file=None)
    )
    flow = DocumentPipelineFlow(session_factory, publisher, None)
    if statements_fail:
        with pytest.raises(ConnectionError):
            await flow.continue_after(
                PipelinePhase.OCR,
                document_id=document_id,
                expected_generation_id=generation,
                extraction_config_reference=reference,
                correlation=CorrelationSnapshot(),
            )
    else:
        await flow.continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            expected_generation_id=generation,
            extraction_config_reference=reference,
            correlation=CorrelationSnapshot(),
        )
    assert [kind for kind, _ in calls] == ["metadata", "statements"]
    assert calls[0][1]["args"][:2] == [document_id, reference]
    assert calls[1][1]["args"] == [document_id, reference]
    async with session_factory() as session:
        metadata = await session.get(DocumentSearchMetadata, document_id)
        assert metadata.status == ("failed" if metadata_fails else "pending")
        document = await session.get(Document, document_id)
        assert document.status == (
            DocumentStatus.statement_failed
            if statements_fail
            else DocumentStatus.statements_pending
        )


@pytest.mark.parametrize("replace_ocr", [False, True])
async def test_regeneration_empty_title_or_source_replacement_clears_old_title(
    session_factory,
    app_factory,
    service,
    provider,
    monkeypatch,
    replace_ocr,
):
    document_id = await app_factory.create_ocr_ready_document(
        original_filename="1234.pdf"
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        document.title_origin = "filename"
        generation = document.pipeline_generation_id
        await session.commit()
    reference = emergency_extraction_reference()
    first_attempt = await service.admit(
        document_id, reference, expected_generation_id=generation
    )
    await service.run(
        document_id,
        reference,
        expected_generation_id=generation,
        attempt_id=first_attempt,
    )
    attempt = await service.admit(
        document_id, reference, expected_generation_id=generation, regenerate=True
    )

    async def empty_result(*args, **kwargs):
        if replace_ocr:
            async with session_factory() as session:
                document = await session.get(Document, document_id)
                artifact = await session.get(DocumentArtifact, document_id)
                artifact.ocr_revision += 1
                await invalidate_document_metadata(session, document)
                await session.commit()
        return DocumentMetadataOutput(title=None, key_terms=[], concepts=[])

    monkeypatch.setattr(
        "app.ingestion.document_metadata.extract_document_metadata", empty_result
    )
    assert (
        await service.run(
            document_id,
            reference,
            expected_generation_id=generation,
            attempt_id=attempt,
        )
        is not replace_ocr
    )
    async with session_factory() as session:
        assert (await session.get(Document, document_id)).title == "1234.pdf"
        metadata = await session.get(DocumentSearchMetadata, document_id)
        assert metadata.extracted_title is None
        assert metadata.concepts == []
