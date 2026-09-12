from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.document_pipeline.task_names import (
    DOCUMENT_STATEMENTS_TASK_NAME,
    DOCUMENT_METADATA_TASK_NAME,
)
from tests.app.task_publication import patch_task_publication

from app.core.config import Settings
from app.document_pipeline.metadata_startup import retry_document_metadata_on_startup
from app.document_pipeline.composition import build_celery_document_pipeline_publisher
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
            concurrency=reference_arg.get("concurrency", 1),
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


async def test_startup_retries_only_old_current_attempts_and_fences_late_results(
    session_factory, app_factory, service, provider, captured_document_tasks, caplog
):
    started_at = datetime.now(UTC)
    reference = emergency_extraction_reference(chunk_limit=7777)
    records = {}
    for name, status in (
        ("failed", "failed"),
        ("running", "running"),
        ("pending", "pending"),
        ("succeeded", "succeeded"),
        ("new_work", "running"),
        ("old_source", "failed"),
        ("missing_config", "failed"),
    ):
        document_id = await app_factory.create_ocr_ready_document()
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            document.title_origin = "filename"
            generation = document.pipeline_generation_id
            await session.commit()
        attempt = await service.admit(
            document_id, reference, expected_generation_id=generation
        )
        async with session_factory() as session:
            metadata = await session.get(DocumentSearchMetadata, document_id)
            metadata.status = status
            metadata.updated_at = started_at - timedelta(hours=1)
            # The startup pass must bypass yesterday's ownership even before
            # its five-hour deadline, without disturbing work from this boot.
            if name == "new_work":
                metadata.updated_at = started_at + timedelta(seconds=1)
            if name == "old_source":
                metadata.source_revision -= 1
            if name == "missing_config":
                metadata.provenance = {}
            await session.commit()
        records[name] = (document_id, generation, attempt)
    await app_factory.create_ocr_ready_document()  # No automatic corpus backfill.
    publisher = build_celery_document_pipeline_publisher(
        session_factory, service.settings
    )
    await retry_document_metadata_on_startup(
        session_factory, publisher=publisher, started_at=started_at
    )
    calls = captured_document_tasks.metadata_calls
    assert {call.document_id for call in calls} == {
        str(records[name][0]) for name in ("failed", "running", "pending")
    }
    assert all(
        call.extraction_config_reference == reference.to_task_arg() for call in calls
    )
    assert "DocumentMetadataRetryNotAllowedError" in caplog.text
    assert provider == []
    document_id, generation, old_attempt = records["running"]
    assert not await service.run(
        document_id,
        reference,
        expected_generation_id=generation,
        attempt_id=old_attempt,
    )
    async with session_factory() as session:
        metadata = await session.get(DocumentSearchMetadata, document_id)
        new_attempt = metadata.attempt_id
        assert new_attempt != old_attempt
        assert metadata.status == "pending"
    assert await service.run(
        document_id,
        reference,
        expected_generation_id=generation,
        attempt_id=new_attempt,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document.title == "Yoneda Lemma"
        assert document.status == DocumentStatus.ocr_ready
    assert len(provider) == 1
    # Repeated dispatch for the same startup cannot retry its own new attempts.
    await retry_document_metadata_on_startup(
        session_factory, publisher=publisher, started_at=started_at
    )
    assert len(calls) == 3
    assert captured_document_tasks.ocr_calls == []
    assert captured_document_tasks.statement_calls == []
    assert captured_document_tasks.rag_calls == []


async def test_startup_retry_is_bounded_and_isolates_broker_failure(
    session_factory, app_factory, service, captured_document_tasks, monkeypatch
):
    from celery.exceptions import OperationalError
    import app.document_pipeline.metadata_startup as startup
    from app.task_queue import get_task_queue_app

    started_at = datetime.now(UTC)
    reference = emergency_extraction_reference()
    ids = []
    for index in range(3):
        document_id = await app_factory.create_ocr_ready_document()
        ids.append(document_id)
        async with session_factory() as session:
            generation = (
                await session.get(Document, document_id)
            ).pipeline_generation_id
        await service.admit(document_id, reference, expected_generation_id=generation)
        async with session_factory() as session:
            metadata = await session.get(DocumentSearchMetadata, document_id)
            metadata.status = "failed"
            metadata.updated_at = (
                started_at - timedelta(hours=1) + timedelta(seconds=index)
            )
            await session.commit()
    monkeypatch.setattr(startup, "METADATA_STARTUP_RETRY_LIMIT", 2)
    enqueue = get_task_queue_app(service.settings).send_task

    def publish(**kwargs):
        if str(kwargs["args"][0]) == str(ids[0]):
            raise OperationalError("broker unavailable")
        return enqueue(DOCUMENT_METADATA_TASK_NAME, **kwargs)

    patch_task_publication(monkeypatch, DOCUMENT_METADATA_TASK_NAME, publish)
    await retry_document_metadata_on_startup(
        session_factory,
        publisher=build_celery_document_pipeline_publisher(
            session_factory, service.settings
        ),
        started_at=started_at,
    )
    assert [call.document_id for call in captured_document_tasks.metadata_calls] == [
        str(ids[1])
    ]
    async with session_factory() as session:
        failed = await session.get(DocumentSearchMetadata, ids[0])
        assert failed.status == "failed"
        assert failed.error == "enqueue_failed"
        assert failed.updated_at >= started_at
        untouched = await session.get(DocumentSearchMetadata, ids[2])
        assert untouched.updated_at < started_at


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
        assert metadata.provenance["first_chunk_start"] == 0
        assert metadata.provenance["first_chunk_end"] > 0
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
    from app.document_pipeline.composition import (
        build_celery_document_pipeline_publisher,
    )
    from app.observability.contracts import CorrelationSnapshot

    calls = []

    def metadata_publish(**kwargs):
        calls.append(("metadata", kwargs))
        if metadata_fails:
            raise ConnectionError("metadata broker rejected")

    def statement_publish(**kwargs):
        calls.append(("statements", kwargs))
        if statements_fail:
            raise ConnectionError("statement broker rejected")

    patch_task_publication(monkeypatch, DOCUMENT_METADATA_TASK_NAME, metadata_publish)
    patch_task_publication(
        monkeypatch, DOCUMENT_STATEMENTS_TASK_NAME, statement_publish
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
