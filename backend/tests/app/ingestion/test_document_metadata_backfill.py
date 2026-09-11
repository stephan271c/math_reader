from __future__ import annotations

from datetime import UTC, datetime
import json
from unittest.mock import AsyncMock

from celery.exceptions import OperationalError

from app.document_pipeline.tasks import build_celery_document_pipeline_publisher
from app.documents.models import Document, DocumentArtifact, DocumentSearchMetadata
from app.ingestion.schemas import AdmittedExtractionPipelineConfig
import scripts.maintenance.backfill_document_metadata as backfill_module
from scripts.maintenance.backfill_document_metadata import backfill_document_metadata
from tests.app.extraction_reference_fixtures import emergency_extraction_reference

REFERENCE = emergency_extraction_reference(chunk_limit=7777).to_task_arg()


async def test_backfill_is_bounded_dry_run_and_skips_missing_config_and_current_results(
    app,
    app_factory,
    session_factory,
    captured_document_tasks,
) -> None:
    ids = [await app_factory.create_ocr_ready_document() for _ in range(4)]
    async with session_factory() as session:
        for document_id in ids[:3]:
            document = await session.get(Document, document_id)
            document.statement_extraction_config_reference_json = REFERENCE
        artifact = await session.get(DocumentArtifact, ids[2])
        document = await session.get(Document, ids[2])
        session.add(
            DocumentSearchMetadata(
                document_id=ids[2],
                source_revision=artifact.ocr_revision,
                source_generation_id=document.pipeline_generation_id,
                status="succeeded",
                extracted_title="Current title",
                key_terms=[],
                concepts=[],
                provenance={"extraction_config_reference": REFERENCE},
                updated_at=datetime.now(UTC),
            )
        )
        await session.commit()
    options = dict(
        settings=app.state.settings,
        publisher=build_celery_document_pipeline_publisher(
            session_factory, app.state.settings
        ),
    )
    dry = await backfill_document_metadata(session_factory, limit=1, **options)
    assert dry.eligible == 1
    assert dry.next_after is not None
    assert dry.queued == 0
    assert captured_document_tasks.metadata_calls == []
    queued = await backfill_document_metadata(session_factory, enqueue=True, **options)
    assert (queued.eligible, queued.queued, queued.skipped, queued.failed) == (
        3,
        2,
        1,
        0,
    )
    assert queued.reasons == {"missing_usable_captured_config": 1}
    assert json.loads(json.dumps(vars(queued)))["reasons"] == {
        "missing_usable_captured_config": 1
    }
    repeated = await backfill_document_metadata(
        session_factory, enqueue=True, **options
    )
    assert repeated.queued == 0
    assert repeated.skipped == 3
    assert len(captured_document_tasks.metadata_calls) == 2
    assert all(
        call.document_id != str(ids[2])
        for call in captured_document_tasks.metadata_calls
    )
    assert captured_document_tasks.ocr_calls == []
    assert captured_document_tasks.statement_calls == []
    assert captured_document_tasks.rag_calls == []


async def test_backfill_explicit_config_admission_and_broker_failure_report(
    app,
    app_factory,
    session_factory,
    captured_document_tasks,
    monkeypatch,
) -> None:
    await app_factory.create_ocr_ready_document()
    admitted = AdmittedExtractionPipelineConfig(
        provider_slug="openrouter",
        remote_model_id="configured-model",
        api_protocol="responses",
        reasoning_control_kind="effort",
        reasoning_effort="low",
        chunk_limit=4321,
        concurrency=1,
    )
    resolve = AsyncMock(return_value=admitted)
    monkeypatch.setattr(backfill_module, "resolve_request_extraction_config", resolve)
    options = dict(
        settings=app.state.settings,
        publisher=build_celery_document_pipeline_publisher(
            session_factory, app.state.settings
        ),
        enqueue=True,
    )
    missing = await backfill_document_metadata(session_factory, **options)
    assert missing.reasons == {"missing_usable_captured_config": 1}
    resolve.assert_not_awaited()
    captured_document_tasks.metadata_failure = OperationalError("broker down")
    failed = await backfill_document_metadata(
        session_factory,
        admit_current_config=True,
        chunk_limit=4321,
        **options,
    )
    assert (failed.eligible, failed.failed, failed.queued) == (1, 1, 0)
    assert failed.reasons == {"DocumentPipelineDispatchError": 1}
    assert resolve.call_args.args[0].chunk_limit == 4321
    captured_document_tasks.metadata_failure = None
    resolve.reset_mock()
    recovered = await backfill_document_metadata(session_factory, **options)
    assert recovered.queued == 1
    resolve.assert_not_awaited()
    assert captured_document_tasks.metadata_calls[0].extraction_config_reference == {
        "provider_slug": "openrouter",
        "remote_model_id": "configured-model",
        "api_protocol": "responses",
        "reasoning_control_kind": "effort",
        "reasoning_effort": "low",
        "chunk_limit": 4321,
        "concurrency": 1,
    }
