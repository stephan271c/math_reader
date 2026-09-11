from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from redis.asyncio import Redis
from sqlalchemy import select

from app.core.config import get_settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.enums import (
    DocumentStatus,
    StatementExtractionProtocolProvenance,
)
from app.documents.models import (
    Document,
    DocumentStatementExtractionCheckpoint,
)
from app.ingestion.statements import StatementExtractionService
from app.llm_request_admission import RedisRequestAdmission
from app.projects.routes import _processing_status
from app.statement_index.models import DocumentStatement
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig,
)
import doc_processing.extraction.statement_pipeline as statement_pipeline
from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.llm_io.request_scheduling import RequestSchedulingStatus
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document
from tests.ocr_fixtures import canonical_ocr_payload


async def _seed_ocr_ready_document(session_factory, document_id) -> UUID:
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks=canonical_ocr_payload("Statement text.", index=1),
        alignment_ready=True,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        await session.commit()
        return document.pipeline_generation_id


def _empty_pipeline_result() -> StatementPipelineResult:
    return StatementPipelineResult.from_pipeline_data(
        chunking={"chunk_count": 1},
        extraction={"processed": 1},
        enrichment={},
        resolved_statements={"statements": [], "summary": {}},
        reconciliation_summary=ReconciliationObservabilitySummary(
            policy_version=RECONCILIATION_POLICY_VERSION,
        ),
    )


async def test_statement_progress_persistence_failure_is_best_effort(
    session_factory,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = uuid4()
    generation_id = await _seed_ocr_ready_document(session_factory, document_id)

    async def fail_update_processing_progress(
        self, *, document_id, progress, expected_generation_id
    ):
        del expected_generation_id
        raise RuntimeError("progress-persistence-secret")

    async def fake_acompletion(**kwargs):
        class _Completion:
            def model_dump(self) -> dict:
                return {
                    "id": "completion-id",
                    "model": "test-model",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "[]"},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }

        return _Completion()

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "update_processing_progress",
        fail_update_processing_progress,
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    caplog.set_level(logging.WARNING, logger="app.ingestion.statements")

    statement_count = await StatementExtractionService(
        session_factory,
        settings=get_settings(),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=generation_id,
        config=StatementPipelineConfig(
            extraction=ExtractionConfig(
                api_key="test-key",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            )
        ),
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert statement_count == 0
        assert document.status == DocumentStatus.chunks_pending
        assert document.processing_progress_json is None
        assert document.statement_extraction_protocol == (
            StatementExtractionProtocolProvenance.chat_completions
        )
        statements = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        assert statements == []
        cached_parts = (
            await session.scalars(
                select(DocumentStatementExtractionCheckpoint).where(
                    DocumentStatementExtractionCheckpoint.document_id == document_id
                )
            )
        ).all()
        assert cached_parts == []
    progress_warnings = [
        record
        for record in caplog.records
        if record.message
        == "Failed to persist statement extraction progress milestone."
    ]
    assert progress_warnings
    assert all(record.exc_info is None for record in progress_warnings)
    assert "progress-persistence-secret" not in caplog.text


async def test_statement_resume_after_paid_parts_recreates_only_cheap_tail(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    generation_id = await _seed_ocr_ready_document(session_factory, document_id)
    provider_calls = 0

    async def fake_acompletion(**kwargs):
        nonlocal provider_calls
        del kwargs
        provider_calls += 1

        class _Completion:
            def model_dump(self) -> dict:
                return {
                    "id": "completion-id",
                    "model": "test-model",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "[]"},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    original_structural = statement_pipeline.run_structural_reconciliation_stage

    def fail_after_paid_parts(*_args, **_kwargs):
        raise RuntimeError("cheap tail failed")

    monkeypatch.setattr(
        statement_pipeline,
        "run_structural_reconciliation_stage",
        fail_after_paid_parts,
    )
    config = StatementPipelineConfig(
        extraction=ExtractionConfig(
            api_key="test-key",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        )
    )

    with pytest.raises(RuntimeError, match="cheap tail failed"):
        await StatementExtractionService(
            session_factory,
            settings=get_settings(),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=generation_id,
            config=config,
        )

    assert provider_calls == 1
    async with session_factory() as session:
        parts = list(
            await session.scalars(
                select(DocumentStatementExtractionCheckpoint).where(
                    DocumentStatementExtractionCheckpoint.document_id == document_id
                )
            )
        )
    assert len(parts) == 1

    monkeypatch.setattr(
        statement_pipeline,
        "run_structural_reconciliation_stage",
        original_structural,
    )
    statement_count = await StatementExtractionService(
        session_factory,
        settings=get_settings(),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=generation_id,
        config=config,
    )

    assert statement_count == 0
    assert provider_calls == 1
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending


async def test_statement_progress_construction_error_is_not_best_effort(
    session_factory,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = uuid4()
    generation_id = await _seed_ocr_ready_document(session_factory, document_id)
    sentinel = RuntimeError("progress construction failed")

    def fail_progress_construction(*, completed, total):
        del completed, total
        raise sentinel

    async def fake_run_statement_pipeline_async(**kwargs):
        await kwargs["progress_callback"](0, 1)
        return _empty_pipeline_result()

    monkeypatch.setattr(
        "app.ingestion.statements.statement_extraction_progress",
        fail_progress_construction,
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )
    caplog.set_level(logging.WARNING, logger="app.ingestion.statements")

    with pytest.raises(RuntimeError) as exc_info:
        await StatementExtractionService(
            session_factory,
            settings=get_settings(),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=generation_id,
            config=StatementPipelineConfig(),
        )

    assert exc_info.value is sentinel
    assert not any(
        record.message == "Failed to persist statement extraction progress milestone."
        for record in caplog.records
    )


async def test_statement_progress_deleted_document_raises_typed_error(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    generation_id = await _seed_ocr_ready_document(session_factory, document_id)

    async def fake_run_statement_pipeline_async(**kwargs):
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            await session.delete(document)
            await session.commit()
        await kwargs["progress_callback"](0, 1)
        return _empty_pipeline_result()

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    with pytest.raises(DocumentPipelineDocumentMissing):
        await StatementExtractionService(
            session_factory,
            settings=get_settings(),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=generation_id,
            config=StatementPipelineConfig(),
        )


async def test_provider_recovery_preserves_progress_and_clears_on_completion(
    session_factory, monkeypatch, tmp_path
) -> None:
    document_id = uuid4()
    generation_id = await _seed_ocr_ready_document(session_factory, document_id)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        document.statement_extraction_task_id = "recovery-test"
        document.statement_extraction_lease_expires_at = datetime.now(UTC) + timedelta(
            minutes=5
        )
        await session.commit()

    async def read_status():
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            return _processing_status(document)

    async def pipeline(**kwargs):
        progress = kwargs["progress_callback"]
        scheduler = kwargs["request_scheduler"]
        assert scheduler is not None
        await progress(11, 16)
        await scheduler.on_status(RequestSchedulingStatus("throttled", 1, 7, 60))
        status = await read_status()
        assert (status.completed, status.total, status.failure) == (11, 16, None)
        assert status.provider_recovery.model_dump() == {
            "mode": "throttled",
            "concurrency": 1,
            "limit": 7,
            "retry_after_seconds": 60,
        }
        await progress(14, 16)
        assert (await read_status()).provider_recovery.mode == "throttled"
        await scheduler.on_status(RequestSchedulingStatus("recovering", 2, 7))
        status = await read_status()
        assert status.completed == 14
        assert status.provider_recovery.concurrency == 2
        await scheduler.on_status(RequestSchedulingStatus("normal", 7, 7))
        assert "provider_recovery" not in (await read_status()).model_dump()
        await scheduler.on_status(RequestSchedulingStatus("throttled", 1, 7, 10))
        await progress(16, 16)
        assert "provider_recovery" not in (await read_status()).model_dump()
        return _empty_pipeline_result()

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async", pipeline
    )
    # This test exercises persistence callbacks; provider admission is not invoked.
    async with Redis(unix_socket_path=str(tmp_path / "unused.sock")) as redis:
        await StatementExtractionService(
            session_factory, settings=get_settings()
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=generation_id,
            expected_task_id="recovery-test",
            config=StatementPipelineConfig(),
            request_admission=RedisRequestAdmission(
                redis,
                provider="zai",
                base_url="https://provider.example/v1",
                api_key="test-key",
                model="glm-test",
                concurrency=7,
                delay_seconds=0,
                request_timeout_seconds=60,
            ),
        )
