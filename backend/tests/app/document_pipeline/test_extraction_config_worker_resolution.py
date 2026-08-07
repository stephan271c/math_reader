from __future__ import annotations

from contextlib import asynccontextmanager
import json
from uuid import UUID

import pytest
from sqlalchemy import select

from app.document_pipeline.state import (
    DocumentPipelineStateService,
    statement_extraction_progress,
)
import app.document_pipeline.tasks as pipeline_tasks
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.tasks import process_document_statements
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentArtifact,
    DocumentStatementExtractionPart,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.normalization import ExtractionOutputContractError
from tests.ocr_fixtures import canonical_ocr_payload


async def _generation(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        generation_id = await session.scalar(
            select(Document.pipeline_generation_id).where(Document.id == document_id)
        )
    assert generation_id is not None
    return generation_id


async def test_run_document_statements_task_uses_task_scoped_session_factory(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    captured: dict[str, object] = {"entries": 0, "exits": 0}

    @asynccontextmanager
    async def fake_context():
        captured["entries"] += 1
        try:
            yield session_factory
        finally:
            captured["exits"] += 1

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings) -> None:
            assert settings is pipeline_tasks.settings
            captured["service_factory"] = session_factory_arg
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            correlation=None,
        ):
            captured["document_id"] = document_id
            captured["pipeline_generation_id"] = expected_generation_id
            captured["config_model"] = config.extraction.model
            captured["service_correlation"] = correlation
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
                captured["task_id_when_service_called"] = (
                    document.statement_extraction_task_id
                )
                captured["lease_active_when_service_called"] = (
                    document.statement_extraction_active
                )
            return {"resolved_statements": {"statements": [], "summary": {}}}

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context", fake_context
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )

    class _FakeFlow:
        def __init__(
            self,
            session_factory_arg,
            statement_publisher,
            prepared_rag_dispatcher,
        ) -> None:
            del statement_publisher, prepared_rag_dispatcher
            captured["flow_session_factory"] = session_factory_arg

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            extraction_config_reference=None,
            expected_generation_id=None,
            correlation,
        ) -> PipelineTaskOutcome:
            captured["flow_phase"] = phase
            captured["flow_document_id"] = document_id
            captured["flow_pipeline_generation_id"] = expected_generation_id
            captured["flow_extraction_config_reference"] = extraction_config_reference
            captured["flow_correlation"] = correlation
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)

    extraction_config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None

    outcome = await pipeline_tasks._run_document_statements_task(
        document_id,
        app_factory.database_extraction_config_reference(extraction_config_id),
        expected_generation_id=document.pipeline_generation_id,
        correlation=CorrelationSnapshot(
            document_id=document_id,
            celery_task_id="statement-task-1",
            pipeline_phase="statement_extraction",
            parent_request_id="req_parent",
        ),
    )

    assert captured["entries"] == 1
    assert captured["exits"] == 1
    assert captured["service_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["config_model"] == "openrouter/owl-alpha"
    assert captured["service_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        celery_task_id="statement-task-1",
        pipeline_phase="statement_extraction",
        parent_request_id="req_parent",
    )
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["task_id_when_service_called"] == "statement-task-1"
    assert captured["lease_active_when_service_called"] is True
    assert captured["flow_session_factory"] is session_factory
    assert captured["flow_phase"] == PipelinePhase.STATEMENT_EXTRACTION
    assert captured["flow_document_id"] == document_id
    assert captured["flow_extraction_config_reference"] is None
    assert captured["flow_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        celery_task_id="statement-task-1",
        pipeline_phase="statement_extraction",
        parent_request_id="req_parent",
    )
    assert outcome == PipelineTaskOutcome.COMPLETED

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statements_pending
        assert document.statement_extraction_task_id is None
        assert document.statement_extraction_lease_expires_at is None


async def test_process_document_statements_task_delegates_config_and_continues_flow(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    captured: dict[str, object] = {}

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings) -> None:
            assert settings is pipeline_tasks.settings
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            correlation=None,
        ):
            captured["document_id"] = document_id
            captured["pipeline_generation_id"] = expected_generation_id
            captured["chunk_limit"] = config.extraction_chunk_limit
            captured["api_key"] = config.extraction.api_key
            captured["model"] = config.extraction.model
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_status(
                    document_id,
                    DocumentStatus.chunks_pending,
                    expected_generation_id=expected_generation_id,
                )
                await session.commit()
            return {"resolved_statements": {"statements": [], "summary": {}}}

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )

    class _FakeFlow:
        def __init__(
            self,
            session_factory_arg,
            statement_publisher,
            prepared_rag_dispatcher,
        ) -> None:
            del statement_publisher, prepared_rag_dispatcher
            captured["flow_session_factory"] = session_factory_arg

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            extraction_config_reference=None,
            expected_generation_id=None,
            correlation,
        ) -> PipelineTaskOutcome:
            captured["flow_phase"] = phase
            captured["flow_document_id"] = document_id
            captured["flow_pipeline_generation_id"] = expected_generation_id
            captured["flow_extraction_config_reference"] = extraction_config_reference
            captured["flow_correlation"] = correlation
            return PipelineTaskOutcome.SKIPPED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)

    extraction_config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    outcome = await process_document_statements(
        document_id,
        app_factory.database_extraction_config_reference(extraction_config_id),
        expected_generation_id=await _generation(session_factory, document_id),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert captured["document_id"] == document_id
    assert captured["chunk_limit"] == 10000
    assert captured["api_key"] == "frontend-key"
    assert captured["model"] == "openrouter/owl-alpha"
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["flow_session_factory"] is session_factory
    assert captured["flow_phase"] == PipelinePhase.STATEMENT_EXTRACTION
    assert captured["flow_document_id"] == document_id
    assert captured["flow_extraction_config_reference"] is None
    assert captured["flow_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        pipeline_phase="statement_extraction",
    )
    assert outcome == PipelineTaskOutcome.SKIPPED

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending


async def test_process_document_statements_task_does_not_enqueue_rag_when_extraction_fails(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    captured: dict[str, object] = {}

    class _FailingService:
        def __init__(self, session_factory_arg, *, settings) -> None:
            del session_factory_arg
            assert settings is pipeline_tasks.settings

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            correlation=None,
        ):
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FailingService
    )

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            captured["flow_called"] = True

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow",
        _UnexpectedFlow,
    )

    extraction_config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(
            document_id,
            app_factory.database_extraction_config_reference(extraction_config_id),
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )

    assert "flow_called" not in captured
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed


async def test_process_document_statements_task_preserves_failed_statement_progress(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()

    class _FailingService:
        def __init__(self, session_factory_arg, *, settings) -> None:
            assert settings is pipeline_tasks.settings
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            correlation=None,
        ):
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_processing_progress(
                    document_id=document_id,
                    progress=statement_extraction_progress(completed=5, total=15),
                    expected_generation_id=expected_generation_id,
                )
                await session.commit()
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FailingService
    )

    extraction_config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(
            document_id,
            app_factory.database_extraction_config_reference(extraction_config_id),
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed
        assert document.processing_progress_json == {
            "phase": "statement_extraction",
            "completed": 5,
            "total": 15,
            "unit": "parts",
            "message": None,
        }


async def test_output_retry_failure_is_resumable_with_fresh_missing_chunk_budget(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "Theorem 1. First statement.\n\nTheorem 2. Second statement."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )
    provider_calls = {"first": 0, "second": 0}
    flow_calls: list[tuple[PipelinePhase, UUID]] = []
    second_statement = {
        "type": "Theorem",
        "author_label": "2",
        "system_number": "2",
        "inferred": False,
        "statement": "Theorem 2. Second statement.",
        "proof": None,
        "equations": [],
        "references": [],
    }

    class _Completion:
        def __init__(self, content: str) -> None:
            self.content = content

        def model_dump(self) -> dict[str, object]:
            return {
                "model": "provider/test-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": self.content},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }

    async def fake_acompletion(**kwargs):
        source = kwargs["messages"][1]["content"]
        if "First" in source:
            provider_calls["first"] += 1
            return _Completion('{"response": []}')
        provider_calls["second"] += 1
        if provider_calls["second"] < 4:
            return _Completion("[")
        return _Completion(json.dumps({"response": [second_statement]}))

    class _Flow:
        async def continue_after(
            self,
            phase,
            *,
            document_id,
            expected_generation_id,
            correlation,
            extraction_config_reference=None,
        ) -> PipelineTaskOutcome:
            del expected_generation_id, correlation, extraction_config_reference
            flow_calls.append((phase, document_id))
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
    )
    monkeypatch.setattr(
        pipeline_tasks,
        "_build_document_pipeline_flow",
        lambda *args, **kwargs: _Flow(),
    )
    task_settings = pipeline_tasks.settings.model_copy(
        update={
            "app_extraction_concurrency": 1,
            "app_extraction_delay_seconds": 0,
            "app_extraction_delay_after_request": 0,
        }
    )

    async def config_reference(api_key: str) -> dict[str, str]:
        config_id = await app_factory.request_extraction_config_record(
            document_id=document_id,
            api_key=api_key,
            model="provider/test-model",
            provider="openai",
            base_url="https://provider.example.test/v1",
            chunk_limit=30,
        )
        return app_factory.database_extraction_config_reference(config_id)

    generation_id = await _generation(session_factory, document_id)
    with pytest.raises(ExtractionOutputContractError):
        await process_document_statements(
            document_id,
            await config_reference("first-invocation-key"),
            expected_generation_id=generation_id,
            settings=task_settings,
            session_factory=session_factory,
        )

    assert provider_calls == {"first": 1, "second": 2}
    assert flow_calls == []
    async with session_factory() as session:
        failed_document = await session.get(Document, document_id)
        assert failed_document is not None
        assert failed_document.status == DocumentStatus.statement_failed
        assert failed_document.processing_progress_json == {
            "phase": "statement_extraction",
            "completed": 1,
            "total": 2,
            "unit": "parts",
            "message": None,
        }
        failed_parts = list(
            await session.scalars(
                select(DocumentStatementExtractionPart).where(
                    DocumentStatementExtractionPart.document_id == document_id
                )
            )
        )
        assert [part.chunk_id for part in failed_parts] == ["chunk_001"]
        assert (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all() == []
        assert (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all() == []

    outcome = await process_document_statements(
        document_id,
        await config_reference("resume-invocation-key"),
        expected_generation_id=generation_id,
        settings=task_settings,
        session_factory=session_factory,
    )

    assert outcome is PipelineTaskOutcome.COMPLETED
    assert provider_calls == {"first": 1, "second": 4}
    assert flow_calls == [(PipelinePhase.STATEMENT_EXTRACTION, document_id)]
    async with session_factory() as session:
        resumed_document = await session.get(Document, document_id)
        assert resumed_document is not None
        assert resumed_document.status == DocumentStatus.chunks_pending
        resumed_parts = list(
            await session.scalars(
                select(DocumentStatementExtractionPart)
                .where(DocumentStatementExtractionPart.document_id == document_id)
                .order_by(DocumentStatementExtractionPart.chunk_id)
            )
        )
        assert [part.chunk_id for part in resumed_parts] == [
            "chunk_001",
            "chunk_002",
        ]
        stored_statements = list(
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        )
        assert [statement.statement_text for statement in stored_statements] == [
            "Theorem 2. Second statement."
        ]


async def test_process_document_statements_task_marks_failed_on_config_resolution_failure(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    with pytest.raises(ValueError, match="requires an extraction config reference"):
        await process_document_statements(
            document_id,
            None,
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed


async def test_process_document_statements_task_marks_indexing_failed_when_flow_enqueue_fails(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1, "source": "old"}
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                statement_indices_json=[0],
            )
        )
        await session.commit()

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings) -> None:
            assert settings is pipeline_tasks.settings
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            correlation=None,
        ):
            payload = {"statements": [], "summary": {}}
            async with self.session_factory() as session:
                artifact = await session.get(DocumentArtifact, document_id)
                assert artifact is not None
                await DocumentPipelineStateService(session).store_statement_success(
                    document_id=document_id,
                    app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                        payload
                    ),
                    ocr_markdown="# Parsed OCR",
                    expected_ocr_revision=artifact.ocr_revision,
                    expected_generation_id=expected_generation_id,
                )
                await session.commit()
            return {"resolved_statements": payload}

    captured: dict[str, object] = {}

    async def fail_rag_publication(
        _publisher,
        document_id,
        *,
        run_token,
        parent_request_id,
        expected_generation_id,
    ) -> None:
        captured["flow_phase"] = PipelinePhase.RAG
        captured["flow_document_id"] = document_id
        captured["flow_parent_request_id"] = parent_request_id
        captured["flow_run_token"] = run_token
        captured["flow_pipeline_generation_id"] = expected_generation_id
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )
    monkeypatch.setattr(
        CeleryDocumentPipelinePublisher,
        "dispatch_rag",
        fail_rag_publication,
    )

    extraction_config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    try:
        await process_document_statements(
            document_id,
            app_factory.database_extraction_config_reference(extraction_config_id),
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )
    except ConnectionError as exc:
        assert str(exc) == "Redis is unavailable."
    else:
        raise AssertionError("Expected RAG enqueue failure to be re-raised.")

    assert captured["flow_phase"] == PipelinePhase.RAG
    assert captured["flow_document_id"] == document_id
    assert captured["flow_parent_request_id"] is None
    assert isinstance(captured["flow_run_token"], UUID)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexing_failed
        assert artifact.rag_manifest_json is None
        assert chunk is None
