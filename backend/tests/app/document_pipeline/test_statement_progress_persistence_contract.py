from __future__ import annotations

import logging
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.core.config import get_settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentArtifact,
    DocumentStatementExtractionPart,
)
from app.ingestion.statements import StatementExtractionService
from app.statement_index.models import DocumentStatement
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig,
)
import doc_processing.extraction.statement_pipeline as statement_pipeline
from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_payload


async def _seed_ocr_ready_document(session_factory, document_id) -> UUID:
    source_pdf = default_ocr_source_pdf()
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=DocumentStatus.statements_pending,
        )
        session.add(document)
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown="# Doc\n\nStatement text.",
            ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
        )
        pdf_line_index = build_pdf_line_index(source_pdf)
        artifact.pdf_line_index_json = pdf_line_index.to_payload()
        artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
        session.add(artifact)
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
                            "message": {"content": '{"response": []}'},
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
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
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
                delay_after_request=0,
            )
        ),
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert statement_count == 0
        assert document.status == DocumentStatus.chunks_pending
        assert document.processing_progress_json is None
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
                select(DocumentStatementExtractionPart).where(
                    DocumentStatementExtractionPart.document_id == document_id
                )
            )
        ).all()
        assert len(cached_parts) == 1
        assert cached_parts[0].payload_json["response"] == []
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
                            "message": {"content": '{"response": []}'},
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
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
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
            delay_after_request=0,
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
                select(DocumentStatementExtractionPart).where(
                    DocumentStatementExtractionPart.document_id == document_id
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
