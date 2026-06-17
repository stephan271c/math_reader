from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from app.document_pipeline.flow import (
    DOCUMENT_PIPELINE_TRANSITIONS,
    DocumentPipelineFlow,
    PipelinePhase,
    PipelineTransition,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome


def test_document_pipeline_transitions_define_task_chain() -> None:
    assert [
        (
            transition.source,
            transition.target,
            transition.enqueue_failure_status,
        )
        for transition in DOCUMENT_PIPELINE_TRANSITIONS
    ] == [
        (
            PipelinePhase.OCR,
            PipelinePhase.STATEMENT_EXTRACTION,
            DocumentStatus.statement_failed,
        ),
        (
            PipelinePhase.STATEMENT_EXTRACTION,
            PipelinePhase.RAG,
            DocumentStatus.indexing_failed,
        ),
    ]


async def test_continue_after_ocr_with_config_enqueues_statement_phase(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        captured.update(
            {
                "phase": phase,
                "document_id": document_id,
                "extraction_config_reference": extraction_config_reference,
                "parent_request_id": parent_request_id,
            }
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fake_enqueue_pipeline_phase,
    )

    document_id = uuid4()
    reference = ExtractionConfigReference.environment().to_task_arg()
    outcome = await DocumentPipelineFlow(session_factory).continue_after(
        PipelinePhase.OCR,
        document_id=str(document_id),
        extraction_config_reference=reference,
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert captured == {
        "phase": PipelinePhase.STATEMENT_EXTRACTION,
        "document_id": document_id,
        "extraction_config_reference": reference,
        "parent_request_id": "req_parent",
    }


async def test_continue_after_ocr_without_config_is_terminal_for_that_document(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        captured["phase"] = phase

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fake_enqueue_pipeline_phase,
    )

    outcome = await DocumentPipelineFlow(session_factory).continue_after(
        PipelinePhase.OCR,
        document_id=uuid4(),
        extraction_config_reference=None,
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert captured == {}


async def test_continue_after_statement_success_enqueues_rag_phase(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        captured.update(
            {
                "phase": phase,
                "document_id": document_id,
                "extraction_config_reference": extraction_config_reference,
                "parent_request_id": parent_request_id,
            }
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fake_enqueue_pipeline_phase,
    )

    document_id = uuid4()
    outcome = await DocumentPipelineFlow(session_factory).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=str(document_id),
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert captured == {
        "phase": PipelinePhase.RAG,
        "document_id": document_id,
        "extraction_config_reference": None,
        "parent_request_id": "req_parent",
    }


async def test_continue_after_rag_is_terminal(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        captured["phase"] = phase

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fake_enqueue_pipeline_phase,
    )

    outcome = await DocumentPipelineFlow(session_factory).continue_after(
        PipelinePhase.RAG,
        document_id=uuid4(),
        correlation=CorrelationSnapshot(),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert captured == {}


async def test_continue_after_ocr_enqueue_failure_marks_transition_failure_status(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()

    async def fail_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fail_enqueue_pipeline_phase,
    )

    with pytest.raises(ConnectionError, match="Redis is unavailable."):
        await DocumentPipelineFlow(session_factory).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            extraction_config_reference=(
                ExtractionConfigReference.environment().to_task_arg()
            ),
            correlation=CorrelationSnapshot(),
        )

    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.statement_failed,
    )


async def test_continue_after_statement_enqueue_failure_marks_transition_failure_status(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()

    async def fail_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fail_enqueue_pipeline_phase,
    )

    with pytest.raises(ConnectionError, match="Redis is unavailable."):
        await DocumentPipelineFlow(session_factory).continue_after(
            PipelinePhase.STATEMENT_EXTRACTION,
            document_id=document_id,
            correlation=CorrelationSnapshot(),
        )

    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.indexing_failed,
    )


async def test_continue_after_enqueue_failure_skips_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    async def fail_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fail_enqueue_pipeline_phase,
    )

    outcome = await DocumentPipelineFlow(session_factory).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=uuid4(),
        correlation=CorrelationSnapshot(),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED


async def test_multiple_eligible_transitions_are_configuration_error(
    session_factory,
    monkeypatch,
) -> None:
    duplicate_transition = PipelineTransition(
        source=PipelinePhase.RAG,
        target=PipelinePhase.RAG,
        condition=lambda context: True,
        enqueue_failure_status=DocumentStatus.indexing_failed,
    )
    monkeypatch.setattr(
        "app.document_pipeline.flow.DOCUMENT_PIPELINE_TRANSITIONS",
        (duplicate_transition, duplicate_transition),
    )

    with pytest.raises(RuntimeError, match="multiple eligible outgoing transitions"):
        await DocumentPipelineFlow(session_factory).continue_after(
            PipelinePhase.RAG,
            document_id=uuid4(),
            correlation=CorrelationSnapshot(),
        )


async def _assert_document_status(
    session_factory,
    *,
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == status
