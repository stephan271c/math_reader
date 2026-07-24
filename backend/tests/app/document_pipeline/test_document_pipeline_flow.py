from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from app.document_pipeline.flow import (
    DocumentPipelineFlow,
    PipelinePhase,
    PipelineTransition,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome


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
        session_factory,
    ) -> None:
        captured.update(
            {
                "phase": phase,
                "document_id": document_id,
                "extraction_config_reference": extraction_config_reference,
                "parent_request_id": parent_request_id,
                "session_factory": session_factory,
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
        "session_factory": session_factory,
    }


@pytest.mark.parametrize(
    ("phase", "extraction_config_reference"),
    [
        pytest.param(
            PipelinePhase.OCR,
            None,
            id="ocr without extraction config is terminal",
        ),
        pytest.param(
            PipelinePhase.RAG,
            None,
            id="rag has no outgoing transition",
        ),
    ],
)
async def test_continue_after_terminal_or_ineligible_phase_completes_without_enqueue(
    session_factory,
    monkeypatch,
    phase: PipelinePhase,
    extraction_config_reference,
) -> None:
    """Terminal flow behavior catches accidental extra downstream dispatch."""
    captured: dict[str, object] = {}

    async def fake_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
        session_factory,
    ) -> None:
        captured["phase"] = phase

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fake_enqueue_pipeline_phase,
    )

    outcome = await DocumentPipelineFlow(session_factory).continue_after(
        phase,
        document_id=uuid4(),
        extraction_config_reference=extraction_config_reference,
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
        session_factory,
    ) -> None:
        captured.update(
            {
                "phase": phase,
                "document_id": document_id,
                "extraction_config_reference": extraction_config_reference,
                "parent_request_id": parent_request_id,
                "session_factory": session_factory,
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
        "session_factory": session_factory,
    }


@pytest.mark.parametrize(
    (
        "source_phase",
        "document_factory_name",
        "extraction_config_reference",
        "expected_status",
    ),
    [
        pytest.param(
            PipelinePhase.OCR,
            "create_ocr_ready_document",
            ExtractionConfigReference.environment().to_task_arg(),
            DocumentStatus.statement_failed,
            id="ocr enqueue failure marks statement failed",
        ),
        pytest.param(
            PipelinePhase.STATEMENT_EXTRACTION,
            "create_statement_ready_document",
            None,
            DocumentStatus.indexing_failed,
            id="statement enqueue failure marks indexing failed",
        ),
    ],
)
async def test_continue_after_enqueue_failure_marks_transition_failure_status(
    session_factory,
    app_factory,
    monkeypatch,
    source_phase: PipelinePhase,
    document_factory_name: str,
    extraction_config_reference,
    expected_status: DocumentStatus,
) -> None:
    """Enqueue failures catch missing user-visible failure status transitions."""
    document_id = await getattr(app_factory, document_factory_name)()

    async def fail_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
        session_factory,
    ) -> None:
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fail_enqueue_pipeline_phase,
    )

    with pytest.raises(ConnectionError, match="Redis is unavailable."):
        await DocumentPipelineFlow(session_factory).continue_after(
            source_phase,
            document_id=document_id,
            extraction_config_reference=extraction_config_reference,
            correlation=CorrelationSnapshot(),
        )

    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=expected_status,
    )


async def test_continue_after_enqueue_failure_skips_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    """Deleted documents catch re-raising after failure status marking cannot run."""

    async def fail_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
        session_factory,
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
