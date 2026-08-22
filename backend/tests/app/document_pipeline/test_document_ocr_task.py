from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

import app.document_pipeline.tasks as document_pipeline_tasks
from app.core.config import PipelineDiagnosticDetail
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.publication import PIPELINE_GENERATION_ID_HEADER
from app.document_pipeline.state import DocumentPipelineStateService
from app.document_pipeline.tasks import process_document_ocr_task
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.glm import GlmOcrProvider
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProviderUnavailableError,
)
from app.ingestion.ocr_providers.mineru import (
    MineruProvider,
    UnavailableMineruProvider,
)
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruProcessState,
    UnavailableMineruRuntime,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.models import ObservabilityEvent
from app.observability.pipeline import PipelineTaskOutcome
from app.settings.application_preferences import (
    get_process_boot_ocr_preference,
    GlmOcrPreference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    ApplicationPreferencesRepository,
    resolve_process_application_preferences_path,
    serialize_ocr_boot_preference,
)
from tests.ocr_fixtures import canonical_ocr_payload
from tests.app.factories import partial_non_alignment_ocr_source_pdf
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent


def _patch_task_session_factory_context(monkeypatch, session_factory) -> None:
    @asynccontextmanager
    async def fake_context():
        yield session_factory

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context",
        fake_context,
    )
    monkeypatch.setattr(
        "app.observability.pipeline.task_session_factory_context",
        fake_context,
    )


def _run_process_document_ocr_task(
    document_id: UUID,
    extraction_config_reference: dict[str, str] | None,
    *,
    task_id: str = "ocr-test-task-id",
    pipeline_generation_id: UUID | None = None,
) -> None:
    process_document_ocr_task.push_request(
        id=task_id,
        retries=0,
        headers={PIPELINE_GENERATION_ID_HEADER: pipeline_generation_id or uuid4()},
    )
    try:
        process_document_ocr_task.run(document_id, extraction_config_reference)
    finally:
        process_document_ocr_task.pop_request()


def _pipeline_generation_id(session_factory, document_id: UUID) -> UUID:
    async def load() -> UUID:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            return document.pipeline_generation_id

    return asyncio.run(load())


@pytest.mark.parametrize(
    "extraction_config_reference",
    [
        pytest.param(
            ExtractionConfigReference.environment().to_task_arg(),
            id="ocr success continues with extraction config",
        ),
        pytest.param(None, id="ocr success continues without extraction config"),
    ],
)
def test_process_document_ocr_task_invokes_service_and_continues_flow(
    monkeypatch,
    extraction_config_reference: dict[str, str] | None,
) -> None:
    """OCR task success catches lost flow continuation or correlation metadata."""
    monkeypatch.setattr(
        document_pipeline_tasks,
        "settings",
        document_pipeline_tasks.settings.model_copy(
            update={"pipeline_diagnostic_detail": PipelineDiagnosticDetail.OFF}
        ),
    )
    captured: dict[str, object] = {}
    session_factory = object()
    _patch_task_session_factory_context(monkeypatch, session_factory)

    class _FakeService:
        def __init__(self, session_factory, *, settings, provider) -> None:
            captured["session_factory"] = session_factory
            captured["settings"] = settings
            captured["provider"] = provider

        async def process_document(
            self, document_id: UUID, *, expected_generation_id, correlation
        ) -> PipelineTaskOutcome:
            captured["document_id"] = document_id
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)

    class _FakeFlow:
        def __init__(
            self, session_factory_arg, settings_arg, rag_phase_dispatcher
        ) -> None:
            del rag_phase_dispatcher
            captured["flow_session_factory"] = session_factory_arg
            captured["flow_settings"] = settings_arg

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            expected_generation_id,
            extraction_config_reference,
            correlation,
        ) -> PipelineTaskOutcome:
            captured["flow_phase"] = phase
            captured["flow_document_id"] = document_id
            captured["flow_extraction_config_reference"] = extraction_config_reference
            captured["flow_correlation"] = correlation
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)

    document_id = uuid4()
    task_id = "ocr-service-flow-task-id"
    _run_process_document_ocr_task(
        document_id,
        extraction_config_reference,
        task_id=task_id,
    )

    expected_correlation = CorrelationSnapshot(
        document_id=document_id,
        pipeline_phase="ocr",
        celery_task_id=task_id,
    )
    assert captured["session_factory"] is session_factory
    assert captured["flow_session_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert isinstance(captured["provider"], GlmOcrProvider)
    assert captured["flow_phase"] == PipelinePhase.OCR
    assert captured["flow_document_id"] == document_id
    assert captured["flow_extraction_config_reference"] == extraction_config_reference
    assert captured["flow_correlation"] == expected_correlation


def test_existing_task_payload_uses_the_provider_selected_after_restart(
    monkeypatch,
) -> None:
    """Queued task arguments stay provider-neutral across a boot change."""

    monkeypatch.setattr(
        document_pipeline_tasks,
        "settings",
        document_pipeline_tasks.settings.model_copy(
            update={"pipeline_diagnostic_detail": PipelineDiagnosticDetail.OFF}
        ),
    )
    session_factory = object()
    _patch_task_session_factory_context(monkeypatch, session_factory)
    selected_providers: list[str] = []
    continued_references: list[dict[str, str] | None] = []

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings, provider) -> None:
            assert session_factory_arg is session_factory
            selected_providers.append(provider.identity.name)

        async def process_document(
            self, document_id: UUID, *, expected_generation_id, correlation
        ) -> PipelineTaskOutcome:
            return PipelineTaskOutcome.COMPLETED

    class _FakeFlow:
        def __init__(
            self,
            session_factory_arg,
            statement_publisher,
            prepared_rag_dispatcher,
        ) -> None:
            del statement_publisher, prepared_rag_dispatcher
            assert session_factory_arg is session_factory

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            expected_generation_id,
            extraction_config_reference,
            correlation,
        ) -> PipelineTaskOutcome:
            assert phase == PipelinePhase.OCR
            continued_references.append(extraction_config_reference)
            return PipelineTaskOutcome.COMPLETED

    class _ReadinessResolver:
        async def resolve(self, preference):
            if preference.provider == "glmocr":
                return None
            return AvailableMineruRuntime(
                executable="/opt/mineru/bin/mineru",
                version="2.7.1",
                discovery_source="configured",
            )

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)
    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)
    queued_reference = ExtractionConfigReference.environment().to_task_arg()
    preferences = (
        GlmOcrPreference(provider="glmocr"),
        MineruOcrPreference(
            provider="mineru",
            mineru_executable="/opt/mineru/bin/mineru",
        ),
    )
    repository = ApplicationPreferencesRepository(
        resolve_process_application_preferences_path()
    )

    try:
        for preference in preferences:
            repository.write_ocr(preference)
            monkeypatch.setenv(
                OCR_BOOT_PREFERENCE_ENV,
                serialize_ocr_boot_preference(repository.read_ocr()),
            )
            get_process_boot_ocr_preference.cache_clear()
            process_state = MineruProcessState()
            readiness = asyncio.run(
                _ReadinessResolver().resolve(get_process_boot_ocr_preference())
            )
            process_state.capture(readiness)
            monkeypatch.setattr(
                document_pipeline_tasks,
                "mineru_process_state",
                process_state,
            )
            _run_process_document_ocr_task(
                uuid4(),
                queued_reference,
                task_id=f"ocr-{preference.provider}-boot-task-id",
            )
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert "provider" not in queued_reference
    assert selected_providers == ["glmocr", "mineru"]
    assert continued_references == [queued_reference, queued_reference]


def test_process_document_ocr_task_does_not_enqueue_statements_on_failure(
    monkeypatch,
) -> None:
    """OCR service failures catch accidental downstream statement dispatch."""
    captured: dict[str, object] = {"flow_called": False}
    _patch_task_session_factory_context(monkeypatch, object())

    class _FailingService:
        def __init__(self, session_factory, *, settings, provider) -> None:
            pass

        async def process_document(
            self, document_id: UUID, *, expected_generation_id, correlation
        ) -> PipelineTaskOutcome:
            raise RuntimeError("ocr failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentOcrService", _FailingService
    )

    class _UnexpectedFlow:
        def __init__(
            self, session_factory_arg, settings_arg, rag_phase_dispatcher
        ) -> None:
            del settings_arg, rag_phase_dispatcher
            captured["flow_called"] = True

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow",
        _UnexpectedFlow,
    )

    with pytest.raises(RuntimeError, match="ocr failed"):
        _run_process_document_ocr_task(
            uuid4(),
            None,
            task_id="ocr-failing-service-task-id",
        )

    assert captured["flow_called"] is False


def test_unavailable_mineru_task_fails_inside_ocr_service_boundary(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        document_pipeline_tasks,
        "settings",
        document_pipeline_tasks.settings.model_copy(
            update={"diagnostic_event_persistence_enabled": True}
        ),
    )
    document_id = asyncio.run(app_factory.create_ocr_pending_document())
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    readiness = UnavailableMineruRuntime(
        reason="MinerU executable was not found on PATH.",
        discovery_source="path",
    )

    class _Resolver:
        async def resolve(self, selected_preference):
            assert selected_preference == preference
            return readiness

    async def unexpected_parse(self, source_pdf: bytes) -> OcrParseResult:
        del self, source_pdf
        pytest.fail("parse_pdf must be unreachable after failed MinerU readiness")

    class _UnexpectedFlow:
        def __init__(
            self, session_factory_arg, settings_arg, rag_phase_dispatcher
        ) -> None:
            del session_factory_arg, settings_arg, rag_phase_dispatcher
            pytest.fail("downstream flow must not run after failed MinerU readiness")

    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()
    process_state = MineruProcessState()
    readiness = asyncio.run(_Resolver().resolve(preference))
    process_state.capture(readiness)
    monkeypatch.setattr(
        document_pipeline_tasks,
        "mineru_process_state",
        process_state,
    )
    provider = build_boot_ocr_provider(
        document_pipeline_tasks.settings,
        mineru_process_state=process_state,
    )
    assert isinstance(provider, UnavailableMineruProvider)
    _patch_task_session_factory_context(monkeypatch, session_factory)
    monkeypatch.setattr(UnavailableMineruProvider, "parse_pdf", unexpected_parse)
    monkeypatch.setattr(
        document_pipeline_tasks,
        "DocumentPipelineFlow",
        _UnexpectedFlow,
    )

    with pytest.raises(
        OcrProviderUnavailableError,
        match="MinerU executable was not found on PATH",
    ):
        _run_process_document_ocr_task(
            document_id,
            None,
            task_id="ocr-unavailable-mineru-task-id",
            pipeline_generation_id=_pipeline_generation_id(
                session_factory, document_id
            ),
        )

    async def assert_failure() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            assert document.status == DocumentStatus.failed
            failures = (
                await session.scalars(
                    select(ObservabilityEvent).where(
                        ObservabilityEvent.correlation_json["document_id"].as_string()
                        == str(document_id),
                        ObservabilityEvent.event_type
                        == "document_pipeline.ocr.runtime_ensure.failed",
                    )
                )
            ).all()
            assert len(failures) == 1
            failure = failures[0]
            assert failure.error_type == "OcrProviderUnavailableError"
            assert failure.payload_json is not None
            assert failure.payload_json["ocr_provider"] == "mineru"
            assert "ocr_provider_version" not in failure.payload_json

    asyncio.run(assert_failure())


def test_ready_mineru_task_reaches_provider_boundary_and_continues(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = asyncio.run(
        app_factory.create_ocr_pending_document(
            source_pdf=partial_non_alignment_ocr_source_pdf()
        )
    )
    preference = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/mineru/bin/mineru",
    )
    readiness = AvailableMineruRuntime(
        executable=preference.mineru_executable,
        version="3.4.0",
        discovery_source="configured",
    )
    parse_calls: list[bytes] = []
    continued: list[tuple[object, str, object]] = []

    class _Resolver:
        async def resolve(self, selected_preference):
            assert selected_preference == preference
            return readiness

    async def parse(self, source_pdf: bytes) -> OcrParseResult:
        parse_calls.append(source_pdf)
        return OcrParseResult(
            content=CanonicalOcrContent(
                markdown="# Parsed MinerU OCR",
                blocks=canonical_ocr_payload("Parsed MinerU OCR", index=1),
            ),
        )

    async def no_op_alignment(*args, **kwargs) -> None:
        del args, kwargs

    class _Flow:
        def __init__(
            self,
            session_factory_arg,
            statement_publisher,
            prepared_rag_dispatcher,
        ) -> None:
            del statement_publisher, prepared_rag_dispatcher
            assert session_factory_arg is session_factory

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            expected_generation_id,
            extraction_config_reference,
            correlation,
        ) -> PipelineTaskOutcome:
            del correlation
            continued.append((phase, document_id, extraction_config_reference))
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()
    process_state = MineruProcessState()
    readiness = asyncio.run(_Resolver().resolve(preference))
    process_state.capture(readiness)
    monkeypatch.setattr(
        document_pipeline_tasks,
        "mineru_process_state",
        process_state,
    )
    _patch_task_session_factory_context(monkeypatch, session_factory)
    monkeypatch.setattr(MineruProvider, "parse_pdf", parse)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexRebuilder.rebuild_alignment_from_source",
        no_op_alignment,
    )
    monkeypatch.setattr(document_pipeline_tasks, "DocumentPipelineFlow", _Flow)

    _run_process_document_ocr_task(
        document_id,
        None,
        task_id="ocr-ready-mineru-task-id",
        pipeline_generation_id=_pipeline_generation_id(session_factory, document_id),
    )

    assert parse_calls == [partial_non_alignment_ocr_source_pdf()]
    assert continued == [(PipelinePhase.OCR, document_id, None)]

    async def assert_success() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            assert document.status == DocumentStatus.ocr_ready

    asyncio.run(assert_success())


def test_process_document_ocr_task_marks_statement_failed_when_flow_enqueue_fails(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    """Post-OCR enqueue failures catch missing statement_failed task status."""
    document_id = asyncio.run(app_factory.create_ocr_pending_document())
    extraction_config_id = asyncio.run(
        app_factory.request_extraction_config_record(document_id=document_id)
    )

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings, provider) -> None:
            self.session_factory = session_factory_arg

        async def process_document(
            self, document_id: UUID, *, expected_generation_id, correlation
        ) -> None:
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_status(
                    document_id,
                    DocumentStatus.ocr_ready,
                    expected_generation_id=(expected_generation_id),
                )
                await session.commit()
            return PipelineTaskOutcome.COMPLETED

    captured: dict[str, object] = {}

    async def fail_statement_handoff(
        _publisher,
        document_id,
        extraction_config_reference,
        *,
        expected_generation_id,
        parent_request_id,
    ) -> None:
        captured["flow_phase"] = PipelinePhase.STATEMENT_EXTRACTION
        captured["flow_document_id"] = document_id
        captured["flow_extraction_config_reference"] = extraction_config_reference
        captured["flow_parent_request_id"] = parent_request_id
        raise ConnectionError("Redis is unavailable.")

    _patch_task_session_factory_context(monkeypatch, session_factory)
    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)
    monkeypatch.setattr(
        CeleryDocumentPipelinePublisher,
        "dispatch_statements",
        fail_statement_handoff,
    )
    extraction_config_reference = ExtractionConfigReference.database(
        extraction_config_id
    ).to_task_arg()

    with pytest.raises(ConnectionError, match="Redis is unavailable."):
        _run_process_document_ocr_task(
            document_id,
            extraction_config_reference,
            task_id="ocr-flow-enqueue-failure-task-id",
            pipeline_generation_id=_pipeline_generation_id(
                session_factory, document_id
            ),
        )

    assert captured["flow_phase"] == PipelinePhase.STATEMENT_EXTRACTION
    assert captured["flow_document_id"] == document_id
    assert captured["flow_extraction_config_reference"] == extraction_config_reference
    assert captured["flow_parent_request_id"] is None

    async def assert_status() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            assert document.status == DocumentStatus.statement_failed

    asyncio.run(assert_status())
