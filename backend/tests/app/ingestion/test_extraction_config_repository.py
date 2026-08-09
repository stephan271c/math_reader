from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from celery.exceptions import OperationalError as CeleryOperationalError
import pytest
from sqlalchemy import select

from app.core.config import get_settings
from app.document_pipeline.publication import EnqueuedPipelineTask
import app.document_pipeline.tasks as pipeline_tasks
from app.documents.enums import DocumentStatus
from app.core.daily_run import DailyRunGate
from app.documents.models import Document
from app.ingestion.extraction_config_dispatcher import (
    ExtractionConfigHandoffDispatcher,
)
from app.ingestion.extraction_config_handoff import (
    DatabaseExtractionConfigReference,
    EnvironmentExtractionConfigReference,
    ExtractionConfigResolver,
    ExtractionConfigHandoffPlan,
    ExtractionTaskReference,
)
from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
import app.ingestion.maintenance as extraction_config_maintenance
from app.ingestion.maintenance import (
    ExtractionConfigPruneResult,
    prune_expired_extraction_pipeline_configs,
)
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    ResolvedExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)


OcrDispatch = Callable[
    [UUID, ExtractionTaskReference | None, str | None],
    Awaitable[EnqueuedPipelineTask],
]
StatementDispatch = Callable[
    [UUID, ExtractionTaskReference, str | None],
    Awaitable[EnqueuedPipelineTask],
]


class _FakeDispatchGateway:
    def __init__(
        self,
        *,
        ocr: OcrDispatch | None = None,
        statements: StatementDispatch | None = None,
    ) -> None:
        self.ocr = ocr
        self.statements = statements

    async def dispatch_ocr(
        self,
        document_id,
        extraction_config_reference,
        *,
        expected_generation_id,
        parent_request_id,
    ) -> EnqueuedPipelineTask:
        assert isinstance(expected_generation_id, UUID)
        if self.ocr is None:
            raise AssertionError("Unexpected OCR dispatch.")
        return await self.ocr(
            document_id,
            extraction_config_reference,
            parent_request_id,
        )

    async def dispatch_statements(
        self,
        document_id,
        extraction_config_reference,
        *,
        expected_generation_id,
        parent_request_id,
    ) -> EnqueuedPipelineTask:
        assert isinstance(expected_generation_id, UUID)
        if self.statements is None:
            raise AssertionError("Unexpected statement dispatch.")
        return await self.statements(
            document_id,
            extraction_config_reference,
            parent_request_id,
        )


def _dispatcher_with_publisher(session_factory, gateway):
    settings = get_settings()
    return ExtractionConfigHandoffDispatcher(
        session_factory,
        settings=settings,
        publisher=gateway,
    )


async def _generation(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        generation_id = await session.scalar(
            select(Document.pipeline_generation_id).where(Document.id == document_id)
        )
    assert generation_id is not None
    return generation_id


def _enqueued(document_id: UUID, phase: str) -> EnqueuedPipelineTask:
    return EnqueuedPipelineTask(
        pipeline_phase=phase,
        document_id=document_id,
        celery_task_id=f"{phase}-task-id",
        parent_request_id=None,
    )


async def test_extraction_config_repository_stores_request_secret_with_expiry(
    session_factory,
) -> None:
    document_id = uuid4()
    now = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)

    async with session_factory() as session:
        session.add(_document(document_id, title="Doc"))
        repository = ExtractionPipelineConfigRepository(session)
        plan = ExtractionConfigHandoffPlan(
            ResolvedExtractionPipelineConfig(
                api_key="request-key",
                model="request-model",
                provider="openrouter",
                base_url="https://request.test/v1",
                chunk_limit=10000,
                source="request",
            )
        )
        record = await repository.create(
            document_id=document_id,
            plan=plan,
            expires_at=now + timedelta(hours=1),
        )
        await session.commit()
        config_id = record.id

    async with session_factory() as session:
        record = await session.get(ExtractionPipelineConfigRecord, config_id)

    assert record is not None
    assert record.api_key == "request-key"
    assert record.source == "request"
    assert _as_utc(record.expires_at) == now + timedelta(hours=1)


async def test_extraction_config_repository_scopes_valid_lookup_to_document(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    other_document_id = uuid4()
    now = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)
    config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="request-key",
        model="request-model",
        provider="openrouter",
        base_url="https://request.test/v1",
        chunk_limit=10000,
        expires_at=now + timedelta(hours=1),
    )

    async with session_factory() as session:
        repository = ExtractionPipelineConfigRepository(session)
        matched = await repository.get_valid_for_document(
            config_id,
            document_id=document_id,
            now=now,
        )
        mismatched = await repository.get_valid_for_document(
            config_id,
            document_id=other_document_id,
            now=now,
        )

    assert matched is not None
    assert mismatched is None


async def test_extraction_config_cleanup_deletes_only_expired_rows(
    session_factory,
) -> None:
    now = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)
    old_document_id = uuid4()
    current_document_id = uuid4()
    new_document_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                _document(old_document_id, title="Old"),
                _document(current_document_id, title="Current"),
                _document(new_document_id, title="New"),
                _record(
                    document_id=old_document_id,
                    expires_at=now - timedelta(seconds=1),
                    model="old-model",
                ),
                _record(
                    document_id=current_document_id,
                    expires_at=now,
                    model="current-model",
                ),
                _record(
                    document_id=new_document_id,
                    expires_at=now + timedelta(hours=1),
                    model="new-model",
                ),
            ]
        )
        await session.commit()

    result = await prune_expired_extraction_pipeline_configs(
        session_factory,
        cutoff=now,
    )

    assert result.extraction_pipeline_configs_deleted == 1
    async with session_factory() as session:
        remaining = [
            record.model
            for record in (
                await session.scalars(select(ExtractionPipelineConfigRecord))
            )
        ]

    assert sorted(remaining) == ["current-model", "new-model"]


async def test_dispatch_failure_preserves_original_exception_when_cleanup_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=15,
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_pending,
            )
        )
        await session.commit()

    async def fail_enqueue(
        document_id, extraction_config_reference=None, parent_request_id=None
    ) -> EnqueuedPipelineTask:
        raise CeleryOperationalError("Redis is unavailable.")

    async def fail_delete(self, *, config_id) -> int:
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(
        ExtractionPipelineConfigRepository,
        "delete_config",
        fail_delete,
    )

    async with session_factory() as session:
        dispatcher = _dispatcher_with_publisher(
            session_factory,
            _FakeDispatchGateway(ocr=fail_enqueue),
        )
        with pytest.raises(CeleryOperationalError, match="Redis is unavailable"):
            await dispatcher.dispatch_ocr(
                document_id,
                extraction_config=ResolvedExtractionPipelineConfig(
                    api_key="request-key",
                    model="request-model",
                    provider="openrouter",
                    base_url="https://request.test/v1",
                    chunk_limit=10000,
                    source="request",
                ),
                expected_generation_id=await _generation(session_factory, document_id),
                parent_request_id=None,
            )


@pytest.mark.parametrize(
    "phase",
    [
        pytest.param("ocr", id="ocr dispatch cleanup preserves signature"),
        pytest.param(
            "statement",
            id="statement dispatch cleanup preserves signature",
        ),
    ],
)
async def test_dispatch_failure_deletes_new_handoff_row_and_reraises(
    session_factory,
    phase: str,
) -> None:
    """Dispatch failures catch leaked handoff rows or swallowed broker errors."""
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_document(document_id, title="Doc"))
        await session.commit()

    captured: dict[str, object] = {}
    parent_request_id = f"{phase}-parent-request"

    async def fail_ocr_dispatch(
        document_id, extraction_config_reference, parent_request_id
    ) -> EnqueuedPipelineTask:
        captured["signature"] = (
            document_id,
            extraction_config_reference,
            parent_request_id,
        )
        raise CeleryOperationalError("Redis is unavailable.")

    async def fail_statement_dispatch(
        document_id, extraction_config_reference, parent_request_id
    ) -> EnqueuedPipelineTask:
        captured["signature"] = (
            document_id,
            extraction_config_reference,
            parent_request_id,
        )
        raise CeleryOperationalError("Redis is unavailable.")

    settings = get_settings()
    dispatcher = ExtractionConfigHandoffDispatcher(
        session_factory,
        settings=settings,
        publisher=_FakeDispatchGateway(
            ocr=fail_ocr_dispatch,
            statements=fail_statement_dispatch,
        ),
    )

    with pytest.raises(CeleryOperationalError, match="Redis is unavailable"):
        if phase == "ocr":
            await dispatcher.dispatch_ocr(
                document_id,
                extraction_config=_request_config(),
                expected_generation_id=await _generation(session_factory, document_id),
                parent_request_id=parent_request_id,
            )
        else:
            await dispatcher.dispatch_statements(
                document_id,
                extraction_config=_request_config(),
                expected_generation_id=await _generation(session_factory, document_id),
                parent_request_id=parent_request_id,
            )

    assert "signature" in captured
    signature = captured["signature"]
    if phase == "ocr":
        assert isinstance(signature, tuple)
        assert len(signature) == 3
        assert signature[0] == document_id
        assert isinstance(signature[1], DatabaseExtractionConfigReference)
        assert signature[2] == parent_request_id
    else:
        assert isinstance(signature, tuple)
        assert len(signature) == 3
        assert signature[0] == document_id
        assert isinstance(signature[1], DatabaseExtractionConfigReference)
        assert signature[2] == parent_request_id

    async with session_factory() as session:
        rows = (
            await session.scalars(
                select(ExtractionPipelineConfigRecord).where(
                    ExtractionPipelineConfigRecord.document_id == document_id
                )
            )
        ).all()
    assert rows == []


async def test_environment_override_database_handoff_does_not_store_api_key(
    session_factory,
) -> None:
    document_id = uuid4()
    queued_references: list[ExtractionTaskReference] = []
    async with session_factory() as session:
        session.add(_document(document_id, title="Doc"))
        await session.commit()

    async def enqueue_statements(
        document_id, extraction_config_reference, parent_request_id
    ) -> EnqueuedPipelineTask:
        queued_references.append(extraction_config_reference)
        return _enqueued(document_id, "statement_extraction")

    dispatcher = ExtractionConfigHandoffDispatcher(
        session_factory,
        settings=get_settings(),
        publisher=_FakeDispatchGateway(statements=enqueue_statements),
    )

    await dispatcher.dispatch_statements(
        document_id,
        extraction_config=ResolvedExtractionPipelineConfig(
            api_key="env-key",
            model="env-model",
            provider="openrouter",
            base_url="https://env.test/v1",
            chunk_limit=12000,
            source="environment",
            handoff="database",
        ),
        expected_generation_id=await _generation(session_factory, document_id),
        parent_request_id=None,
    )

    assert queued_references
    queued_reference = queued_references[0]
    assert isinstance(queued_reference, DatabaseExtractionConfigReference)
    async with session_factory() as session:
        record = await session.get(
            ExtractionPipelineConfigRecord,
            queued_reference.config_id,
        )

    assert record is not None
    assert record.source == "environment"
    assert record.api_key is None
    assert record.model == "env-model"
    assert record.chunk_limit == 12000


@pytest.mark.parametrize(
    "request_config",
    [
        pytest.param(None, id="missing"),
        pytest.param(ExtractionPipelineConfig(), id="empty"),
        pytest.param(
            ExtractionPipelineConfig(
                provider="openai",
                chunk_limit=30_000,
            ),
            id="equal-to-effective-defaults",
        ),
    ],
)
async def test_default_extraction_requests_dispatch_without_database_handoff(
    session_factory,
    request_config: ExtractionPipelineConfig | None,
) -> None:
    document_id = uuid4()
    queued_references: list[ExtractionTaskReference | None] = []
    settings = get_settings().model_copy(
        update={
            "app_extraction_llm_api_key": "env-key",
            "app_extraction_llm_model": "env-model",
            "app_extraction_llm_provider": "openai",
            "app_extraction_llm_base_url": "https://env.test/v1",
            "app_extraction_chunk_max_chars": 30_000,
        }
    )
    async with session_factory() as session:
        session.add(_document(document_id, title="Default handoff"))
        await session.commit()

    async def enqueue_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> EnqueuedPipelineTask:
        queued_references.append(extraction_config_reference)
        return _enqueued(document_id, "ocr")

    resolved = resolve_extraction_pipeline_config(request_config, settings=settings)
    dispatcher = ExtractionConfigHandoffDispatcher(
        session_factory,
        settings=settings,
        publisher=_FakeDispatchGateway(ocr=enqueue_ocr),
    )

    await dispatcher.dispatch_ocr(
        document_id,
        extraction_config=resolved,
        expected_generation_id=await _generation(session_factory, document_id),
        parent_request_id=None,
    )

    assert queued_references == [EnvironmentExtractionConfigReference()]
    async with session_factory() as session:
        records = (
            await session.scalars(
                select(ExtractionPipelineConfigRecord).where(
                    ExtractionPipelineConfigRecord.document_id == document_id
                )
            )
        ).all()
    assert records == []


async def test_enqueue_config_handoff_does_not_commit_caller_session(
    session_factory,
) -> None:
    document_id = uuid4()
    pending_document_id = uuid4()
    queued_references: list[ExtractionTaskReference | None] = []

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=15,
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_pending,
            )
        )
        await session.commit()

    async def enqueue_ocr(
        document_id, extraction_config_reference=None, parent_request_id=None
    ) -> EnqueuedPipelineTask:
        queued_references.append(extraction_config_reference)
        return _enqueued(document_id, "ocr")

    async with session_factory() as session:
        session.add(
            Document(
                id=pending_document_id,
                title="Unrelated pending doc",
                original_filename="pending.pdf",
                file_size=15,
                checksum_sha256="b" * 64,
                status=DocumentStatus.uploaded,
            )
        )
        gateway = _FakeDispatchGateway(ocr=enqueue_ocr)
        dispatcher = _dispatcher_with_publisher(
            session_factory,
            gateway,
        )

        await dispatcher.dispatch_ocr(
            document_id,
            extraction_config=ResolvedExtractionPipelineConfig(
                api_key="request-key",
                model="request-model",
                provider="openrouter",
                base_url="https://request.test/v1",
                chunk_limit=10000,
                source="request",
            ),
            expected_generation_id=await _generation(session_factory, document_id),
            parent_request_id=None,
        )
        await session.rollback()

    async with session_factory() as session:
        pending_document = await session.get(Document, pending_document_id)
        queued_reference = queued_references[0]
        assert isinstance(queued_reference, DatabaseExtractionConfigReference)
        handoff_record = await session.get(
            ExtractionPipelineConfigRecord,
            queued_reference.config_id,
        )

    assert pending_document is None
    assert handoff_record is not None
    assert handoff_record.document_id == document_id


async def test_dispatch_database_resolver_consumer_round_trip_preserves_all_fields(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_document(document_id, title="All fields handoff"))
        await session.commit()

    settings = get_settings()
    captured: list[DatabaseExtractionConfigReference] = []

    async def enqueue_statements(
        queued_document_id, extraction_config_reference, parent_request_id
    ) -> EnqueuedPipelineTask:
        assert queued_document_id == document_id
        assert parent_request_id == "req-all-fields"
        assert isinstance(
            extraction_config_reference, DatabaseExtractionConfigReference
        )
        captured.append(extraction_config_reference)
        return _enqueued(document_id, "statement_extraction")

    dispatcher = ExtractionConfigHandoffDispatcher(
        session_factory,
        settings=settings,
        publisher=_FakeDispatchGateway(statements=enqueue_statements),
    )
    before_dispatch = datetime.now(UTC)
    await dispatcher.dispatch_statements(
        document_id,
        extraction_config=ResolvedExtractionPipelineConfig(
            api_key="round-trip-secret",
            model="round-trip-model",
            provider="openrouter",
            base_url="https://round-trip.test/v1",
            chunk_limit=12345,
            reasoning_effort="high",
            source="request",
            handoff="database",
        ),
        expected_generation_id=await _generation(session_factory, document_id),
        parent_request_id="req-all-fields",
    )
    after_dispatch = datetime.now(UTC)

    assert len(captured) == 1
    reference = captured[0]
    async with session_factory() as session:
        row = await session.get(ExtractionPipelineConfigRecord, reference.config_id)
    assert row is not None
    assert (
        row.api_key,
        row.model,
        row.provider,
        row.base_url,
        row.chunk_limit,
        row.reasoning_effort,
        row.source,
    ) == (
        "round-trip-secret",
        "round-trip-model",
        "openrouter",
        "https://round-trip.test/v1",
        12345,
        "high",
        "request",
    )
    retention = timedelta(hours=settings.extraction_pipeline_config_retention_hours)
    assert before_dispatch + retention <= _as_utc(row.expires_at)
    assert _as_utc(row.expires_at) <= after_dispatch + retention
    assert row.consumed_at is None

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=settings,
    ).resolve_task_reference(
        reference.to_task_arg(),
        document_id=document_id,
    )
    consumed = pipeline_tasks._build_statement_pipeline_config(
        resolved,
        settings=settings,
    )

    assert consumed.extraction_chunk_limit == 12345
    assert consumed.extraction is not None
    assert consumed.extraction.provider == "llm"
    assert consumed.extraction.api_key == "round-trip-secret"
    assert consumed.extraction.model == "round-trip-model"
    assert consumed.extraction.custom_llm_provider == "openrouter"
    assert consumed.extraction.base_url == "https://round-trip.test/v1"
    assert consumed.extraction.reasoning_effort == "high"
    async with session_factory() as session:
        consumed_row = await session.get(
            ExtractionPipelineConfigRecord, reference.config_id
        )
    assert consumed_row is not None
    assert consumed_row.consumed_at is not None


async def test_failed_startup_prune_does_not_advance_daily_guard(
    session_factory,
    monkeypatch,
) -> None:
    now = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)
    calls = 0
    gate = DailyRunGate()

    async def fail_once(session_factory, *, cutoff):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database unavailable")
        return ExtractionConfigPruneResult(
            cutoff=cutoff,
            extraction_pipeline_configs_deleted=0,
        )

    monkeypatch.setattr(
        extraction_config_maintenance,
        "prune_expired_extraction_pipeline_configs",
        fail_once,
    )

    first = await extraction_config_maintenance.run_daily_extraction_config_prune(
        session_factory,
        gate=gate,
        run_at=now,
    )
    second = await extraction_config_maintenance.run_daily_extraction_config_prune(
        session_factory,
        gate=gate,
        run_at=now,
    )
    third = await extraction_config_maintenance.run_daily_extraction_config_prune(
        session_factory,
        gate=gate,
        run_at=now,
    )

    assert first is None
    assert second == ExtractionConfigPruneResult(
        cutoff=now,
        extraction_pipeline_configs_deleted=0,
    )
    assert third is None
    assert calls == 2


def _document(document_id: UUID, *, title: str) -> Document:
    return Document(
        id=document_id,
        title=title,
        original_filename=f"{title.lower()}.pdf",
        file_size=15,
        checksum_sha256="a" * 64,
        status=DocumentStatus.uploaded,
    )


def _record(
    *,
    document_id: UUID,
    expires_at: datetime,
    model: str,
) -> ExtractionPipelineConfigRecord:
    return ExtractionPipelineConfigRecord(
        document_id=document_id,
        source="request",
        api_key="request-key",
        model=model,
        provider="openrouter",
        base_url="https://request.test/v1",
        chunk_limit=10000,
        expires_at=expires_at,
    )


def _request_config() -> ResolvedExtractionPipelineConfig:
    return ResolvedExtractionPipelineConfig(
        api_key="request-key",
        model="request-model",
        provider="openrouter",
        base_url="https://request.test/v1",
        chunk_limit=10000,
        source="request",
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
