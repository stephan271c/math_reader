from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigResolver,
)
from app.ingestion.models import ExtractionPipelineConfigRecord


async def test_resolver_resolves_environment_reference_and_prunes(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    calls: list[object] = []

    async def fake_prune(session_factory_arg, *, now=None):
        calls.append((session_factory_arg, now))

    monkeypatch.setattr(
        "app.ingestion.extraction_config_handoff.best_effort_prune_expired_extraction_configs",
        fake_prune,
    )

    config = await ExtractionConfigResolver(
        session_factory,
        settings=Settings(
            _env_file=None,
            app_extraction_llm_api_key="env-worker-key",
            app_extraction_llm_model="env-model",
            app_extraction_llm_provider="openrouter",
            app_extraction_llm_base_url="https://env.test/v1",
            app_extraction_chunk_max_chars=23456,
        ),
    ).resolve_task_reference(
        ExtractionConfigReference.environment().to_task_arg(),
        document_id=document_id,
    )

    assert config.api_key == "env-worker-key"
    assert config.model == "env-model"
    assert config.provider == "openrouter"
    assert config.base_url == "https://env.test/v1"
    assert config.chunk_limit == 23456
    assert config.source == "environment"
    assert config.handoff == "environment"
    assert calls and calls[0][0] is session_factory
    async with session_factory() as session:
        record = await session.scalar(
            select(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.document_id == document_id
            )
        )
    assert record is None


async def test_resolver_replaces_env_sourced_record_secret_and_marks_consumed(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)
    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="not-stored-for-env",
        model="env-model",
        provider="openrouter",
        base_url="https://env.test/v1",
        chunk_limit=12345,
        reasoning_effort="medium",
        source="environment",
    )
    calls: list[object] = []

    async def fake_prune(session_factory_arg, *, now=None):
        calls.append((session_factory_arg, now))

    monkeypatch.setattr(
        "app.ingestion.extraction_config_handoff.best_effort_prune_expired_extraction_configs",
        fake_prune,
    )

    config = await ExtractionConfigResolver(
        session_factory,
        settings=Settings(
            _env_file=None,
            app_extraction_llm_api_key="env-worker-key",
        ),
    ).resolve_task_reference(
        ExtractionConfigReference.database(UUID(extraction_config_id)).to_task_arg(),
        document_id=document_id,
    )

    assert config.api_key == "env-worker-key"
    assert config.model == "env-model"
    assert config.provider == "openrouter"
    assert config.base_url == "https://env.test/v1"
    assert config.chunk_limit == 12345
    assert config.reasoning_effort == "medium"
    assert config.source == "environment"
    assert config.handoff == "database"
    assert len(calls) == 1
    async with session_factory() as session:
        record = await session.get(
            ExtractionPipelineConfigRecord,
            UUID(extraction_config_id),
        )
    assert record is not None
    assert record.api_key is None
    assert record.consumed_at is not None


async def test_resolver_prunes_expired_handoff_rows_after_database_resolution(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)
    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="request-key",
        model="request-model",
        provider="openrouter",
        base_url="https://request.test/v1",
        chunk_limit=10000,
    )
    expired_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="expired-key",
        model="expired-model",
        provider="openrouter",
        base_url="https://expired.test/v1",
        chunk_limit=10000,
        expired=True,
    )

    config = await ExtractionConfigResolver(
        session_factory,
        settings=Settings(_env_file=None),
    ).resolve_task_reference(
        ExtractionConfigReference.database(UUID(extraction_config_id)).to_task_arg(),
        document_id=document_id,
    )

    assert config.api_key == "request-key"
    assert config.model == "request-model"
    assert config.provider == "openrouter"
    assert config.base_url == "https://request.test/v1"
    assert config.chunk_limit == 10000
    assert config.source == "request"
    assert config.handoff == "database"
    async with session_factory() as session:
        consumed_record = await session.get(
            ExtractionPipelineConfigRecord,
            UUID(extraction_config_id),
        )
        expired_record = await session.get(
            ExtractionPipelineConfigRecord,
            UUID(expired_config_id),
        )

    assert consumed_record is not None
    assert consumed_record.consumed_at is not None
    assert expired_record is None


@pytest.mark.parametrize(
    ("reference_arg", "match"),
    (
        (
            lambda: ExtractionConfigReference.database(uuid4()).to_task_arg(),
            "not found or has expired",
        ),
        (
            lambda: {"kind": "database", "config_id": "not-a-uuid"},
            "Invalid extraction config reference",
        ),
    ),
)
async def test_resolver_prunes_after_database_reference_failures(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    reference_arg,
    match: str,
) -> None:
    calls: list[object] = []

    async def fake_prune(session_factory_arg, *, now=None):
        calls.append((session_factory_arg, now))

    monkeypatch.setattr(
        "app.ingestion.extraction_config_handoff.best_effort_prune_expired_extraction_configs",
        fake_prune,
    )

    with pytest.raises(ValueError, match=match):
        await ExtractionConfigResolver(
            session_factory,
            settings=Settings(_env_file=None),
        ).resolve_task_reference(
            reference_arg(),
            document_id=uuid4(),
        )

    assert len(calls) == 1
    assert calls[0][0] is session_factory


async def _seed_document(session_factory, document_id: UUID) -> None:
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                content_type="application/pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_ready,
            )
        )
        await session.commit()


async def _create_extraction_config_record(
    session_factory,
    *,
    document_id: UUID,
    api_key: str,
    model: str,
    provider: str,
    base_url: str,
    chunk_limit: int,
    reasoning_effort: str | None = None,
    source: str = "request",
    expired: bool = False,
) -> str:
    expires_at = datetime.now(UTC) + (
        timedelta(hours=-1) if expired else timedelta(hours=1)
    )
    async with session_factory() as session:
        record = ExtractionPipelineConfigRecord(
            document_id=document_id,
            source=source,
            api_key=api_key if source == "request" else None,
            model=model,
            provider=provider,
            base_url=base_url,
            chunk_limit=chunk_limit,
            reasoning_effort=reasoning_effort,
            expires_at=expires_at,
        )
        session.add(record)
        await session.commit()
        return str(record.id)
