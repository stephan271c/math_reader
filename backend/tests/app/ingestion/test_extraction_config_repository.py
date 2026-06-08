from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import select

from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
from app.ingestion.maintenance import prune_expired_extraction_pipeline_configs
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.ingestion.schemas import ResolvedExtractionPipelineConfig


async def test_extraction_config_repository_stores_request_secret_with_expiry(
    session_factory,
) -> None:
    document_id = uuid4()
    now = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)

    async with session_factory() as session:
        repository = ExtractionPipelineConfigRepository(session)
        record = await repository.create(
            document_id=document_id,
            config=ResolvedExtractionPipelineConfig(
                api_key="request-key",
                model="request-model",
                provider="openrouter",
                base_url="https://request.test/v1",
                chunk_limit=10000,
                source="request",
            ),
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
) -> None:
    document_id = uuid4()
    other_document_id = uuid4()
    now = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)

    async with session_factory() as session:
        repository = ExtractionPipelineConfigRepository(session)
        record = await repository.create(
            document_id=document_id,
            config=ResolvedExtractionPipelineConfig(
                api_key="request-key",
                model="request-model",
                provider="openrouter",
                base_url="https://request.test/v1",
                chunk_limit=10000,
                source="request",
            ),
            expires_at=now + timedelta(hours=1),
        )
        await session.commit()
        config_id = record.id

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

    async with session_factory() as session:
        session.add_all(
            [
                _record(expires_at=now - timedelta(seconds=1), model="old-model"),
                _record(expires_at=now, model="current-model"),
                _record(expires_at=now + timedelta(hours=1), model="new-model"),
            ]
        )
        await session.commit()

    result = await prune_expired_extraction_pipeline_configs(
        session_factory,
        now=now,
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


def _record(*, expires_at: datetime, model: str) -> ExtractionPipelineConfigRecord:
    return ExtractionPipelineConfigRecord(
        document_id=uuid4(),
        source="request",
        api_key="request-key",
        model=model,
        provider="openrouter",
        base_url="https://request.test/v1",
        chunk_limit=10000,
        expires_at=expires_at,
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
