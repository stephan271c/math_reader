from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.ingestion.extraction_config_handoff import (
    DatabaseExtractionConfigReference,
    EnvironmentExtractionConfigReference,
    ExtractionConfigHandoffPlan,
    ExtractionConfigReference,
    ExtractionConfigResolver,
    parse_extraction_config_reference,
)
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.ingestion.schemas import ResolvedExtractionPipelineConfig


async def test_resolver_resolves_environment_reference_without_pruning(
    session_factory,
) -> None:
    document_id = uuid4()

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
    async with session_factory() as session:
        record = await session.scalar(
            select(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.document_id == document_id
            )
        )
    assert record is None


async def test_resolver_rejects_incomplete_environment_reference_config(
    session_factory,
) -> None:
    with pytest.raises(ValueError, match="model"):
        await ExtractionConfigResolver(
            session_factory,
            settings=Settings(
                _env_file=None,
                app_extraction_llm_api_key="env-worker-key",
            ),
        ).resolve_task_reference(
            ExtractionConfigReference.environment().to_task_arg(),
            document_id=uuid4(),
        )


async def test_resolver_replaces_env_sourced_record_secret_and_marks_consumed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    extraction_config_id = await app_factory.env_backed_extraction_config_record(
        document_id=document_id,
        api_key="not-stored-for-env",
        model="env-model",
        provider="openrouter",
        base_url="https://env.test/v1",
        chunk_limit=12345,
        reasoning_effort="medium",
    )
    config = await ExtractionConfigResolver(
        session_factory,
        settings=Settings(
            _env_file=None,
            app_extraction_llm_api_key="env-worker-key",
        ),
    ).resolve_task_reference(
        app_factory.database_extraction_config_reference(extraction_config_id),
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
    async with session_factory() as session:
        record = await session.get(
            ExtractionPipelineConfigRecord,
            extraction_config_id,
        )
    assert record is not None
    assert record.api_key is None
    assert record.consumed_at is not None


async def test_resolver_does_not_prune_expired_handoff_rows_after_database_resolution(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    extraction_config_id = await app_factory.request_extraction_config_record(
        document_id=document_id,
        api_key="request-key",
        model="request-model",
        provider="openrouter",
        base_url="https://request.test/v1",
        chunk_limit=10000,
    )
    expired_config_id = await app_factory.expired_extraction_config_record(
        document_id=document_id,
    )

    config = await ExtractionConfigResolver(
        session_factory,
        settings=Settings(_env_file=None),
    ).resolve_task_reference(
        app_factory.database_extraction_config_reference(extraction_config_id),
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
            extraction_config_id,
        )
        expired_record = await session.get(
            ExtractionPipelineConfigRecord,
            expired_config_id,
        )

    assert consumed_record is not None
    assert consumed_record.consumed_at is not None
    assert expired_record is not None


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
async def test_resolver_does_not_prune_after_database_reference_failures(
    session_factory,
    app_factory,
    reference_arg,
    match: str,
) -> None:
    """Bad task references catch accidental handoff pruning or consumption."""
    document_id = await app_factory.create_ocr_ready_document()
    expired_config_id = await app_factory.expired_extraction_config_record(
        document_id=document_id,
    )

    with pytest.raises(ValueError, match=match):
        await ExtractionConfigResolver(
            session_factory,
            settings=Settings(_env_file=None),
        ).resolve_task_reference(
            reference_arg(),
            document_id=document_id,
        )

    async with session_factory() as session:
        expired_record = await session.get(
            ExtractionPipelineConfigRecord,
            expired_config_id,
        )

    assert expired_record is not None
    assert expired_record.consumed_at is None


def test_environment_reference_payload_rejects_config_id() -> None:
    with pytest.raises(ValueError, match="must not include config_id"):
        parse_extraction_config_reference(
            {"kind": "environment", "config_id": str(uuid4())}
        )


def test_reference_payload_round_trips_database_and_environment() -> None:
    config_id = uuid4()

    database = DatabaseExtractionConfigReference(config_id)
    environment = EnvironmentExtractionConfigReference()

    assert parse_extraction_config_reference(database.to_task_arg()) == database
    assert parse_extraction_config_reference(environment.to_task_arg()) == environment


def test_handoff_plan_accepts_supported_combinations() -> None:
    request_plan = ExtractionConfigHandoffPlan.from_resolved_config(
        _resolved_config(source="request", handoff="database")
    )
    env_task_plan = ExtractionConfigHandoffPlan.from_resolved_config(
        _resolved_config(source="environment", handoff="environment")
    )
    env_database_plan = ExtractionConfigHandoffPlan.from_resolved_config(
        _resolved_config(source="environment", handoff="database")
    )

    assert request_plan.requires_database_handoff is True
    assert request_plan.credential_source == "request"
    assert request_plan.task_handoff == "database"
    assert request_plan.api_key_for_record() == "key"
    assert env_task_plan.requires_database_handoff is False
    assert env_task_plan.credential_source == "environment"
    assert env_task_plan.task_handoff == "environment"
    assert env_task_plan.api_key_for_record() is None
    assert env_database_plan.requires_database_handoff is True
    assert env_database_plan.resolves_credentials_from_settings is True
    assert env_database_plan.api_key_for_record() is None


@pytest.mark.parametrize(
    ("source", "handoff"),
    (
        ("request", "environment"),
        ("request", "none"),
        ("environment", "none"),
    ),
)
def test_handoff_plan_rejects_unsupported_combinations(source, handoff) -> None:
    with pytest.raises(ValueError, match="Unsupported extraction config handoff"):
        ExtractionConfigHandoffPlan.from_resolved_config(
            _resolved_config(source=source, handoff=handoff)
        )

    with pytest.raises(ValueError, match="Unsupported extraction config handoff"):
        ExtractionConfigHandoffPlan(_resolved_config(source=source, handoff=handoff))


def _resolved_config(
    *,
    source: str,
    handoff: str,
) -> ResolvedExtractionPipelineConfig:
    return ResolvedExtractionPipelineConfig(
        api_key="key",
        model="model",
        provider="openrouter",
        base_url="https://example.test/v1",
        chunk_limit=10000,
        source=source,
        handoff=handoff,
    )
