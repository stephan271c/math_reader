from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.core.exceptions import ConflictError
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
from app.llm_registry.models import (
    LlmCredential,
    LlmCredentialModelAvailability,
    LlmProvider,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.service import LlmRegistryService


@dataclass(frozen=True, slots=True)
class _RegistryHandoff:
    config_id: UUID
    provider_id: UUID
    credential_id: UUID
    model_id: UUID
    alternate_credential_id: UUID
    alternate_model_id: UUID


async def _seed_registry_handoff(
    session_factory, *, document_id: UUID
) -> _RegistryHandoff:
    provider_id = uuid4()
    credential_id = uuid4()
    model_id = uuid4()
    alternate_credential_id = uuid4()
    alternate_model_id = uuid4()
    async with session_factory() as session:
        session.add(
            LlmProvider(
                id=provider_id,
                slug=f"handoff-{provider_id}",
                display_name="Admitted Provider",
                adapter_family="openrouter",
                default_base_url="https://live-provider.test/v1",
                discovery_capability="remote",
                enabled=True,
            )
        )
        await session.flush()
        session.add_all(
            [
                LlmCredential(
                    id=credential_id,
                    provider_id=provider_id,
                    label="admitted",
                    base_url_override="https://live-credential.test/v1",
                    authentication_kind="api_key",
                    secret_json={"api_key": "admitted-secret"},
                    enabled=True,
                ),
                LlmCredential(
                    id=alternate_credential_id,
                    provider_id=provider_id,
                    label="alternate",
                    base_url_override="https://alternate.test/v1",
                    authentication_kind="api_key",
                    secret_json={"api_key": "alternate-secret"},
                    enabled=True,
                ),
            ]
        )
        await session.flush()
        session.add_all(
            [
                LlmProviderModel(
                    id=model_id,
                    provider_id=provider_id,
                    remote_model_id="live-admitted-model",
                    display_name="Live Admitted Model",
                    capability_hints={},
                    discovery_source="remote",
                    enabled=True,
                ),
                LlmProviderModel(
                    id=alternate_model_id,
                    provider_id=provider_id,
                    remote_model_id="alternate-model",
                    display_name="Alternate Model",
                    capability_hints={},
                    discovery_source="remote",
                    enabled=True,
                ),
            ]
        )
        await session.flush()
        session.add_all(
            [
                LlmCredentialModelAvailability(
                    provider_id=provider_id,
                    credential_id=credential_id,
                    model_id=model_id,
                    available=True,
                    source="remote",
                ),
                LlmCredentialModelAvailability(
                    provider_id=provider_id,
                    credential_id=alternate_credential_id,
                    model_id=alternate_model_id,
                    available=True,
                    source="remote",
                ),
            ]
        )
        record = ExtractionPipelineConfigRecord(
            document_id=document_id,
            source="registry",
            provider_id=provider_id,
            credential_id=credential_id,
            model_id=model_id,
            api_key=None,
            model="admitted-model-snapshot",
            provider="openrouter",
            base_url="https://admitted-snapshot.test/v1",
            chunk_limit=12345,
            reasoning_effort="high",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        session.add(record)
        await session.commit()
        config_id = UUID(str(record.id))
    return _RegistryHandoff(
        config_id=config_id,
        provider_id=provider_id,
        credential_id=credential_id,
        model_id=model_id,
        alternate_credential_id=alternate_credential_id,
        alternate_model_id=alternate_model_id,
    )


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


async def test_registry_handoff_uses_admitted_snapshot_and_only_exact_secret(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    handoff = await _seed_registry_handoff(
        session_factory,
        document_id=document_id,
    )
    async with session_factory() as session:
        provider = await session.get(LlmProvider, handoff.provider_id)
        credential = await session.get(LlmCredential, handoff.credential_id)
        model = await session.get(LlmProviderModel, handoff.model_id)
        availability = await session.get(
            LlmCredentialModelAvailability,
            (handoff.provider_id, handoff.credential_id, handoff.model_id),
        )
        assert provider is not None
        assert credential is not None
        assert model is not None
        assert availability is not None

        provider.enabled = False
        provider.default_base_url = "https://changed-provider.test/v1"
        credential.base_url_override = "https://changed-credential.test/v1"
        model.enabled = False
        model.remote_model_id = "changed-live-model"
        availability.available = False
        session.add(
            LlmTaskSelection(
                task_kind="statement_extraction",
                provider_id=handoff.provider_id,
                credential_id=handoff.alternate_credential_id,
                model_id=handoff.alternate_model_id,
                options_json={"reasoning_effort": "low"},
            )
        )
        await session.commit()

    config = await ExtractionConfigResolver(
        session_factory,
        settings=Settings(
            _env_file=None,
            app_extraction_llm_api_key="environment-fallback-secret",
            app_extraction_llm_model="environment-fallback-model",
            app_extraction_llm_provider="openai",
            app_extraction_llm_base_url="https://environment-fallback.test/v1",
        ),
    ).resolve_task_reference(
        DatabaseExtractionConfigReference(handoff.config_id).to_task_arg(),
        document_id=document_id,
    )

    assert config.api_key == "admitted-secret"
    assert config.model == "admitted-model-snapshot"
    assert config.provider == "openrouter"
    assert config.base_url == "https://admitted-snapshot.test/v1"
    assert config.chunk_limit == 12345
    assert config.reasoning_effort == "high"
    assert config.provider_id == handoff.provider_id
    assert config.credential_id == handoff.credential_id
    assert config.model_id == handoff.model_id


@pytest.mark.parametrize(
    ("credential_state", "match"),
    (
        ("disabled", "credential is disabled"),
        ("unsupported_auth", "authentication kind is unsupported"),
        ("blank_secret", "API key is unavailable"),
        ("extra_secret_field", "API key is unavailable"),
    ),
)
async def test_registry_handoff_never_substitutes_an_unusable_exact_credential(
    session_factory,
    app_factory,
    credential_state: str,
    match: str,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    handoff = await _seed_registry_handoff(
        session_factory,
        document_id=document_id,
    )
    async with session_factory() as session:
        credential = await session.get(LlmCredential, handoff.credential_id)
        record = await session.get(ExtractionPipelineConfigRecord, handoff.config_id)
        assert credential is not None
        assert record is not None
        if credential_state == "disabled":
            credential.enabled = False
        elif credential_state == "unsupported_auth":
            credential.authentication_kind = "oauth"
        elif credential_state == "blank_secret":
            credential.secret_json = {"api_key": "   "}
        else:
            credential.secret_json = {
                "api_key": "admitted-secret",
                "unexpected": "corrupt",
            }
        await session.commit()

    resolver = ExtractionConfigResolver(
        session_factory,
        settings=Settings(
            _env_file=None,
            app_extraction_llm_api_key="environment-fallback-secret",
            app_extraction_llm_model="environment-fallback-model",
            app_extraction_llm_provider="openai",
            app_extraction_llm_base_url="https://environment-fallback.test/v1",
        ),
    )
    with pytest.raises(ConflictError, match=match):
        await resolver.resolve_task_reference(
            DatabaseExtractionConfigReference(handoff.config_id).to_task_arg(),
            document_id=document_id,
        )

    async with session_factory() as session:
        record = await session.get(ExtractionPipelineConfigRecord, handoff.config_id)
    assert record is not None
    assert record.consumed_at is None


@pytest.mark.parametrize("failure_kind", ("deleted", "wrong_provider"))
async def test_exact_credential_lookup_rejects_missing_composite_identity(
    session_factory,
    app_factory,
    failure_kind: str,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    handoff = await _seed_registry_handoff(
        session_factory,
        document_id=document_id,
    )
    async with session_factory() as session:
        provider_id = handoff.provider_id
        if failure_kind == "deleted":
            record = await session.get(
                ExtractionPipelineConfigRecord,
                handoff.config_id,
            )
            credential = await session.get(LlmCredential, handoff.credential_id)
            assert record is not None
            assert credential is not None
            await session.delete(record)
            await session.flush()
            await session.delete(credential)
        else:
            provider_id = uuid4()
            session.add(
                LlmProvider(
                    id=provider_id,
                    slug=f"wrong-handoff-{provider_id}",
                    display_name="Wrong Admitted Provider",
                    adapter_family="openrouter",
                    default_base_url="https://wrong-provider.test/v1",
                    discovery_capability="remote",
                    enabled=True,
                )
            )
        await session.commit()

        with pytest.raises(
            ConflictError,
            match="credential was deleted or does not belong to the admitted provider",
        ):
            await LlmRegistryService(session).resolve_credential_api_key(
                provider_id=provider_id,
                credential_id=handoff.credential_id,
            )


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
