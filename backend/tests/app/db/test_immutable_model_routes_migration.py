from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4, uuid5

from alembic.migration import MigrationContext
from alembic.operations import Operations
from cryptography.fernet import Fernet
from langchain_core.messages import AIMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
import pytest
import sqlalchemy as sa

from tests.app.db.migration_test_support import load_migration_module


def test_migration_rewrites_registry_and_is_irreversible_before_downgrade_sql(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = Fernet.generate_key().decode("ascii")
    monkeypatch.setenv("LLM_SECRET_ENCRYPTION_KEY", key)
    monkeypatch.setenv("APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION", "drained")
    engine = sa.create_engine(
        f"sqlite:///{tmp_path / 'immutable-model-routes.sqlite3'}"
    )
    try:
        _create_legacy_registry_schema(engine)
        provider_id, model_id = _seed_legacy_registry(engine)
        _seed_legacy_checkpoint(engine, provider_id=provider_id, model_id=model_id)
        module = load_migration_module("0089_immutable_model_routes.py")

        with engine.begin() as connection:
            module.op = Operations(MigrationContext.configure(connection))
            module.upgrade()
            columns = {
                column["name"]
                for column in sa.inspect(connection).get_columns(
                    "llm_provider_connections"
                )
            }
            assert columns == {
                "provider_id",
                "base_url_override",
                "api_key_ciphertext",
                "enabled",
            }
            ciphertext = connection.scalar(
                sa.text("SELECT api_key_ciphertext FROM llm_provider_connections")
            )
            assert isinstance(ciphertext, str)
            assert ciphertext.startswith("fernet:v1:")
            assert "legacy-provider-secret" not in ciphertext
            selection = connection.execute(
                sa.text("SELECT model_id, reasoning_effort FROM llm_task_selections")
            ).one()
            assert str(selection.model_id).replace("-", "") == model_id.hex
            assert selection.reasoning_effort == "high"
            authority = connection.execute(
                sa.text(
                    "SELECT task_kind, mode FROM llm_task_authorities "
                    "ORDER BY task_kind"
                )
            ).one()
            assert authority == ("agent_chat", "registry")
            model_columns = {
                column["name"]
                for column in sa.inspect(connection).get_columns("llm_provider_models")
            }
            assert {"provider_slug", "adapter_family", "base_url"} <= model_columns
            fingerprint = connection.scalar(
                sa.text("SELECT route_fingerprint FROM llm_provider_models")
            )
            assert isinstance(fingerprint, str)
            assert len(fingerprint) == 64
            assert any(
                constraint["column_names"] == ["route_fingerprint"]
                for constraint in sa.inspect(connection).get_unique_constraints(
                    "llm_provider_models"
                )
            )
            assert {
                "created_at",
                "updated_at",
                "discovered_at",
                "last_seen_at",
                "enabled",
            }.isdisjoint(model_columns)
            checkpoint_blob = connection.execute(
                sa.text("SELECT type, blob FROM checkpoint_blobs")
            ).one()
            decoded = JsonPlusSerializer().loads_typed(
                (checkpoint_blob.type, bytes(checkpoint_blob.blob))
            )
            assert decoded[0].response_metadata["math_reader_model_execution_ref"] == {
                "schema_version": 3,
                "model_id": str(model_id),
                "emergency": None,
                "historical_environment": None,
                "compatibility": _compatibility(),
            }
            assert decoded[1]["version"] == 4
            assert "requested_model_route" not in decoded[1]
            checkpoint_write = connection.execute(
                sa.text("SELECT type, blob FROM checkpoint_writes")
            ).one()
            decoded_write = JsonPlusSerializer().loads_typed(
                (checkpoint_write.type, bytes(checkpoint_write.blob))
            )
            assert (
                decoded_write.response_metadata["math_reader_model_execution_ref"][
                    "schema_version"
                ]
                == 3
            )

            with pytest.raises(RuntimeError, match="irreversible"):
                module.downgrade()
            assert "llm_task_authorities" in sa.inspect(connection).get_table_names()
            assert (
                connection.scalar(
                    sa.text("SELECT api_key_ciphertext FROM llm_provider_connections")
                )
                == ciphertext
            )
    finally:
        engine.dispose()


def test_migration_allows_truly_empty_database_without_queue_attestation(
    tmp_path: Path,
) -> None:
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'empty-handoff.sqlite3'}")
    try:
        _create_legacy_registry_schema(engine)
        _create_document_status_fixture(engine, statuses=())
        with engine.begin() as connection:
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            module.upgrade()
        assert "llm_task_authorities" in sa.inspect(engine).get_table_names()
        assert "execution_cutovers" not in sa.inspect(engine).get_table_names()
    finally:
        engine.dispose()


def test_migration_requires_queue_disposition_for_completed_deployment_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION", raising=False)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'completed-deployment.sqlite3'}")
    try:
        _create_legacy_registry_schema(engine)
        _create_document_status_fixture(engine, statuses=("indexed",))
        with engine.begin() as connection:
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            with pytest.raises(RuntimeError, match="persisted row") as captured:
                module.upgrade()

        diagnostic = str(captured.value)
        assert "drain the math_reader.ocr queue to completion" in diagnostic
        assert "purge" not in diagnostic
        assert "llm_task_authorities" not in sa.inspect(engine).get_table_names()
        connection_columns = {
            column["name"]
            for column in sa.inspect(engine).get_columns("llm_provider_connections")
        }
        assert "secret_json" in connection_columns

        monkeypatch.setenv(
            "APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION",
            "drained",
        )
        with engine.begin() as connection:
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            module.upgrade()
        assert "llm_task_authorities" in sa.inspect(engine).get_table_names()
    finally:
        engine.dispose()


def test_migration_rejects_active_extraction_even_with_queue_attestation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION", "drained")
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'active-deployment.sqlite3'}")
    try:
        _create_legacy_registry_schema(engine)
        _create_document_status_fixture(
            engine,
            statuses=("ocr_pending", "statements_pending"),
        )
        with engine.begin() as connection:
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            with pytest.raises(RuntimeError, match="2 active extraction") as captured:
                module.upgrade()

        diagnostic = str(captured.value)
        assert "terminal state" in diagnostic
        assert "purge" not in diagnostic
        assert "llm_task_authorities" not in sa.inspect(engine).get_table_names()
    finally:
        engine.dispose()


def test_migration_aborts_contradictory_task_model_identity_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "LLM_SECRET_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii")
    )
    monkeypatch.setenv("APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION", "drained")
    engine = sa.create_engine(
        f"sqlite:///{tmp_path / 'contradictory-model-route.sqlite3'}"
    )
    try:
        _create_legacy_registry_schema(engine)
        _seed_legacy_registry(engine)
        with engine.begin() as connection:
            connection.execute(
                sa.text(
                    "UPDATE llm_task_selections SET provider_id = :provider_id "
                    "WHERE task_kind = 'agent_chat'"
                ),
                {"provider_id": uuid4().hex},
            )
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            with pytest.raises(RuntimeError, match="contradictory") as captured:
                module.upgrade()

        rendered = str(captured.value)
        assert "agent_chat" in rendered
        assert "legacy-provider-secret" not in rendered
    finally:
        engine.dispose()


def test_migration_aborts_contradictory_checkpoint_route_without_discarding_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "LLM_SECRET_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii")
    )
    monkeypatch.setenv("APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION", "drained")
    engine = sa.create_engine(
        f"sqlite:///{tmp_path / 'contradictory-checkpoint-route.sqlite3'}"
    )
    try:
        _create_legacy_registry_schema(engine)
        provider_id, model_id = _seed_legacy_registry(engine)
        _seed_legacy_checkpoint(engine, provider_id=provider_id, model_id=model_id)
        with engine.begin() as connection:
            typed_blob = connection.execute(
                sa.text("SELECT type, blob FROM checkpoint_blobs")
            ).one()
            decoded = JsonPlusSerializer().loads_typed(
                (typed_blob.type, bytes(typed_blob.blob))
            )
            message = decoded[0]
            metadata = dict(message.response_metadata)
            raw_ref = metadata["math_reader_model_execution_ref"]
            assert isinstance(raw_ref, dict)
            metadata["math_reader_model_execution_ref"] = {
                **raw_ref,
                "remote_model_id": "contradictory-model",
            }
            decoded[0] = message.model_copy(update={"response_metadata": metadata})
            encoded_type, encoded_blob = JsonPlusSerializer().dumps_typed(decoded)
            connection.execute(
                sa.text("UPDATE checkpoint_blobs SET type = :type, blob = :blob"),
                {"type": encoded_type, "blob": encoded_blob},
            )
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            with pytest.raises(RuntimeError, match="contradicts model") as captured:
                module.upgrade()

        rendered = str(captured.value)
        assert "pdf-chat:test-thread" in rendered
        assert "legacy-provider-secret" not in rendered
        assert "contradictory-model" not in rendered
    finally:
        engine.dispose()


def test_migration_persists_only_explicitly_configured_environment_authorities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_MODEL", "emergency-chat-model")
    monkeypatch.setenv("LLM_API_KEY", "emergency-chat-secret")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://emergency.example.test/v1")
    engine = sa.create_engine(
        f"sqlite:///{tmp_path / 'environment-authorities.sqlite3'}"
    )
    try:
        _create_legacy_registry_schema(engine)
        with engine.begin() as connection:
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            module.upgrade()

            authorities = connection.execute(
                sa.text(
                    "SELECT task_kind, mode FROM llm_task_authorities "
                    "ORDER BY task_kind"
                )
            ).all()

        assert authorities == [
            ("agent_chat", "environment"),
            ("subagent_default", "environment"),
        ]
    finally:
        engine.dispose()


@pytest.mark.parametrize("legacy_provider", ["openai", "OpenAI"])
def test_migration_rewrites_synthetic_environment_checkpoint_as_history_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy_provider: str,
) -> None:
    model = "environment-chat-model"
    adapter_family = "openai"
    provider_id = uuid5(
        UUID("4bca5e9a-8103-4b1e-a56c-07d875905416"),
        f"provider:{legacy_provider}:{adapter_family}",
    )
    model_id = uuid5(provider_id, f"model:{model}")
    monkeypatch.setenv("APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION", "drained")
    engine = sa.create_engine(
        f"sqlite:///{tmp_path / 'environment-checkpoint.sqlite3'}"
    )
    try:
        _create_legacy_registry_schema(engine)
        _seed_legacy_checkpoint(
            engine,
            provider_id=provider_id,
            model_id=model_id,
            remote_model_id=model,
            adapter_family=adapter_family,
        )
        with engine.begin() as connection:
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            module.upgrade()
            typed_blob = connection.execute(
                sa.text("SELECT type, blob FROM checkpoint_blobs")
            ).one()
            decoded = JsonPlusSerializer().loads_typed(
                (typed_blob.type, bytes(typed_blob.blob))
            )

        compact = decoded[0].response_metadata["math_reader_model_execution_ref"]
        assert compact["model_id"] is None
        assert compact["emergency"] is None
        assert compact["historical_environment"] == {
            "legacy_provider_id": str(provider_id),
            "remote_model_id": model,
        }
        assert "base_url" not in compact["historical_environment"]
    finally:
        engine.dispose()


def _create_legacy_registry_schema(engine: sa.Engine) -> None:
    metadata = sa.MetaData()
    providers = sa.Table(
        "llm_providers",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("slug", sa.String(64), nullable=False, unique=True),
        sa.Column("display_name", sa.String(128), nullable=False),
        sa.Column("adapter_family", sa.String(64), nullable=False),
        sa.Column("default_base_url", sa.String(2048)),
        sa.Column("discovery_capability", sa.String(32), nullable=False),
        sa.Column("catalog_refreshed_at", sa.DateTime(timezone=True)),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    sa.Table(
        "llm_provider_connections",
        metadata,
        sa.Column(
            "provider_id",
            sa.Uuid(),
            sa.ForeignKey(providers.c.id, ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("base_url_override", sa.String(2048)),
        sa.Column("authentication_kind", sa.String(64), nullable=False),
        sa.Column("secret_json", sa.JSON(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    models = sa.Table(
        "llm_provider_models",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "provider_id",
            sa.Uuid(),
            sa.ForeignKey(providers.c.id, ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("remote_model_id", sa.String(512), nullable=False),
        sa.Column("display_name", sa.String(512), nullable=False),
        sa.Column("capability_hints", sa.JSON(), nullable=False),
        sa.Column("context_limit", sa.Integer()),
        sa.Column("output_limit", sa.Integer()),
        sa.Column("discovery_source", sa.String(32), nullable=False),
        sa.Column("discovered_at", sa.DateTime(timezone=True)),
        sa.Column("available", sa.Boolean(), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True)),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    sa.Index("ix_llm_provider_models_provider_id", models.c.provider_id)
    sa.Table(
        "llm_task_selections",
        metadata,
        sa.Column("task_kind", sa.String(64), primary_key=True),
        sa.Column("provider_id", sa.Uuid(), nullable=False),
        sa.Column("model_id", sa.Uuid(), nullable=False),
        sa.Column("options_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], [models.c.id], ondelete="RESTRICT"),
    )
    metadata.create_all(engine)


def _create_document_status_fixture(
    engine: sa.Engine,
    *,
    statuses: tuple[str, ...],
) -> None:
    metadata = sa.MetaData()
    documents = sa.Table(
        "documents",
        metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("status", sa.String(64), nullable=False),
    )
    metadata.create_all(engine)
    if statuses:
        with engine.begin() as connection:
            connection.execute(
                documents.insert(),
                [
                    {"id": index, "status": status}
                    for index, status in enumerate(statuses, start=1)
                ],
            )


def _seed_legacy_registry(engine: sa.Engine) -> tuple[UUID, UUID]:
    metadata = sa.MetaData()
    metadata.reflect(
        engine,
        only=[
            "llm_providers",
            "llm_provider_connections",
            "llm_provider_models",
            "llm_task_selections",
        ],
    )
    providers = metadata.tables["llm_providers"]
    connections = metadata.tables["llm_provider_connections"]
    models = metadata.tables["llm_provider_models"]
    selections = metadata.tables["llm_task_selections"]
    now = datetime.now(UTC)
    model_id = uuid4()
    with engine.begin() as connection:
        provider_id = uuid4()
        connection.execute(
            providers.insert().values(
                id=provider_id.hex,
                slug="openai",
                display_name="OpenAI",
                adapter_family="openai",
                default_base_url="https://api.openai.com/v1",
                discovery_capability="remote",
                catalog_refreshed_at=None,
                enabled=True,
                created_at=now,
                updated_at=now,
            )
        )
        connection.execute(
            connections.insert().values(
                provider_id=provider_id.hex,
                base_url_override=None,
                authentication_kind="api_key",
                secret_json={"api_key": "legacy-provider-secret"},
                enabled=True,
                created_at=now,
                updated_at=now,
            )
        )
        connection.execute(
            models.insert().values(
                id=model_id.hex,
                provider_id=provider_id.hex,
                remote_model_id="legacy-model",
                display_name="Legacy model",
                capability_hints={},
                context_limit=None,
                output_limit=None,
                discovery_source="manual",
                discovered_at=None,
                available=True,
                last_seen_at=now,
                enabled=True,
                created_at=now,
                updated_at=now,
            )
        )
        connection.execute(
            selections.insert().values(
                task_kind="agent_chat",
                provider_id=provider_id.hex,
                model_id=model_id.hex,
                options_json={"reasoning_effort": "high"},
                created_at=now,
                updated_at=now,
            )
        )
    return provider_id, model_id


def _seed_legacy_checkpoint(
    engine: sa.Engine,
    *,
    provider_id: UUID,
    model_id: UUID,
    remote_model_id: str = "legacy-model",
    adapter_family: str = "openai",
) -> None:
    metadata = sa.MetaData()
    blobs = sa.Table(
        "checkpoint_blobs",
        metadata,
        sa.Column("thread_id", sa.Text(), primary_key=True),
        sa.Column("checkpoint_ns", sa.Text(), primary_key=True),
        sa.Column("channel", sa.Text(), primary_key=True),
        sa.Column("version", sa.Text(), primary_key=True),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column("blob", sa.LargeBinary()),
    )
    writes = sa.Table(
        "checkpoint_writes",
        metadata,
        sa.Column("thread_id", sa.Text(), primary_key=True),
        sa.Column("checkpoint_ns", sa.Text(), primary_key=True),
        sa.Column("checkpoint_id", sa.Text(), primary_key=True),
        sa.Column("task_id", sa.Text(), primary_key=True),
        sa.Column("idx", sa.Integer(), primary_key=True),
        sa.Column("type", sa.Text()),
        sa.Column("blob", sa.LargeBinary(), nullable=False),
    )
    metadata.create_all(engine)
    legacy_ref = {
        "schema_version": 2,
        "provider_id": str(provider_id),
        "model_id": str(model_id),
        "remote_model_id": remote_model_id,
        "adapter_family": adapter_family,
        "compatibility_version": None,
        "reasoning_mode": None,
        "compatibility": _compatibility(adapter_family=adapter_family),
    }
    legacy_snapshot = {
        "version": 3,
        "frozen_model_context": "",
        "selections": [],
        "project_documents_added": [],
        "project_documents_changed": [],
        "mentioned_statements": None,
        "emitted_reading_position": None,
        "last_announced_reading_position": None,
        "requested_model_route": legacy_ref,
    }
    value_type, blob = JsonPlusSerializer().dumps_typed(
        [
            AIMessage(
                content="legacy",
                response_metadata={
                    "math_reader_model_execution_ref": legacy_ref,
                },
            ),
            legacy_snapshot,
        ]
    )
    with engine.begin() as connection:
        connection.execute(
            blobs.insert().values(
                thread_id="pdf-chat:test-thread",
                checkpoint_ns="",
                channel="messages",
                version="1",
                type=value_type,
                blob=blob,
            )
        )
        write_type, write_blob = JsonPlusSerializer().dumps_typed(
            AIMessage(
                content="pending legacy handoff",
                response_metadata={
                    "math_reader_model_execution_ref": legacy_ref,
                },
            )
        )
        connection.execute(
            writes.insert().values(
                thread_id="pdf-chat:test-thread",
                checkpoint_ns="",
                checkpoint_id="checkpoint-1",
                task_id="task-1",
                idx=0,
                type=write_type,
                blob=write_blob,
            )
        )


def _compatibility(*, adapter_family: str = "openai") -> dict[str, object]:
    return {
        "adapter_family": adapter_family,
        "adapter_version": 2,
        "reasoning_effort": "high",
        "thinking_mode": None,
        "preserve_thinking": False,
    }


def test_migration_encrypts_legacy_api_key_without_rendering_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    monkeypatch.setenv(
        "LLM_SECRET_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii")
    )
    plaintext = "migration-provider-secret"
    cipher = module._fernet()  # noqa: SLF001

    encrypted = module._encrypt_api_key(cipher, plaintext)  # noqa: SLF001

    assert encrypted.startswith("fernet:v1:")
    assert plaintext not in encrypted
    assert module._decrypt_api_key(cipher, encrypted) == plaintext  # noqa: SLF001


def test_migration_secret_failures_are_fail_closed_and_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    plaintext = "migration-provider-secret"
    first = Fernet.generate_key().decode("ascii")
    monkeypatch.setenv("LLM_SECRET_ENCRYPTION_KEY", first)
    encrypted = module._encrypt_api_key(module._fernet(), plaintext)  # noqa: SLF001

    monkeypatch.setenv(
        "LLM_SECRET_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii")
    )
    with pytest.raises(RuntimeError, match="cannot be decrypted") as captured:
        module._decrypt_api_key(module._fernet(), encrypted)  # noqa: SLF001

    assert plaintext not in repr(captured.value)
    assert encrypted not in repr(captured.value)


def test_migration_requires_provisioned_encryption_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    monkeypatch.delenv("LLM_SECRET_ENCRYPTION_KEY", raising=False)

    with pytest.raises(RuntimeError, match="not provisioned"):
        module._fernet()  # noqa: SLF001


def test_migration_encryption_key_uses_settings_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    settings_type = module.Settings
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"LLM_SECRET_ENCRYPTION_KEY={Fernet.generate_key().decode('ascii')}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LLM_SECRET_ENCRYPTION_KEY", raising=False)
    monkeypatch.setattr(
        module,
        "Settings",
        lambda: settings_type(_env_file=env_file),
    )

    assert isinstance(module._fernet(), Fernet)  # noqa: SLF001


@pytest.mark.parametrize(
    ("statement", "parameters", "diagnostic"),
    [
        (
            "UPDATE llm_providers SET slug = :value",
            {"value": " openai"},
            "invalid slug",
        ),
        (
            "UPDATE llm_providers SET adapter_family = :value",
            {"value": "openai "},
            "invalid adapter family",
        ),
        (
            "UPDATE llm_provider_models SET remote_model_id = :value",
            {"value": " legacy-model"},
            "invalid remote model id",
        ),
        (
            "UPDATE llm_providers SET default_base_url = :value",
            {"value": "https://api.openai.com/v1?secret=hidden"},
            "immutable base URL",
        ),
    ],
    ids=("provider-slug", "adapter-family", "remote-model-id", "base-url"),
)
def test_migration_rejects_noncanonical_route_facts_with_identity_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    statement: str,
    parameters: dict[str, str],
    diagnostic: str,
) -> None:
    monkeypatch.setenv(
        "LLM_SECRET_ENCRYPTION_KEY", Fernet.generate_key().decode("ascii")
    )
    monkeypatch.setenv("APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION", "drained")
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'invalid-route.sqlite3'}")
    try:
        _create_legacy_registry_schema(engine)
        _seed_legacy_registry(engine)
        with engine.begin() as connection:
            connection.execute(sa.text(statement), parameters)
            module = load_migration_module("0089_immutable_model_routes.py")
            module.op = Operations(MigrationContext.configure(connection))
            with pytest.raises(RuntimeError, match=diagnostic) as captured:
                module.upgrade()
        assert "legacy-provider-secret" not in str(captured.value)
        assert "hidden" not in str(captured.value)
    finally:
        engine.dispose()


def test_migration_rejects_untyped_selection_options_with_identity_only() -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    with pytest.raises(RuntimeError) as captured:
        module._reasoning_effort(  # noqa: SLF001
            {"reasoning_effort": "high", "private": "must-not-render"},
            identity="agent_chat",
        )

    rendered = str(captured.value)
    assert "agent_chat" in rendered
    assert "must-not-render" not in rendered


def test_migration_rejects_non_integer_checkpoint_schema_version_identity_only() -> (
    None
):
    module = load_migration_module("0089_immutable_model_routes.py")
    raw = {
        "schema_version": True,
        "provider_id": str(uuid4()),
        "model_id": str(uuid4()),
        "remote_model_id": "do-not-render-model",
        "adapter_family": "openai",
        "compatibility_version": None,
        "reasoning_mode": None,
        "compatibility": _compatibility(),
    }

    with pytest.raises(RuntimeError, match="checkpoint-safe-id") as captured:
        module._compact_checkpoint_ref(  # noqa: SLF001
            raw,
            model_by_id={},
            checkpoint_identity="checkpoint-safe-id",
        )

    assert "do-not-render-model" not in str(captured.value)


def test_migration_rejects_historical_environment_with_unrelated_model_uuid() -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    raw = {
        "schema_version": 2,
        "provider_id": str(uuid4()),
        "model_id": str(uuid4()),
        "remote_model_id": "do-not-render-model",
        "adapter_family": "openai",
        "compatibility_version": None,
        "reasoning_mode": None,
        "compatibility": _compatibility(),
    }

    with pytest.raises(RuntimeError, match="legacy environment identity") as captured:
        module._compact_checkpoint_ref(  # noqa: SLF001
            raw,
            model_by_id={},
            checkpoint_identity="checkpoint-safe-id",
        )

    assert "checkpoint-safe-id" in str(captured.value)
    assert "do-not-render-model" not in str(captured.value)


@pytest.mark.parametrize(
    "adapter_family",
    [7, "", "x" * 65],
    ids=["numeric", "blank", "oversized"],
)
def test_migration_rejects_invalid_historical_environment_adapter_identity_only(
    adapter_family: object,
) -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    provider_id = uuid4()
    remote_model_id = "do-not-render-model"
    raw = {
        "schema_version": 2,
        "provider_id": str(provider_id),
        "model_id": str(uuid5(provider_id, f"model:{remote_model_id}")),
        "remote_model_id": remote_model_id,
        "adapter_family": adapter_family,
        "compatibility_version": None,
        "reasoning_mode": None,
        "compatibility": _compatibility(),
    }

    with pytest.raises(RuntimeError, match="checkpoint-safe-id") as captured:
        module._compact_checkpoint_ref(  # noqa: SLF001
            raw,
            model_by_id={},
            checkpoint_identity="checkpoint-safe-id",
        )

    diagnostic = str(captured.value)
    assert diagnostic == (
        "checkpoint value checkpoint-safe-id has invalid adapter family"
    )
    assert remote_model_id not in diagnostic


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reasoning_effort", ["high"]),
        ("thinking_mode", 1),
        ("preserve_thinking", 1),
    ],
)
def test_migration_rejects_non_scalar_checkpoint_compatibility_identity_only(
    field: str,
    value: object,
) -> None:
    module = load_migration_module("0089_immutable_model_routes.py")
    compatibility = _compatibility()
    compatibility[field] = value

    with pytest.raises(RuntimeError, match="checkpoint-safe-id"):
        module._checkpoint_compatibility(  # noqa: SLF001
            compatibility,
            adapter_family="openai",
            checkpoint_identity="checkpoint-safe-id",
        )
