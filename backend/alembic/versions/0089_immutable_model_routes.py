"""make one immutable model id the normal LLM execution reference

Revision ID: 0089_immutable_model_routes
Revises: 0088_compact_rag
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import hashlib
import json
from urllib.parse import urlsplit
from uuid import UUID, uuid5

from alembic import op
from cryptography.fernet import Fernet, InvalidToken
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.core.config import Settings


revision = "0089_immutable_model_routes"
down_revision = "0088_compact_rag"
branch_labels = None
depends_on = None


_REASONING_EFFORTS = frozenset(
    {"default", "none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
_TASK_KINDS = ("agent_chat", "statement_extraction", "subagent_default")
_CIPHERTEXT_PREFIX = "fernet:v1:"
_MODEL_EXECUTION_REF_KEY = "math_reader_model_execution_ref"


def upgrade() -> None:
    connection = op.get_bind()
    settings = Settings()
    _require_legacy_handoff_disposition(connection, settings=settings)
    metadata = sa.MetaData()
    providers = sa.Table("llm_providers", metadata, autoload_with=connection)
    connections = sa.Table(
        "llm_provider_connections", metadata, autoload_with=connection
    )
    models = sa.Table("llm_provider_models", metadata, autoload_with=connection)
    selections = sa.Table("llm_task_selections", metadata, autoload_with=connection)

    provider_rows = {
        row["id"]: row for row in connection.execute(sa.select(providers)).mappings()
    }
    connection_rows = {
        row["provider_id"]: row
        for row in connection.execute(sa.select(connections)).mappings()
    }
    model_rows = list(connection.execute(sa.select(models)).mappings())
    model_by_id = {row["id"]: row for row in model_rows}
    selection_rows = list(connection.execute(sa.select(selections)).mappings())

    frozen_models: list[dict[str, object]] = []
    for row in model_rows:
        provider = provider_rows.get(row["provider_id"])
        provider_connection = connection_rows.get(row["provider_id"])
        if provider is None:
            _abort("model", row["id"], "references a missing provider")
        if not isinstance(provider["enabled"], bool):
            _abort("provider", row["provider_id"], "has invalid lifecycle state")
        provider_slug = _strict_identity(
            provider["slug"],
            kind="provider",
            identity=row["provider_id"],
            field="slug",
            limit=64,
        )
        adapter_family = _strict_identity(
            provider["adapter_family"],
            kind="provider",
            identity=row["provider_id"],
            field="adapter family",
            limit=64,
        )
        remote_model_id = _strict_identity(
            row["remote_model_id"],
            kind="model",
            identity=row["id"],
            field="remote model id",
            limit=512,
        )
        base_url = _effective_base_url(provider, provider_connection)
        if base_url is None:
            _abort("model", row["id"], "has no admissible immutable base URL")
        capability_hints = row["capability_hints"]
        if not isinstance(capability_hints, Mapping):
            _abort("model", row["id"], "has invalid capability facts")
        frozen_models.append(
            {
                "id": row["id"],
                "provider_id": row["provider_id"],
                "route_fingerprint": _model_route_fingerprint(
                    provider_slug=provider_slug,
                    adapter_family=adapter_family,
                    base_url=base_url,
                    remote_model_id=remote_model_id,
                    capability_hints=capability_hints,
                    context_limit=row["context_limit"],
                    output_limit=row["output_limit"],
                    identity=row["id"],
                ),
                "remote_model_id": remote_model_id,
                "provider_slug": provider_slug,
                "adapter_family": adapter_family,
                "base_url": base_url,
                "display_name": row["display_name"],
                "capability_hints": dict(capability_hints),
                "context_limit": row["context_limit"],
                "output_limit": row["output_limit"],
                "discovery_source": row["discovery_source"],
                "available": bool(
                    provider["enabled"] and row["enabled"] and row["available"]
                ),
            }
        )

    typed_selections: list[dict[str, object]] = []
    for row in selection_rows:
        if row["task_kind"] not in _TASK_KINDS:
            _abort("task selection", row["task_kind"], "has invalid task kind")
        model = model_by_id.get(row["model_id"])
        if model is None or model["provider_id"] != row["provider_id"]:
            _abort(
                "task selection", row["task_kind"], "has contradictory model identity"
            )
        reasoning_effort = _reasoning_effort(
            row["options_json"], identity=row["task_kind"]
        )
        typed_selections.append(
            {
                "task_kind": row["task_kind"],
                "model_id": row["model_id"],
                "reasoning_effort": reasoning_effort,
            }
        )

    selected_task_kinds = {str(row["task_kind"]) for row in typed_selections}
    task_authorities = [
        {
            "task_kind": task_kind,
            "mode": ("registry" if task_kind in selected_task_kinds else "environment"),
        }
        for task_kind in _TASK_KINDS
        if task_kind in selected_task_kinds
        or _environment_task_is_configured(settings, task_kind)
    ]

    typed_connections: list[dict[str, object]] = []
    cipher = _fernet() if connection_rows else None
    for row in connection_rows.values():
        provider = provider_rows.get(row["provider_id"])
        if provider is None:
            _abort(
                "provider connection",
                row["provider_id"],
                "references a missing provider",
            )
        secret = row["secret_json"]
        override = row["base_url_override"]
        if override is not None and _strict_http_base_url(override) is None:
            _abort(
                "provider connection",
                row["provider_id"],
                "has invalid base URL",
            )
        if (
            row["authentication_kind"] != "api_key"
            or not isinstance(secret, Mapping)
            or set(secret) != {"api_key"}
            or not isinstance(secret.get("api_key"), str)
            or not secret["api_key"].strip()
        ):
            _abort(
                "provider connection",
                row["provider_id"],
                "has unsupported authentication material",
            )
        typed_connections.append(
            {
                "provider_id": row["provider_id"],
                "base_url_override": row["base_url_override"],
                "api_key_ciphertext": _encrypt_api_key(cipher, secret["api_key"]),
                "enabled": bool(row["enabled"] and provider["enabled"]),
            }
        )

    fingerprints: dict[str, object] = {}
    for row in frozen_models:
        fingerprint = str(row["route_fingerprint"])
        existing = fingerprints.get(fingerprint)
        if existing is not None:
            _abort(
                "model",
                row["id"],
                f"duplicates immutable route identity of model {existing}",
            )
        fingerprints[fingerprint] = row["id"]

    _rewrite_checkpoint_execution_refs(
        connection,
        frozen_models=frozen_models,
    )

    json_type = _json_type(connection.dialect.name)
    op.create_table(
        "llm_provider_connections_v2",
        sa.Column(
            "provider_id",
            sa.Uuid(),
            sa.ForeignKey("llm_providers.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("base_url_override", sa.String(2048), nullable=True),
        sa.Column("api_key_ciphertext", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.create_table(
        "llm_provider_models_v2",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("route_fingerprint", sa.String(64), nullable=False, unique=True),
        sa.Column(
            "provider_id",
            sa.Uuid(),
            sa.ForeignKey("llm_providers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("remote_model_id", sa.String(512), nullable=False),
        sa.Column("provider_slug", sa.String(64), nullable=False),
        sa.Column("adapter_family", sa.String(64), nullable=False),
        sa.Column("base_url", sa.String(2048), nullable=False),
        sa.Column("display_name", sa.String(512), nullable=False),
        sa.Column("capability_hints", json_type, nullable=False),
        sa.Column("context_limit", sa.Integer(), nullable=True),
        sa.Column("output_limit", sa.Integer(), nullable=True),
        sa.Column("discovery_source", sa.String(32), nullable=False),
        sa.Column("available", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.create_table(
        "llm_task_selections_v2",
        sa.Column("task_kind", sa.String(64), primary_key=True),
        sa.Column(
            "model_id",
            sa.Uuid(),
            sa.ForeignKey("llm_provider_models_v2.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("reasoning_effort", sa.String(32), nullable=True),
        sa.CheckConstraint(
            f"task_kind IN {repr(_TASK_KINDS)}",
            name="ck_llm_task_selections_task_kind",
        ),
        sa.CheckConstraint(
            "reasoning_effort IS NULL OR reasoning_effort IN "
            "('default', 'none', 'minimal', 'low', 'medium', 'high', "
            "'xhigh', 'max')",
            name="ck_llm_task_selections_reasoning_effort",
        ),
    )
    op.create_table(
        "llm_task_authorities",
        sa.Column("task_kind", sa.String(64), primary_key=True),
        sa.Column("mode", sa.String(32), nullable=False),
        sa.CheckConstraint(
            f"task_kind IN {repr(_TASK_KINDS)}",
            name="ck_llm_task_authorities_task_kind",
        ),
        sa.CheckConstraint(
            "mode IN ('registry', 'environment')",
            name="ck_llm_task_authorities_mode",
        ),
    )
    new_connections = sa.Table(
        "llm_provider_connections_v2", sa.MetaData(), autoload_with=connection
    )
    new_models = sa.Table(
        "llm_provider_models_v2", sa.MetaData(), autoload_with=connection
    )
    new_selections = sa.Table(
        "llm_task_selections_v2", sa.MetaData(), autoload_with=connection
    )
    new_authorities = sa.Table(
        "llm_task_authorities", sa.MetaData(), autoload_with=connection
    )
    if typed_connections:
        connection.execute(new_connections.insert(), typed_connections)
    if frozen_models:
        connection.execute(new_models.insert(), frozen_models)
    if typed_selections:
        connection.execute(new_selections.insert(), typed_selections)
    if task_authorities:
        connection.execute(new_authorities.insert(), task_authorities)

    op.drop_table("llm_task_selections")
    op.drop_index(
        "ix_llm_provider_models_provider_id", table_name="llm_provider_models"
    )
    op.drop_table("llm_provider_models")
    op.drop_table("llm_provider_connections")
    op.rename_table("llm_provider_connections_v2", "llm_provider_connections")
    op.rename_table("llm_provider_models_v2", "llm_provider_models")
    op.rename_table("llm_task_selections_v2", "llm_task_selections")
    op.create_index(
        "ix_llm_provider_models_provider_id", "llm_provider_models", ["provider_id"]
    )

    with op.batch_alter_table("llm_providers") as batch:
        batch.drop_column("updated_at")
        batch.drop_column("created_at")
        batch.drop_column("enabled")


def downgrade() -> None:
    raise RuntimeError(
        "0089_immutable_model_routes is irreversible because checkpoint and "
        "pending-write identities were compacted. Restore a pre-upgrade backup "
        "instead of downgrading."
    )


def _legacy_downgrade() -> None:
    """Unreachable schema sketch retained only for migration review context."""

    connection = op.get_bind()
    metadata = sa.MetaData()
    connections = sa.Table(
        "llm_provider_connections", metadata, autoload_with=connection
    )
    models = sa.Table("llm_provider_models", metadata, autoload_with=connection)
    selections = sa.Table("llm_task_selections", metadata, autoload_with=connection)
    op.drop_table("llm_task_authorities")
    now = datetime.now(UTC)

    seen_remote_ids: set[tuple[object, object]] = set()
    model_rows = list(connection.execute(sa.select(models)).mappings())
    for row in model_rows:
        key = (row["provider_id"], row["remote_model_id"])
        if key in seen_remote_ids:
            _abort("model", row["id"], "cannot be represented by the legacy identity")
        seen_remote_ids.add(key)

    with op.batch_alter_table("llm_providers") as batch:
        batch.add_column(
            sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true())
        )
        batch.add_column(
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            )
        )
        batch.add_column(
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            )
        )

    json_type = _json_type(connection.dialect.name)
    op.create_table(
        "llm_provider_connections_v1",
        sa.Column(
            "provider_id",
            sa.Uuid(),
            sa.ForeignKey("llm_providers.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("base_url_override", sa.String(2048), nullable=True),
        sa.Column("authentication_kind", sa.String(64), nullable=False),
        sa.Column("secret_json", json_type, nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_table(
        "llm_provider_models_v1",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "provider_id",
            sa.Uuid(),
            sa.ForeignKey("llm_providers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("remote_model_id", sa.String(512), nullable=False),
        sa.Column("display_name", sa.String(512), nullable=False),
        sa.Column("capability_hints", json_type, nullable=False),
        sa.Column("context_limit", sa.Integer(), nullable=True),
        sa.Column("output_limit", sa.Integer(), nullable=True),
        sa.Column("discovery_source", sa.String(32), nullable=False),
        sa.Column("discovered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("available", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "provider_id", "id", name="uq_llm_provider_models_provider_id_id"
        ),
        sa.UniqueConstraint(
            "provider_id",
            "remote_model_id",
            name="uq_llm_provider_models_remote_id",
        ),
    )
    op.create_table(
        "llm_task_selections_v1",
        sa.Column("task_kind", sa.String(64), primary_key=True),
        sa.Column("provider_id", sa.Uuid(), nullable=False),
        sa.Column("model_id", sa.Uuid(), nullable=False),
        sa.Column("options_json", json_type, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            f"task_kind IN {repr(_TASK_KINDS)}",
            name="ck_llm_task_selections_task_kind",
        ),
        sa.ForeignKeyConstraint(
            ["provider_id", "model_id"],
            ["llm_provider_models_v1.provider_id", "llm_provider_models_v1.id"],
            ondelete="RESTRICT",
        ),
    )
    old_connections = sa.Table(
        "llm_provider_connections_v1", sa.MetaData(), autoload_with=connection
    )
    old_models = sa.Table(
        "llm_provider_models_v1", sa.MetaData(), autoload_with=connection
    )
    old_selections = sa.Table(
        "llm_task_selections_v1", sa.MetaData(), autoload_with=connection
    )
    connection_rows = list(connection.execute(sa.select(connections)).mappings())
    cipher = _fernet() if connection_rows else None
    if connection_rows:
        connection.execute(
            old_connections.insert(),
            [
                {
                    "provider_id": row["provider_id"],
                    "base_url_override": row["base_url_override"],
                    "authentication_kind": "api_key",
                    "secret_json": {
                        "api_key": _decrypt_api_key(cipher, row["api_key_ciphertext"])
                    },
                    "enabled": row["enabled"],
                    "created_at": now,
                    "updated_at": now,
                }
                for row in connection_rows
            ],
        )
    if model_rows:
        connection.execute(
            old_models.insert(),
            [
                {
                    "id": row["id"],
                    "provider_id": row["provider_id"],
                    "remote_model_id": row["remote_model_id"],
                    "display_name": row["display_name"],
                    "capability_hints": row["capability_hints"],
                    "context_limit": row["context_limit"],
                    "output_limit": row["output_limit"],
                    "discovery_source": row["discovery_source"],
                    "discovered_at": None,
                    "available": row["available"],
                    "last_seen_at": now,
                    "enabled": True,
                    "created_at": now,
                    "updated_at": now,
                }
                for row in model_rows
            ],
        )
    model_provider_ids = {row["id"]: row["provider_id"] for row in model_rows}
    selection_rows = list(connection.execute(sa.select(selections)).mappings())
    if selection_rows:
        connection.execute(
            old_selections.insert(),
            [
                {
                    "task_kind": row["task_kind"],
                    "provider_id": model_provider_ids[row["model_id"]],
                    "model_id": row["model_id"],
                    "options_json": {"reasoning_effort": row["reasoning_effort"]},
                    "created_at": now,
                    "updated_at": now,
                }
                for row in selection_rows
            ],
        )

    op.drop_table("llm_task_selections")
    op.drop_index(
        "ix_llm_provider_models_provider_id", table_name="llm_provider_models"
    )
    op.drop_table("llm_provider_models")
    op.drop_table("llm_provider_connections")
    op.rename_table("llm_provider_connections_v1", "llm_provider_connections")
    op.rename_table("llm_provider_models_v1", "llm_provider_models")
    op.rename_table("llm_task_selections_v1", "llm_task_selections")
    op.create_index(
        "ix_llm_provider_models_provider_id", "llm_provider_models", ["provider_id"]
    )


def _reasoning_effort(value: object, *, identity: object) -> str | None:
    if not isinstance(value, Mapping) or set(value) - {"reasoning_effort"}:
        _abort("task selection", identity, "has unsupported options")
    reasoning = value.get("reasoning_effort")
    if reasoning is not None and (
        not isinstance(reasoning, str) or reasoning not in _REASONING_EFFORTS
    ):
        _abort("task selection", identity, "has invalid reasoning effort")
    return reasoning


def _require_legacy_handoff_disposition(
    connection: sa.engine.Connection,
    *,
    settings: Settings,
) -> None:
    """Block the cutover while broker-resident legacy payloads may be active."""

    inspector = sa.inspect(connection)
    table_names = set(inspector.get_table_names())
    active_count = 0
    if "documents" in table_names:
        document_columns = {
            column["name"] for column in inspector.get_columns("documents")
        }
        if "status" not in document_columns:
            raise RuntimeError(
                "0089 cannot audit legacy extraction work because the document "
                "schema is unsupported. No migration changes were applied."
            )
        documents = sa.table("documents", sa.column("status", sa.String()))
        active_count = int(
            connection.scalar(
                sa.select(sa.func.count())
                .select_from(documents)
                .where(documents.c.status.in_(("ocr_pending", "statements_pending")))
            )
            or 0
        )
    if active_count:
        raise RuntimeError(
            f"0089 found {active_count} active extraction document(s). Stop legacy "
            "API and worker processes, drain the math_reader.ocr queue to "
            "completion, and reconcile every pending document to a terminal state "
            "before rerunning the migration. No migration changes were applied."
        )

    schema_only_tables = {
        "alembic_version",
        "checkpoint_migrations",
        # The immutable provider manifest is seeded for fresh databases and
        # does not prove that an API or worker has ever published work.
        "llm_providers",
    }
    evidence_tables = sorted(table_names - schema_only_tables)
    evidence_rows = 0
    nonempty_stores = 0
    for table_name in evidence_tables:
        row_count = int(
            connection.scalar(
                sa.select(sa.func.count()).select_from(sa.table(table_name))
            )
            or 0
        )
        if row_count:
            evidence_rows += row_count
            nonempty_stores += 1
    if not evidence_rows:
        return
    if settings.app_extraction_legacy_handoff_disposition == "drained":
        return
    raise RuntimeError(
        f"0089 found {evidence_rows} persisted row(s) across {nonempty_stores} "
        "pre-cutover application store(s). Stop legacy API and worker processes, "
        "drain the math_reader.ocr queue to completion, and rerun the migration "
        "with APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION=drained. No migration "
        "changes were applied."
    )


def _effective_base_url(
    provider: Mapping[str, object],
    connection: Mapping[str, object] | None,
) -> str | None:
    candidate = (
        connection.get("base_url_override")
        if connection is not None and connection.get("base_url_override") is not None
        else provider.get("default_base_url")
    )
    return _strict_http_base_url(candidate)


def _strict_http_base_url(candidate: object) -> str | None:
    if (
        not isinstance(candidate, str)
        or not candidate
        or candidate != candidate.strip()
        or any(character.isspace() for character in candidate)
        or "\x00" in candidate
        or len(candidate) > 2048
    ):
        return None
    try:
        parsed = urlsplit(candidate)
        _ = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None
    return candidate


def _strict_identity(
    value: object,
    *,
    kind: str,
    identity: object,
    field: str,
    limit: int,
) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value) > limit
    ):
        _abort(kind, identity, f"has invalid {field}")
    return value


def _model_route_fingerprint(
    *,
    provider_slug: str,
    adapter_family: str,
    base_url: str,
    remote_model_id: str,
    capability_hints: object,
    context_limit: object,
    output_limit: object,
    identity: object,
) -> str:
    try:
        canonical = json.dumps(
            {
                "adapter_family": adapter_family,
                "base_url": base_url,
                "capability_hints": capability_hints,
                "context_limit": context_limit,
                "output_limit": output_limit,
                "provider_slug": provider_slug,
                "remote_model_id": remote_model_id,
            },
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"model {identity} has invalid capability facts") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _abort(kind: str, identity: object, reason: str) -> None:
    raise RuntimeError(f"{kind} {identity} {reason}")


def _fernet() -> Fernet:
    configured_key = Settings().llm_secret_encryption_key
    raw_key = None if configured_key is None else configured_key.get_secret_value()
    if not raw_key:
        raise RuntimeError("LLM secret encryption key is not provisioned.")
    try:
        return Fernet(raw_key.encode("ascii"))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("LLM secret encryption key is invalid.") from exc


def _environment_task_is_configured(settings: Settings, task_kind: str) -> bool:
    if task_kind == "statement_extraction":
        return all(
            (
                settings.app_extraction_llm_api_key,
                settings.app_extraction_llm_model,
                settings.app_extraction_llm_provider,
                settings.app_extraction_llm_base_url,
            )
        )
    return all(
        (
            settings.llm_api_key,
            settings.llm_model,
            settings.llm_provider,
            settings.llm_base_url,
        )
    )


def _encrypt_api_key(cipher: Fernet | None, api_key: str) -> str:
    if cipher is None:
        raise RuntimeError("LLM secret encryption key is not provisioned.")
    token = cipher.encrypt(api_key.encode("utf-8")).decode("ascii")
    return f"{_CIPHERTEXT_PREFIX}{token}"


def _decrypt_api_key(cipher: Fernet | None, ciphertext: object) -> str:
    if (
        cipher is None
        or not isinstance(ciphertext, str)
        or not ciphertext.startswith(_CIPHERTEXT_PREFIX)
    ):
        raise RuntimeError("Stored LLM API key cannot be decrypted.")
    token = ciphertext[len(_CIPHERTEXT_PREFIX) :]
    try:
        return cipher.decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("Stored LLM API key cannot be decrypted.") from exc


def _json_type(dialect_name: str) -> sa.types.TypeEngine:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _rewrite_checkpoint_execution_refs(
    connection: sa.engine.Connection,
    *,
    frozen_models: list[dict[str, object]],
) -> None:
    inspector = sa.inspect(connection)
    tables = set(inspector.get_table_names())
    checkpoint_tables = {"checkpoint_blobs", "checkpoint_writes"}
    present = checkpoint_tables & tables
    if not present:
        return
    if present != checkpoint_tables:
        raise RuntimeError("LangGraph checkpoint storage has an unsupported schema.")

    model_by_id = {str(UUID(str(row["id"]))): row for row in frozen_models}
    serializer = JsonPlusSerializer()
    blobs = sa.table(
        "checkpoint_blobs",
        sa.column("thread_id", sa.Text()),
        sa.column("checkpoint_ns", sa.Text()),
        sa.column("channel", sa.Text()),
        sa.column("version", sa.Text()),
        sa.column("type", sa.Text()),
        sa.column("blob", sa.LargeBinary()),
    )
    writes = sa.table(
        "checkpoint_writes",
        sa.column("thread_id", sa.Text()),
        sa.column("checkpoint_ns", sa.Text()),
        sa.column("checkpoint_id", sa.Text()),
        sa.column("task_id", sa.Text()),
        sa.column("idx", sa.Integer()),
        sa.column("type", sa.Text()),
        sa.column("blob", sa.LargeBinary()),
    )
    _rewrite_typed_checkpoint_rows(
        connection,
        serializer=serializer,
        table=blobs,
        identity_columns=("thread_id", "checkpoint_ns", "channel", "version"),
        model_by_id=model_by_id,
    )
    _rewrite_typed_checkpoint_rows(
        connection,
        serializer=serializer,
        table=writes,
        identity_columns=(
            "thread_id",
            "checkpoint_ns",
            "checkpoint_id",
            "task_id",
            "idx",
        ),
        model_by_id=model_by_id,
    )


def _rewrite_typed_checkpoint_rows(
    connection: sa.engine.Connection,
    *,
    serializer: JsonPlusSerializer,
    table: sa.TableClause,
    identity_columns: tuple[str, ...],
    model_by_id: dict[str, dict[str, object]],
) -> None:
    rows = connection.execute(sa.select(table)).mappings()
    for row in rows:
        raw_blob = row["blob"]
        if raw_blob is None:
            continue
        identity = "/".join(str(row[name]) for name in identity_columns)
        try:
            decoded = serializer.loads_typed((str(row["type"]), bytes(raw_blob)))
        except Exception as exc:
            raise RuntimeError(
                f"checkpoint value {identity} cannot be audited"
            ) from exc
        rewritten, changed = _rewrite_checkpoint_value(
            decoded,
            model_by_id=model_by_id,
            checkpoint_identity=identity,
        )
        if not changed:
            continue
        encoded_type, encoded_blob = serializer.dumps_typed(rewritten)
        predicate = sa.and_(*(table.c[name] == row[name] for name in identity_columns))
        connection.execute(
            table.update().where(predicate).values(type=encoded_type, blob=encoded_blob)
        )


def _rewrite_checkpoint_value(
    value: object,
    *,
    model_by_id: dict[str, dict[str, object]],
    checkpoint_identity: str,
) -> tuple[object, bool]:
    if isinstance(value, BaseMessage):
        metadata = dict(value.response_metadata)
        if _MODEL_EXECUTION_REF_KEY not in metadata:
            return value, False
        metadata[_MODEL_EXECUTION_REF_KEY] = _compact_checkpoint_ref(
            metadata[_MODEL_EXECUTION_REF_KEY],
            model_by_id=model_by_id,
            checkpoint_identity=checkpoint_identity,
        )
        return value.model_copy(update={"response_metadata": metadata}), True
    if isinstance(value, list):
        changed = False
        rewritten_items: list[object] = []
        for item in value:
            rewritten, item_changed = _rewrite_checkpoint_value(
                item,
                model_by_id=model_by_id,
                checkpoint_identity=checkpoint_identity,
            )
            changed = changed or item_changed
            rewritten_items.append(rewritten)
        return rewritten_items if changed else value, changed
    if isinstance(value, tuple):
        rewritten, changed = _rewrite_checkpoint_value(
            list(value),
            model_by_id=model_by_id,
            checkpoint_identity=checkpoint_identity,
        )
        return tuple(rewritten) if changed else value, changed
    if isinstance(value, Mapping):
        snapshot_version = value.get("version")
        snapshot_keys = {
            "version",
            "frozen_model_context",
            "selections",
            "project_documents_added",
            "project_documents_changed",
            "mentioned_statements",
            "emitted_reading_position",
            "last_announced_reading_position",
        }
        if (
            type(snapshot_version) is int
            and snapshot_version == 3
            and set(value) == snapshot_keys | {"requested_model_route"}
        ):
            requested = value["requested_model_route"]
            if requested is not None:
                _compact_checkpoint_ref(
                    requested,
                    model_by_id=model_by_id,
                    checkpoint_identity=checkpoint_identity,
                )
            return {
                key: (4 if key == "version" else item)
                for key, item in value.items()
                if key != "requested_model_route"
            }, True
        if (
            type(snapshot_version) is int
            and snapshot_version == 2
            and set(value) == snapshot_keys
        ):
            return {
                key: (4 if key == "version" else item) for key, item in value.items()
            }, True
        changed = False
        rewritten_mapping: dict[object, object] = {}
        for key, item in value.items():
            rewritten, item_changed = _rewrite_checkpoint_value(
                item,
                model_by_id=model_by_id,
                checkpoint_identity=checkpoint_identity,
            )
            changed = changed or item_changed
            rewritten_mapping[key] = rewritten
        return rewritten_mapping if changed else value, changed
    return value, False


def _compact_checkpoint_ref(
    value: object,
    *,
    model_by_id: dict[str, dict[str, object]],
    checkpoint_identity: str,
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has invalid model identity"
        )
    schema_version = value.get("schema_version")
    if type(schema_version) is not int or schema_version not in {1, 2}:
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has unsupported model identity"
        )
    expected_keys = {
        "schema_version",
        "provider_id",
        "model_id",
        "remote_model_id",
        "adapter_family",
        "compatibility_version",
        "reasoning_mode",
        "compatibility",
    }
    if set(value) != expected_keys:
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has invalid model identity"
        )
    adapter_family = _strict_identity(
        value["adapter_family"],
        kind="checkpoint value",
        identity=checkpoint_identity,
        field="adapter family",
        limit=64,
    )
    try:
        model_id = str(UUID(str(value["model_id"])))
        provider_id = str(UUID(str(value["provider_id"])))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has invalid model identity"
        ) from exc
    model = model_by_id.get(model_id)
    historical_environment: dict[str, str] | None = None
    if model is None:
        historical_environment = _legacy_environment_checkpoint_identity(
            value,
            provider_id=provider_id,
            model_id=model_id,
            checkpoint_identity=checkpoint_identity,
        )
    elif (
        str(UUID(str(model["provider_id"]))) != provider_id
        or model["remote_model_id"] != value["remote_model_id"]
        or model["adapter_family"] != adapter_family
    ):
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} contradicts model {model_id}"
        )
    if schema_version == 1:
        compatibility_version = value["compatibility_version"]
        if (
            value["compatibility"] is not None
            or (
                compatibility_version is not None
                and (
                    not isinstance(compatibility_version, int)
                    or isinstance(compatibility_version, bool)
                    or compatibility_version < 1
                    or compatibility_version > 65535
                )
            )
            or (
                value["reasoning_mode"] is not None
                and (
                    not isinstance(value["reasoning_mode"], str)
                    or not value["reasoning_mode"]
                    or len(value["reasoning_mode"]) > 64
                )
            )
        ):
            raise RuntimeError(
                f"checkpoint value {checkpoint_identity} has invalid compatibility"
            )
        compatibility: dict[str, object] = {
            "adapter_family": f"legacy_{adapter_family}"[:64],
            "adapter_version": compatibility_version or 1,
            "reasoning_effort": None,
            "thinking_mode": None,
            "preserve_thinking": False,
        }
    else:
        if (
            value["compatibility_version"] is not None
            or value["reasoning_mode"] is not None
        ):
            raise RuntimeError(
                f"checkpoint value {checkpoint_identity} has invalid compatibility"
            )
        compatibility = _checkpoint_compatibility(
            value["compatibility"],
            adapter_family=adapter_family,
            checkpoint_identity=checkpoint_identity,
        )
    return {
        "schema_version": 3,
        "model_id": None if historical_environment is not None else model_id,
        "emergency": None,
        "historical_environment": historical_environment,
        "compatibility": compatibility,
    }


def _checkpoint_compatibility(
    value: object,
    *,
    adapter_family: str,
    checkpoint_identity: str,
) -> dict[str, object]:
    expected = {
        "adapter_family",
        "adapter_version",
        "reasoning_effort",
        "thinking_mode",
        "preserve_thinking",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has invalid compatibility"
        )
    if value["adapter_family"] != adapter_family:
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has contradictory compatibility"
        )
    version = value["adapter_version"]
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version < 1
        or version > 65535
        or (
            value["thinking_mode"] is not None
            and not isinstance(value["thinking_mode"], str)
        )
        or value["thinking_mode"] not in {None, "enabled", "disabled"}
        or not isinstance(value["preserve_thinking"], bool)
    ):
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has invalid compatibility"
        )
    reasoning = value["reasoning_effort"]
    if reasoning is not None and (
        not isinstance(reasoning, str) or reasoning not in _REASONING_EFFORTS
    ):
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has invalid compatibility"
        )
    return dict(value)


def _legacy_environment_checkpoint_identity(
    value: Mapping[object, object],
    *,
    provider_id: str,
    model_id: str,
    checkpoint_identity: str,
) -> dict[str, str]:
    remote_model_id = value["remote_model_id"]
    if (
        not isinstance(remote_model_id, str)
        or not remote_model_id
        or remote_model_id != remote_model_id.strip()
        or len(remote_model_id) > 512
        or "\x00" in remote_model_id
    ):
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} has invalid model identity"
        )
    expected_model_id = uuid5(
        UUID(provider_id),
        f"model:{remote_model_id}",
    )
    if str(expected_model_id) != model_id:
        raise RuntimeError(
            f"checkpoint value {checkpoint_identity} contradicts its legacy "
            "environment identity"
        )
    return {
        "legacy_provider_id": provider_id,
        "remote_model_id": remote_model_id,
    }
