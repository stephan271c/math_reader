"""replace processing caches and config handoffs with temporary checkpoints

Revision ID: 0085_processing_checkpoints
Revises: 0084_external_source_snapshot
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import json

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0085_processing_checkpoints"
down_revision = "0084_external_source_snapshot"
branch_labels = None
depends_on = None


_ACTIVE_EXTRACTION_STATUSES = {"statements_pending", "statement_failed"}
_ACTIVE_TEX_STATUSES = {
    "ocr_pending",
    "ocr_ready",
    "statements_pending",
    "statement_failed",
}
_EXTRACTION_CHECKPOINT_SCHEMA_VERSION = 3
_EXTRACTION_PROMPT_SHA256 = (
    "4795a2bab75294049cb5e84f2b32882ddf64ad6230481ca7621620271e7f50bb"
)


def upgrade() -> None:
    connection = op.get_bind()
    json_type = _json_type(connection.dialect.name)
    metadata = sa.MetaData()
    documents = sa.Table("documents", metadata, autoload_with=connection)
    artifacts = sa.Table("document_artifacts", metadata, autoload_with=connection)
    configs = sa.Table(
        "extraction_pipeline_configs", metadata, autoload_with=connection
    )
    old_parts = sa.Table(
        "document_statement_extraction_parts", metadata, autoload_with=connection
    )

    op.create_table(
        "document_statement_extraction_parts_v2",
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("pipeline_generation_id", sa.Uuid(), primary_key=True),
        sa.Column("chunk_id", sa.String(64), primary_key=True),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("normalized_result_json", json_type, nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    new_parts = sa.Table(
        "document_statement_extraction_parts_v2",
        sa.MetaData(),
        autoload_with=connection,
    )
    compatible_run_keys = _compatible_active_run_keys(
        connection,
        documents=documents,
        artifacts=artifacts,
        configs=configs,
        parts=old_parts,
    )
    expires_at = datetime.now(UTC) + timedelta(hours=24)
    rows = connection.execute(
        sa.select(
            old_parts.c.document_id,
            old_parts.c.run_key,
            old_parts.c.chunk_id,
            old_parts.c.source_start,
            old_parts.c.source_end,
            old_parts.c.payload_json,
            documents.c.pipeline_generation_id,
            documents.c.status,
            artifacts.c.ocr_markdown,
        )
        .join(documents, documents.c.id == old_parts.c.document_id)
        .outerjoin(artifacts, artifacts.c.document_id == old_parts.c.document_id)
    ).mappings()
    for row in rows:
        if (
            row["status"] not in _ACTIVE_EXTRACTION_STATUSES
            or compatible_run_keys.get(row["document_id"]) != row["run_key"]
        ):
            continue
        markdown = row["ocr_markdown"]
        start = row["source_start"]
        end = row["source_end"]
        payload = row["payload_json"]
        if (
            not isinstance(markdown, str)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end < start
            or end > len(markdown)
            or not isinstance(payload, dict)
            or not isinstance(payload.get("response"), list)
        ):
            continue
        fingerprint = _checkpoint_fingerprint(
            config_fingerprint=row["run_key"],
            chunk_text=markdown[start:end],
            source_start=start,
            source_end=end,
        )
        connection.execute(
            new_parts.insert().values(
                document_id=row["document_id"],
                pipeline_generation_id=row["pipeline_generation_id"],
                chunk_id=row["chunk_id"],
                input_fingerprint=fingerprint,
                normalized_result_json={"response": payload["response"]},
                expires_at=expires_at,
            )
        )

    op.drop_table("document_statement_extraction_parts")
    op.rename_table(
        "document_statement_extraction_parts_v2",
        "document_statement_extraction_parts",
    )
    op.create_index(
        "ix_document_statement_extraction_parts_expiry",
        "document_statement_extraction_parts",
        ["expires_at"],
    )

    op.create_table(
        "document_tex_source_checkpoints",
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("pipeline_generation_id", sa.Uuid(), primary_key=True),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("source_archive", sa.LargeBinary(), nullable=False),
        sa.Column("source_magic_type", sa.String(32), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_document_tex_source_checkpoints_expiry",
        "document_tex_source_checkpoints",
        ["expires_at"],
    )
    _copy_active_tex_inputs(connection, expires_at=expires_at)

    op.drop_table("extraction_pipeline_configs")
    _compact_document_progress(connection, documents)


def downgrade() -> None:
    connection = op.get_bind()
    json_type = _json_type(connection.dialect.name)
    metadata = sa.MetaData()
    parts = sa.Table(
        "document_statement_extraction_parts", metadata, autoload_with=connection
    )
    rows = list(connection.execute(sa.select(parts)).mappings())

    op.drop_index(
        "ix_document_statement_extraction_parts_expiry",
        table_name="document_statement_extraction_parts",
    )
    op.drop_table("document_statement_extraction_parts")
    op.create_table(
        "document_statement_extraction_parts",
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("run_key", sa.String(64), primary_key=True),
        sa.Column("chunk_id", sa.String(64), primary_key=True),
        sa.Column("source_start", sa.Integer(), nullable=False),
        sa.Column("source_end", sa.Integer(), nullable=False),
        sa.Column("payload_json", json_type, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()
        ),
    )
    op.create_index(
        "ix_document_statement_extraction_parts_document_run",
        "document_statement_extraction_parts",
        ["document_id", "run_key"],
    )
    restored = sa.Table(
        "document_statement_extraction_parts",
        sa.MetaData(),
        autoload_with=connection,
    )
    for row in rows:
        connection.execute(
            restored.insert().values(
                document_id=row["document_id"],
                run_key=row["input_fingerprint"],
                chunk_id=row["chunk_id"],
                source_start=0,
                source_end=0,
                payload_json={
                    "source_file": f"{row['chunk_id']}.md",
                    "model": "checkpoint",
                    "usage": {},
                    "finish_reason": None,
                    "reasoning": [],
                    "raw_response_chars": 0,
                    "response": row["normalized_result_json"]["response"],
                },
            )
        )

    op.drop_index(
        "ix_document_tex_source_checkpoints_expiry",
        table_name="document_tex_source_checkpoints",
    )
    op.drop_table("document_tex_source_checkpoints")
    _recreate_extraction_pipeline_configs()


def _copy_active_tex_inputs(connection, *, expires_at: datetime) -> None:
    inspector = sa.inspect(connection)
    if "arxiv_document_sources" not in inspector.get_table_names():
        return
    metadata = sa.MetaData()
    documents = sa.Table("documents", metadata, autoload_with=connection)
    sources = sa.Table("arxiv_document_sources", metadata, autoload_with=connection)
    checkpoints = sa.Table(
        "document_tex_source_checkpoints", metadata, autoload_with=connection
    )
    rows = connection.execute(
        sa.select(
            sources.c.document_id,
            sources.c.source_archive,
            sources.c.source_magic_type,
            sources.c.source_sha256,
            documents.c.pipeline_generation_id,
            documents.c.status,
        ).join(documents, documents.c.id == sources.c.document_id)
    ).mappings()
    for row in rows:
        raw_archive = row["source_archive"]
        archive = (
            bytes(raw_archive)
            if isinstance(raw_archive, (bytes, bytearray, memoryview))
            else None
        )
        magic_type = row["source_magic_type"]
        if (
            row["status"] not in _ACTIVE_TEX_STATUSES
            or not archive
            or magic_type is None
        ):
            continue
        archive_sha = row["source_sha256"] or hashlib.sha256(archive).hexdigest()
        fingerprint = _canonical_sha256(
            {"source_sha256": archive_sha, "source_magic_type": str(magic_type)}
        )
        connection.execute(
            checkpoints.insert().values(
                document_id=row["document_id"],
                pipeline_generation_id=row["pipeline_generation_id"],
                input_fingerprint=fingerprint,
                source_archive=archive,
                source_magic_type=str(magic_type),
                expires_at=expires_at,
            )
        )


def _compatible_active_run_keys(
    connection,
    *,
    documents: sa.Table,
    artifacts: sa.Table,
    configs: sa.Table,
    parts: sa.Table,
) -> dict[object, str]:
    """Return one provable live config fingerprint per active document.

    Multiple consumed handoffs are ambiguous because the legacy chunk table did
    not record which handoff owned a row. Explicit environment handoffs created
    no config row, so they may promote one and only one legacy run fingerprint.
    """

    candidates: dict[object, set[str]] = {}
    rows = connection.execute(
        sa.select(
            configs.c.document_id,
            configs.c.provider,
            configs.c.model,
            configs.c.base_url,
            configs.c.chunk_limit,
            configs.c.reasoning_effort,
            documents.c.status,
            artifacts.c.ocr_markdown,
        )
        .join(documents, documents.c.id == configs.c.document_id)
        .join(artifacts, artifacts.c.document_id == configs.c.document_id)
        .where(configs.c.consumed_at.is_not(None))
    ).mappings()
    for row in rows:
        if row["status"] not in _ACTIVE_EXTRACTION_STATUSES:
            continue
        run_key = _legacy_run_key_for_config(dict(row))
        if run_key is None:
            continue
        candidates.setdefault(row["document_id"], set()).add(run_key)
    configured_document_ids = set(candidates)
    environment_candidates: dict[object, set[str]] = {}
    rows = connection.execute(
        sa.select(parts.c.document_id, parts.c.run_key, documents.c.status).join(
            documents, documents.c.id == parts.c.document_id
        )
    ).mappings()
    for row in rows:
        document_id = row["document_id"]
        run_key = row["run_key"]
        if (
            document_id in configured_document_ids
            or row["status"] not in _ACTIVE_EXTRACTION_STATUSES
            or not _is_canonical_sha256(run_key)
        ):
            continue
        environment_candidates.setdefault(document_id, set()).add(run_key)
    return {
        **_unambiguous_run_keys(candidates),
        **_unambiguous_run_keys(environment_candidates),
    }


def _unambiguous_run_keys(
    candidates: dict[object, set[str]],
) -> dict[object, str]:
    return {
        document_id: next(iter(run_keys))
        for document_id, run_keys in candidates.items()
        if len(run_keys) == 1
    }


def _legacy_run_key_for_config(config: dict[str, object]) -> str | None:
    markdown = config.get("ocr_markdown")
    provider = config.get("provider")
    model = config.get("model")
    base_url = config.get("base_url")
    chunk_limit = config.get("chunk_limit")
    reasoning_effort = config.get("reasoning_effort")
    if (
        not isinstance(markdown, str)
        or not isinstance(provider, str)
        or not isinstance(model, str)
        or not isinstance(base_url, str)
        or not isinstance(chunk_limit, int)
        or isinstance(chunk_limit, bool)
        or chunk_limit <= 0
        or (reasoning_effort is not None and not isinstance(reasoning_effort, str))
    ):
        return None
    return _canonical_sha256(
        {
            "schema_version": _EXTRACTION_CHECKPOINT_SCHEMA_VERSION,
            "ocr_markdown_sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
            "chunk_limit": chunk_limit,
            "prompt_sha256": _EXTRACTION_PROMPT_SHA256,
            "provider": "llm",
            "custom_llm_provider": provider,
            "model": model,
            "base_url": base_url,
            "reasoning_effort": reasoning_effort,
        }
    )


def _compact_document_progress(connection, documents: sa.Table) -> None:
    rows = connection.execute(
        sa.select(documents.c.id, documents.c.processing_progress_json).where(
            documents.c.processing_progress_json.is_not(None)
        )
    ).mappings()
    for row in rows:
        value = row["processing_progress_json"]
        compact = None
        if isinstance(value, dict):
            phase = value.get("phase")
            completed = value.get("completed")
            total = value.get("total")
            if (
                phase in {"statement_extraction", "embedding", "ocr"}
                and isinstance(completed, int)
                and not isinstance(completed, bool)
                and completed >= 0
                and (
                    total is None
                    or (
                        isinstance(total, int)
                        and not isinstance(total, bool)
                        and total >= 0
                    )
                )
            ):
                compact = {"phase": phase, "completed": completed, "total": total}
        connection.execute(
            documents.update()
            .where(documents.c.id == row["id"])
            .values(processing_progress_json=compact)
        )


def _checkpoint_fingerprint(
    *, config_fingerprint: str, chunk_text: str, source_start: int, source_end: int
) -> str:
    return _canonical_sha256(
        {
            "schema_version": 1,
            "chunk_text": chunk_text,
            "source_start": source_start,
            "source_end": source_end,
            "extraction_config_fingerprint": config_fingerprint,
        }
    )


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_canonical_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _json_type(dialect_name: str) -> sa.types.TypeEngine:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _recreate_extraction_pipeline_configs() -> None:
    op.create_table(
        "extraction_pipeline_configs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("provider_id", sa.Uuid(), nullable=True),
        sa.Column("model_id", sa.Uuid(), nullable=True),
        sa.Column("api_key", sa.Text(), nullable=True),
        sa.Column("model", sa.String(255), nullable=False),
        sa.Column("provider", sa.String(128), nullable=False),
        sa.Column("base_url", sa.Text(), nullable=False),
        sa.Column("chunk_limit", sa.Integer(), nullable=False),
        sa.Column("reasoning_effort", sa.String(32), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now()
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_extraction_pipeline_configs_document_id",
        "extraction_pipeline_configs",
        ["document_id"],
    )
    op.create_index(
        "ix_extraction_pipeline_configs_expires_at",
        "extraction_pipeline_configs",
        ["expires_at"],
    )
