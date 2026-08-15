"""add resumable external-source sync and vector freshness

Revision ID: 0074_external_source_sync
Revises: 0073_external_source_settings
"""

from __future__ import annotations

from hashlib import sha256

from alembic import op
import sqlalchemy as sa


revision = "0074_external_source_sync"
down_revision = "0073_external_source_settings"
branch_labels = None
depends_on = None

HNSW_INDEX_NAME = "ix_external_source_chunks_embedding_hnsw"


def upgrade() -> None:
    bind = op.get_bind()
    timestamp = sa.DateTime(timezone=True)
    with op.batch_alter_table("external_source_sync_states") as batch:
        batch.drop_constraint("ck_external_source_sync_states_source", type_="check")
        batch.alter_column(
            "upstream_commit",
            existing_type=sa.String(64),
            type_=sa.String(256),
            nullable=True,
        )
        batch.alter_column("last_synced_at", existing_type=timestamp, nullable=True)
        batch.add_column(sa.Column("last_attempt_at", timestamp, nullable=True))
        batch.add_column(sa.Column("next_run_at", timestamp, nullable=True))
        batch.add_column(
            sa.Column("status", sa.String(32), nullable=False, server_default="idle")
        )
        batch.add_column(sa.Column("lease_token", sa.Uuid(), nullable=True))
        batch.add_column(sa.Column("lease_expires_at", timestamp, nullable=True))
        batch.add_column(sa.Column("last_error_code", sa.String(64), nullable=True))
        batch.create_check_constraint(
            "ck_external_source_sync_states_source",
            "source IN ('nlab', 'stacks', 'wikipedia')",
        )
        batch.create_check_constraint(
            "ck_external_source_sync_states_lease_pair",
            "(lease_token IS NULL) = (lease_expires_at IS NULL)",
        )
    with op.batch_alter_table("external_source_documents") as batch:
        batch.add_column(sa.Column("content_hash", sa.String(64), nullable=True))
        batch.add_column(sa.Column("upstream_revision", sa.String(256), nullable=True))
        batch.add_column(
            sa.Column(
                "parser_version",
                sa.String(64),
                nullable=False,
                server_default="legacy-v1",
            )
        )
        batch.add_column(
            sa.Column(
                "chunker_version",
                sa.String(64),
                nullable=False,
                server_default="legacy-v1",
            )
        )
        batch.add_column(
            sa.Column(
                "embedding_fingerprint",
                sa.String(256),
                nullable=False,
                server_default="pending-backfill",
            )
        )
    documents = sa.table(
        "external_source_documents",
        sa.column("id", sa.Uuid()),
        sa.column("raw_source", sa.Text()),
        sa.column("content_hash", sa.String()),
    )
    for row in bind.execute(
        sa.select(documents.c.id, documents.c.raw_source)
    ).mappings():
        bind.execute(
            documents.update()
            .where(documents.c.id == row["id"])
            .values(content_hash=sha256(row["raw_source"].encode("utf-8")).hexdigest())
        )
    with op.batch_alter_table("external_source_documents") as batch:
        batch.alter_column("content_hash", existing_type=sa.String(64), nullable=False)
    if bind.dialect.name == "postgresql":
        op.execute(
            f"CREATE INDEX {HNSW_INDEX_NAME} ON external_source_search_chunks "
            "USING hnsw (embedding vector_ip_ops)"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.drop_index(HNSW_INDEX_NAME, table_name="external_source_search_chunks")
    with op.batch_alter_table("external_source_documents") as batch:
        batch.drop_column("embedding_fingerprint")
        batch.drop_column("chunker_version")
        batch.drop_column("parser_version")
        batch.drop_column("upstream_revision")
        batch.drop_column("content_hash")
    legacy_states = sa.table(
        "external_source_sync_states",
        sa.column("source", sa.String()),
        sa.column("upstream_commit", sa.String()),
        sa.column("last_synced_at", sa.DateTime(timezone=True)),
    )
    bind.execute(
        legacy_states.delete().where(
            sa.or_(
                legacy_states.c.source == "wikipedia",
                legacy_states.c.upstream_commit.is_(None),
                legacy_states.c.last_synced_at.is_(None),
            )
        )
    )
    with op.batch_alter_table("external_source_sync_states") as batch:
        batch.drop_constraint(
            "ck_external_source_sync_states_lease_pair", type_="check"
        )
        batch.drop_constraint("ck_external_source_sync_states_source", type_="check")
        batch.drop_column("last_error_code")
        batch.drop_column("lease_expires_at")
        batch.drop_column("lease_token")
        batch.drop_column("status")
        batch.drop_column("next_run_at")
        batch.drop_column("last_attempt_at")
        batch.create_check_constraint(
            "ck_external_source_sync_states_source",
            "source IN ('nlab', 'stacks')",
        )
        batch.alter_column(
            "last_synced_at", existing_type=sa.DateTime(timezone=True), nullable=False
        )
        batch.alter_column(
            "upstream_commit",
            existing_type=sa.String(256),
            type_=sa.String(64),
            nullable=False,
        )
