"""target external-source projection invalidation

Revision ID: 0091_external_projection_invalidation
Revises: 0090_exact_production_schema
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0091_external_projection_invalidation"
down_revision = "0090_exact_production_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "external_source_sync_states",
        sa.Column("completed_index_fingerprint", sa.String(256), nullable=True),
    )
    op.add_column(
        "external_source_sync_states",
        sa.Column("reconciliation_incomplete", sa.Boolean(), nullable=True),
    )
    op.execute(
        sa.text(
            "UPDATE external_source_sync_states "
            "SET reconciliation_incomplete = true, next_run_at = CURRENT_TIMESTAMP"
        )
    )
    with op.batch_alter_table("external_source_sync_states") as batch:
        batch.alter_column("reconciliation_incomplete", nullable=False)

    op.create_table(
        "external_source_catalog_identities",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("target_source", sa.String(32), nullable=False),
        sa.Column("lookup_kind", sa.String(16), nullable=False),
        sa.Column("lookup_identity", sa.Text(), nullable=False),
        sa.Column("lookup_hash", sa.String(64), nullable=False),
        sa.Column("scope_source_key", sa.String(1024), nullable=False),
        sa.Column("target_source_key", sa.String(1024), nullable=False),
        sa.Column("target_title", sa.Text(), nullable=False),
        sa.Column("target_section_key", sa.String(1024), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
            "target_source_key",
            "target_section_key",
            name="uq_external_source_catalog_identity",
        ),
    )
    op.create_index(
        "ix_external_source_catalog_identity_lookup",
        "external_source_catalog_identities",
        ["target_source", "lookup_kind", "scope_source_key", "lookup_hash"],
    )
    op.create_table(
        "external_source_resolution_dependencies",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("target_source", sa.String(32), nullable=False),
        sa.Column("lookup_kind", sa.String(16), nullable=False),
        sa.Column("lookup_identity", sa.Text(), nullable=False),
        sa.Column("lookup_hash", sa.String(64), nullable=False),
        sa.Column("scope_source_key", sa.String(1024), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
            name="uq_external_source_resolution_dependency",
        ),
    )
    op.create_index(
        "ix_external_source_resolution_dependency_lookup",
        "external_source_resolution_dependencies",
        ["target_source", "lookup_kind", "scope_source_key", "lookup_hash"],
    )
    op.create_table(
        "external_source_projection_stale",
        sa.Column("owner_source", sa.String(32), nullable=False),
        sa.Column("owner_source_key", sa.String(1024), nullable=False),
        sa.Column("generation", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("owner_source", "owner_source_key"),
    )
    op.create_table(
        "external_source_projection_generations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("generation", sa.BigInteger(), nullable=False),
        sa.CheckConstraint(
            "id = 1", name="ck_external_source_projection_generation_id"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.execute(
        sa.text(
            "INSERT INTO external_source_projection_generations (id, generation) "
            "VALUES (1, 0)"
        )
    )


def downgrade() -> None:
    op.drop_table("external_source_projection_generations")
    op.drop_table("external_source_projection_stale")
    op.drop_index(
        "ix_external_source_resolution_dependency_lookup",
        table_name="external_source_resolution_dependencies",
    )
    op.drop_table("external_source_resolution_dependencies")
    op.drop_index(
        "ix_external_source_catalog_identity_lookup",
        table_name="external_source_catalog_identities",
    )
    op.drop_table("external_source_catalog_identities")
    with op.batch_alter_table("external_source_sync_states") as batch:
        batch.drop_column("reconciliation_incomplete")
        batch.drop_column("completed_index_fingerprint")
