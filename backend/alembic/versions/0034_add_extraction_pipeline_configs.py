"""add extraction pipeline configs

Revision ID: 0034_add_extraction_pipeline_configs
Revises: 0033_add_llm_usage_observability_metadata
Create Date: 2026-06-08 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0034_add_extraction_pipeline_configs"
down_revision = "0033_add_llm_usage_observability_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "extraction_pipeline_configs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("api_key", sa.Text(), nullable=True),
        sa.Column("model", sa.String(length=255), nullable=False),
        sa.Column("provider", sa.String(length=128), nullable=False),
        sa.Column("base_url", sa.Text(), nullable=False),
        sa.Column("chunk_limit", sa.Integer(), nullable=False),
        sa.Column("reasoning_effort", sa.String(length=32), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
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


def downgrade() -> None:
    op.drop_index(
        "ix_extraction_pipeline_configs_expires_at",
        table_name="extraction_pipeline_configs",
    )
    op.drop_index(
        "ix_extraction_pipeline_configs_document_id",
        table_name="extraction_pipeline_configs",
    )
    op.drop_table("extraction_pipeline_configs")
