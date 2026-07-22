"""add exact-version arXiv document provenance

Revision ID: 0042_add_arxiv_document_sources
Revises: 0041_chat_context_snapshot_shapes
Create Date: 2026-07-21 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0042_add_arxiv_document_sources"
down_revision = "0041_chat_context_snapshot_shapes"
branch_labels = None
depends_on = None


def _json_type():
    dialect_name = op.get_bind().dialect.name
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def upgrade() -> None:
    json_type = _json_type()
    op.create_table(
        "arxiv_document_sources",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("base_id", sa.String(length=64), nullable=False),
        sa.Column("requested_version", sa.Integer(), nullable=True),
        sa.Column("resolved_arxiv_id", sa.String(length=72), nullable=False),
        sa.Column("resolved_version", sa.Integer(), nullable=False),
        sa.Column("abstract_url", sa.Text(), nullable=False),
        sa.Column("pdf_url", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("metadata_title", sa.Text(), nullable=True),
        sa.Column("license_uri", sa.Text(), nullable=True),
        sa.Column("source_fetch_status", sa.String(length=32), nullable=False),
        sa.Column("source_fetch_diagnostic", sa.String(length=255), nullable=False),
        sa.Column("source_archive", sa.LargeBinary(), nullable=True),
        sa.Column("source_size", sa.Integer(), nullable=True),
        sa.Column("source_magic_type", sa.String(length=32), nullable=True),
        sa.Column("source_sha256", sa.String(length=64), nullable=True),
        sa.Column("tex_extraction_json", json_type, nullable=True),
        sa.Column("tex_extraction_sha256", sa.String(length=64), nullable=True),
        sa.Column("tex_extractor_version", sa.String(length=128), nullable=True),
        sa.Column("aux_compilation_json", json_type, nullable=True),
        sa.Column("aux_compilation_sha256", sa.String(length=64), nullable=True),
        sa.Column("aux_compiler_version", sa.String(length=128), nullable=True),
        sa.Column("reconciliation_json", json_type, nullable=True),
        sa.Column("reconciliation_sha256", sa.String(length=64), nullable=True),
        sa.Column("matcher_version", sa.String(length=128), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "requested_version IS NULL OR requested_version >= 1",
            name="ck_arxiv_sources_requested_version_positive",
        ),
        sa.CheckConstraint(
            "resolved_version >= 1",
            name="ck_arxiv_sources_resolved_version_positive",
        ),
        sa.CheckConstraint(
            "source_fetch_status IN ('downloaded', 'unavailable', 'transient_failure')",
            name="ck_arxiv_sources_fetch_status",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("document_id"),
    )


def downgrade() -> None:
    op.drop_table("arxiv_document_sources")
