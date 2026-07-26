"""add exact-version arXiv sources and statement fidelity provenance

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


def _json_type() -> sa.types.TypeEngine:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(
            sa.Column(
                "statement_text_origin",
                sa.String(length=16),
                server_default=sa.text("'llm'"),
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("fidelity_json", _json_type(), nullable=True))
        batch_op.create_check_constraint(
            "ck_document_statements_text_origin",
            "statement_text_origin IN ('llm', 'ocr', 'tex')",
        )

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
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_constraint(
            "ck_document_statements_text_origin",
            type_="check",
        )
        batch_op.drop_column("fidelity_json")
        batch_op.drop_column("statement_text_origin")
