"""add statement extraction parts

Revision ID: 0030_add_statement_extraction_parts
Revises: 0029_add_document_chunk_search_text
Create Date: 2026-05-27 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0030_add_statement_extraction_parts"
down_revision = "0029_add_document_chunk_search_text"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    op.create_table(
        "document_statement_extraction_parts",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("run_key", sa.String(length=64), nullable=False),
        sa.Column("chunk_id", sa.String(length=64), nullable=False),
        sa.Column("source_start", sa.Integer(), nullable=False),
        sa.Column("source_end", sa.Integer(), nullable=False),
        sa.Column("source_text_sha256", sa.String(length=64), nullable=False),
        sa.Column("payload_json", json_type, nullable=False),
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
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id", "run_key", "chunk_id"),
    )
    op.create_index(
        "ix_document_statement_extraction_parts_document_run",
        "document_statement_extraction_parts",
        ["document_id", "run_key"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_statement_extraction_parts_document_run",
        table_name="document_statement_extraction_parts",
    )
    op.drop_table("document_statement_extraction_parts")
