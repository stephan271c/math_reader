"""add document alignment page shards

Revision ID: 0013_add_document_alignment_pages
Revises: 0012_add_chat_thread_metadata
Create Date: 2026-05-23 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0013_add_document_alignment_pages"
down_revision = "0012_add_chat_thread_metadata"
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
        "document_alignment_pages",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("page_index", sa.Integer(), nullable=False),
        sa.Column("alignment_version", sa.Integer(), nullable=False),
        sa.Column("source_ocr_markdown_sha256", sa.String(length=64), nullable=True),
        sa.Column("source_ocr_blocks_sha256", sa.String(length=64), nullable=True),
        sa.Column("source_pdf_sha256", sa.String(length=64), nullable=True),
        sa.Column("pdf_line_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "mapped_line_count", sa.Integer(), nullable=False, server_default="0"
        ),
        sa.Column("markdown_start_offset", sa.Integer(), nullable=True),
        sa.Column("markdown_end_offset", sa.Integer(), nullable=True),
        sa.Column("markdown_start_line", sa.Integer(), nullable=True),
        sa.Column("markdown_end_line", sa.Integer(), nullable=True),
        sa.Column("confidence", sa.String(length=32), nullable=True),
        sa.Column("alignment_json", json_type, nullable=False),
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
        sa.PrimaryKeyConstraint("document_id", "page_index"),
    )
    op.create_index(
        "ix_document_alignment_pages_document_id",
        "document_alignment_pages",
        ["document_id"],
    )
    op.create_index(
        "ix_document_alignment_pages_document_page",
        "document_alignment_pages",
        ["document_id", "page_index"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_alignment_pages_document_page",
        table_name="document_alignment_pages",
    )
    op.drop_index(
        "ix_document_alignment_pages_document_id",
        table_name="document_alignment_pages",
    )
    op.drop_table("document_alignment_pages")
