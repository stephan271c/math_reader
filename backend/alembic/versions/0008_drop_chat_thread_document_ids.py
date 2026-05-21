"""drop chat thread document ids

Revision ID: 0008_drop_chat_thread_document_ids
Revises: 0007_add_document_chunks_text_search_index
Create Date: 2026-05-20 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0008_drop_chat_thread_document_ids"
down_revision = "0007_add_document_chunks_text_search_index"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _empty_json_default(dialect_name: str):
    if dialect_name == "postgresql":
        return sa.text("'[]'::jsonb")
    return sa.text("'[]'")


def upgrade() -> None:
    op.drop_column("chat_threads", "document_ids_json")


def downgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    op.add_column(
        "chat_threads",
        sa.Column(
            "document_ids_json",
            _json_type(dialect_name),
            nullable=False,
            server_default=_empty_json_default(dialect_name),
        ),
    )
