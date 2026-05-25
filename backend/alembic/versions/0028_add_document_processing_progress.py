"""add document processing progress

Revision ID: 0028_add_document_processing_progress
Revises: 0027_convert_chat_thread_metadata_to_jsonb
Create Date: 2026-05-25 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0028_add_document_processing_progress"
down_revision = "0027_convert_chat_thread_metadata_to_jsonb"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(
            sa.Column(
                "processing_progress_json",
                _json_type(bind.dialect.name),
                nullable=True,
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_column("processing_progress_json")
