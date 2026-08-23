"""add statement-part membership to persisted RAG chunks

Revision ID: 0080_chunk_part_membership
Revises: 0079_external_chat_artifacts
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0080_chunk_part_membership"
down_revision = "0079_external_chat_artifacts"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def upgrade() -> None:
    dialect_name = op.get_bind().dialect.name
    with op.batch_alter_table("document_chunks") as batch:
        batch.add_column(
            sa.Column(
                "statement_part_memberships_json",
                _json_type(dialect_name),
                nullable=True,
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("document_chunks") as batch:
        batch.drop_column("statement_part_memberships_json")
