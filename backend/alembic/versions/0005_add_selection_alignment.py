"""add selection alignment json

Revision ID: 0005_add_selection_alignment
Revises: 0004_add_fastapi_chat_tables
Create Date: 2026-05-04 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0005_add_selection_alignment"
down_revision = "0004_add_fastapi_chat_tables"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    json_type = _json_type(dialect_name)

    op.add_column(
        "document_artifacts",
        sa.Column("selection_alignment_json", json_type, nullable=True),
    )


def downgrade() -> None:
    op.drop_column("document_artifacts", "selection_alignment_json")
