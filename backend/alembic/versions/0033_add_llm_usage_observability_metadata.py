"""add llm usage observability metadata

Revision ID: 0033_add_llm_usage_observability_metadata
Revises: 0032_add_observability_tables
Create Date: 2026-06-07 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0033_add_llm_usage_observability_metadata"
down_revision = "0032_add_observability_tables"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    op.add_column(
        "llm_usage_events",
        sa.Column(
            "observability_metadata_json",
            _json_type(bind.dialect.name),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("llm_usage_events", "observability_metadata_json")
