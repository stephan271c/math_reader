"""drop project description

Revision ID: 0002_drop_project_description
Revises: 0001_project_pdf_chat_scaffold
Create Date: 2026-04-19 00:00:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0002_drop_project_description"
down_revision = "0001_project_pdf_chat_scaffold"
branch_labels = None
depends_on = None


def _has_column(table_name: str, column_name: str) -> bool:
    inspector = inspect(op.get_bind())
    return column_name in {
        column["name"] for column in inspector.get_columns(table_name)
    }


def upgrade() -> None:
    if not _has_column("projects", "description"):
        return

    with op.batch_alter_table("projects") as batch_op:
        batch_op.drop_column("description")


def downgrade() -> None:
    if _has_column("projects", "description"):
        return

    with op.batch_alter_table("projects") as batch_op:
        batch_op.add_column(
            sa.Column("description", sa.String(length=2000), nullable=True)
        )
