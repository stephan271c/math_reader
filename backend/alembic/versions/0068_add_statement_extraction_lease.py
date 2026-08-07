"""add renewable statement extraction task lease

Revision ID: 0068_statement_extraction_lease
Revises: 0067_stable_thread_anchor
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0068_statement_extraction_lease"
down_revision = "0067_stable_thread_anchor"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("statement_extraction_task_id", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column(
            "statement_extraction_lease_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.create_check_constraint(
        "ck_documents_statement_extraction_lease_pair",
        "documents",
        "(statement_extraction_task_id IS NULL) = "
        "(statement_extraction_lease_expires_at IS NULL)",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_documents_statement_extraction_lease_pair",
        "documents",
        type_="check",
    )
    op.drop_column("documents", "statement_extraction_lease_expires_at")
    op.drop_column("documents", "statement_extraction_task_id")
