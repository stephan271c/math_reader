"""add canonical chat transcript revision

Revision ID: 0052_chat_canonical_revision
Revises: 0051_statement_body_repair
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0052_chat_canonical_revision"
down_revision = "0051_statement_body_repair"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("chat_threads") as batch_op:
        batch_op.add_column(
            sa.Column(
                "canonical_revision",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("chat_threads") as batch_op:
        batch_op.drop_column("canonical_revision")
