"""add canonical chat message indexes

Revision ID: 0065_chat_canonical_indexes
Revises: 0064_remove_runtime_fingerprints
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0065_chat_canonical_indexes"
down_revision = "0064_remove_runtime_fingerprints"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.add_column(
            sa.Column(
                "canonical_index",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )

    op.execute(
        sa.text(
            "WITH ranked AS ("
            "SELECT id, ROW_NUMBER() OVER ("
            "PARTITION BY thread_id ORDER BY created_at, id"
            ") - 1 AS canonical_index FROM chat_messages"
            ") UPDATE chat_messages SET canonical_index = ("
            "SELECT ranked.canonical_index FROM ranked "
            "WHERE ranked.id = chat_messages.id"
            ")"
        )
    )


def downgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.drop_column("canonical_index")
