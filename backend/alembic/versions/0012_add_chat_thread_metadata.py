"""add chat thread metadata

Revision ID: 0012_add_chat_thread_metadata
Revises: 0011_add_chat_message_turn_id
Create Date: 2026-05-23 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0012_add_chat_thread_metadata"
down_revision = "0011_add_chat_message_turn_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("chat_threads") as batch_op:
        batch_op.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("chat_threads") as batch_op:
        batch_op.drop_column("metadata_json")
