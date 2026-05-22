"""add chat message turn id

Revision ID: 0011_add_chat_message_turn_id
Revises: 0010_scope_chat_anchors_to_documents
Create Date: 2026-05-22 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0011_add_chat_message_turn_id"
down_revision = "0010_scope_chat_anchors_to_documents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("chat_messages", sa.Column("turn_id", sa.Uuid(), nullable=True))
    op.create_index("ix_chat_messages_turn_id", "chat_messages", ["turn_id"])


def downgrade() -> None:
    op.drop_index("ix_chat_messages_turn_id", table_name="chat_messages")
    op.drop_column("chat_messages", "turn_id")
