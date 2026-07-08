"""add submitted-selection chat anchor source

Revision ID: 0037_submitted_selection_chat_anchor_source
Revises: 0036_drop_document_content_type
Create Date: 2026-07-08 12:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0037_submitted_selection_chat_anchor_source"
down_revision = "0036_drop_document_content_type"
branch_labels = None
depends_on = None


SUBMITTED_ANCHOR_UNIQUE_INDEX = "uq_document_chat_anchors_submitted_selection_message"


def upgrade() -> None:
    dialect_name = op.get_bind().dialect.name
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.add_column(
            sa.Column(
                "source",
                sa.String(length=32),
                nullable=False,
                server_default="manual",
            )
        )

    if dialect_name != "sqlite":
        op.alter_column(
            "document_chat_anchors",
            "source",
            existing_type=sa.String(length=32),
            server_default=None,
        )

    op.create_index(
        SUBMITTED_ANCHOR_UNIQUE_INDEX,
        "document_chat_anchors",
        ["document_id", "thread_id", "message_id"],
        unique=True,
        sqlite_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
        postgresql_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
    )


def downgrade() -> None:
    op.drop_index(
        SUBMITTED_ANCHOR_UNIQUE_INDEX,
        table_name="document_chat_anchors",
    )
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.drop_column("source")
