"""index submitted-selection chat anchors by message collection position

Revision ID: 0038_index_submitted_selection_chat_anchors
Revises: 0037_submitted_selection_chat_anchor_source
Create Date: 2026-07-16 20:30:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0038_index_submitted_selection_chat_anchors"
down_revision = "0037_submitted_selection_chat_anchor_source"
branch_labels = None
depends_on = None


OLD_SUBMITTED_ANCHOR_UNIQUE_INDEX = (
    "uq_document_chat_anchors_submitted_selection_message"
)
SUBMITTED_ANCHOR_INDEX_UNIQUE_INDEX = (
    "uq_document_chat_anchors_submitted_selection_message_index"
)
SELECTION_INDEX_NONNEGATIVE_CHECK = (
    "ck_document_chat_anchors_selection_index_nonnegative"
)
MANUAL_SELECTION_INDEX_NULL_CHECK = (
    "ck_document_chat_anchors_manual_selection_index_null"
)
LINKED_SUBMITTED_SELECTION_INDEX_CHECK = (
    "ck_document_chat_anchors_linked_submitted_selection_index"
)


def upgrade() -> None:
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.add_column(sa.Column("selection_index", sa.Integer(), nullable=True))

    op.execute(
        sa.text(
            """
            UPDATE document_chat_anchors
            SET selection_index = 0
            WHERE source = 'submitted_selection'
              AND message_id IS NOT NULL
            """
        )
    )
    op.drop_index(
        OLD_SUBMITTED_ANCHOR_UNIQUE_INDEX,
        table_name="document_chat_anchors",
    )
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.create_check_constraint(
            SELECTION_INDEX_NONNEGATIVE_CHECK,
            "selection_index IS NULL OR selection_index >= 0",
        )
        batch_op.create_check_constraint(
            MANUAL_SELECTION_INDEX_NULL_CHECK,
            "source != 'manual' OR selection_index IS NULL",
        )
        batch_op.create_check_constraint(
            LINKED_SUBMITTED_SELECTION_INDEX_CHECK,
            "source != 'submitted_selection' "
            "OR message_id IS NULL "
            "OR selection_index IS NOT NULL",
        )
    op.create_index(
        SUBMITTED_ANCHOR_INDEX_UNIQUE_INDEX,
        "document_chat_anchors",
        ["thread_id", "message_id", "selection_index"],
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
        SUBMITTED_ANCHOR_INDEX_UNIQUE_INDEX,
        table_name="document_chat_anchors",
    )
    # The previous identity can retain only one submitted member per document,
    # thread, and message. Keep the lowest collection position deterministically.
    op.execute(
        sa.text(
            """
            DELETE FROM document_chat_anchors
            WHERE source = 'submitted_selection'
              AND message_id IS NOT NULL
              AND EXISTS (
                  SELECT 1
                  FROM document_chat_anchors AS earlier
                  WHERE earlier.source = 'submitted_selection'
                    AND earlier.message_id IS NOT NULL
                    AND earlier.document_id = document_chat_anchors.document_id
                    AND earlier.thread_id = document_chat_anchors.thread_id
                    AND earlier.message_id = document_chat_anchors.message_id
                    AND earlier.selection_index
                        < document_chat_anchors.selection_index
              )
            """
        )
    )
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.drop_constraint(
            LINKED_SUBMITTED_SELECTION_INDEX_CHECK,
            type_="check",
        )
        batch_op.drop_constraint(
            MANUAL_SELECTION_INDEX_NULL_CHECK,
            type_="check",
        )
        batch_op.drop_constraint(
            SELECTION_INDEX_NONNEGATIVE_CHECK,
            type_="check",
        )
        batch_op.drop_column("selection_index")
    op.create_index(
        OLD_SUBMITTED_ANCHOR_UNIQUE_INDEX,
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
