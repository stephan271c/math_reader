"""require chat thread title

Revision ID: 0020_require_chat_thread_title
Revises: 0019_add_statement_proof_metadata
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0020_require_chat_thread_title"
down_revision = "0019_add_statement_proof_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        sa.text(
            "UPDATE chat_threads "
            "SET title = 'New chat' "
            "WHERE title IS NULL OR trim(title) = ''"
        )
    )
    with op.batch_alter_table("chat_threads") as batch_op:
        batch_op.alter_column(
            "title", existing_type=sa.String(length=255), nullable=False
        )
        batch_op.create_check_constraint(
            "ck_chat_threads_title_not_blank",
            "trim(title) <> ''",
        )


def downgrade() -> None:
    with op.batch_alter_table("chat_threads") as batch_op:
        batch_op.drop_constraint(
            "ck_chat_threads_title_not_blank",
            type_="check",
        )
        batch_op.alter_column(
            "title", existing_type=sa.String(length=255), nullable=True
        )
