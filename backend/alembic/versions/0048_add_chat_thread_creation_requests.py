"""add durable idempotent chat thread creation receipts

Revision ID: 0048_chat_thread_creation
Revises: 0047_chat_message_metadata
"""

from alembic import op
import sqlalchemy as sa


revision = "0048_chat_thread_creation"
down_revision = "0047_chat_message_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_thread_creation_requests",
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("idempotency_key_digest", sa.String(length=64), nullable=False),
        sa.Column("payload_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("thread_id", sa.Uuid(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["projects.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["thread_id"],
            ["chat_threads.id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "project_id",
            "idempotency_key_digest",
            name="uq_chat_thread_creation_requests_project_key",
        ),
    )
    op.create_index(
        "ix_chat_thread_creation_requests_thread_id",
        "chat_thread_creation_requests",
        ["thread_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_chat_thread_creation_requests_thread_id",
        table_name="chat_thread_creation_requests",
    )
    op.drop_table("chat_thread_creation_requests")
