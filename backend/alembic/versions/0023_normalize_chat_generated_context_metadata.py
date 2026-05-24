"""normalize chat generated context metadata

Revision ID: 0023_normalize_chat_generated_context_metadata
Revises: 0022_drop_artifact_resolved_statements_json
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0023_normalize_chat_generated_context_metadata"
down_revision = "0022_drop_artifact_resolved_statements_json"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _chat_messages_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("metadata_json", json_type),
        sa.column("is_generated_context", sa.Boolean()),
        sa.column("context_event", sa.String(length=64)),
        sa.column("context_human_message_id", sa.Uuid()),
    )


def _parse_uuid(value: Any) -> UUID | None:
    if not isinstance(value, str):
        return None
    try:
        return UUID(value)
    except ValueError:
        return None


def _backfill_generated_context_columns(
    bind: sa.engine.Connection,
    json_type: sa.types.TypeEngine[Any],
) -> None:
    messages = _chat_messages_table(json_type)
    human_message_ids = {
        str(message_id)
        for (message_id,) in bind.execute(
            sa.select(messages.c.id).where(messages.c.role == "human")
        )
    }
    rows = bind.execute(
        sa.select(
            messages.c.id,
            messages.c.role,
            messages.c.metadata_json,
        )
    )
    for row in rows:
        metadata = row.metadata_json
        if (
            row.role != "context"
            or not isinstance(metadata, dict)
            or metadata.get("generated_context") is not True
        ):
            continue

        human_message_id = _parse_uuid(metadata.get("human_message_id"))
        if human_message_id is None or str(human_message_id) not in human_message_ids:
            human_message_id = None
        event = metadata.get("context_event")
        bind.execute(
            messages.update()
            .where(messages.c.id == row.id)
            .values(
                is_generated_context=True,
                context_event=event if isinstance(event, str) else None,
                context_human_message_id=human_message_id,
            )
        )


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.add_column(
            sa.Column(
                "is_generated_context",
                sa.Boolean(),
                server_default=sa.false(),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column("context_event", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("context_human_message_id", sa.Uuid(), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_chat_messages_context_human_message_id",
            "chat_messages",
            ["context_human_message_id"],
            ["id"],
            ondelete="CASCADE",
        )

    _backfill_generated_context_columns(bind, json_type)

    op.create_index(
        "ix_chat_messages_context_human",
        "chat_messages",
        ["thread_id", "context_human_message_id"],
    )
    op.create_index(
        "ix_chat_messages_context_event",
        "chat_messages",
        ["thread_id", "context_event"],
    )


def downgrade() -> None:
    op.drop_index("ix_chat_messages_context_event", table_name="chat_messages")
    op.drop_index("ix_chat_messages_context_human", table_name="chat_messages")

    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.drop_constraint(
            "fk_chat_messages_context_human_message_id",
            type_="foreignkey",
        )
        batch_op.drop_column("context_human_message_id")
        batch_op.drop_column("context_event")
        batch_op.drop_column("is_generated_context")
