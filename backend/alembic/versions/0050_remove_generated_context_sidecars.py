"""remove generated-context sidecar persistence

Revision ID: 0050_remove_context_sidecars
Revises: 0049_human_turn_context
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotDecodeError,
    TurnContextSnapshotV1,
)


revision = "0050_remove_context_sidecars"
down_revision = "0049_human_turn_context"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("turn_context_json", _json_type(bind.dialect.name)),
        sa.column("is_generated_context", sa.Boolean()),
    )
    humans = list(
        bind.execute(
            sa.select(messages.c.id, messages.c.turn_context_json).where(
                messages.c.role == "human",
                messages.c.is_generated_context.is_(False),
            )
        ).mappings()
    )
    invalid: list[str] = []
    for human in humans:
        try:
            TurnContextSnapshotV1.from_metadata(human["turn_context_json"])
        except (TypeError, ValueError, TurnContextSnapshotDecodeError) as exc:
            invalid.append(
                f"human={human['id']} snapshot={type(exc).__name__}"
            )
    if invalid:
        sample = "; ".join(invalid[:25])
        raise RuntimeError(
            "generated-context contraction precondition found "
            f"{len(invalid)} invalid human snapshots: {sample}"
        )

    sidecar_filter = sa.or_(
        messages.c.role == "context",
        messages.c.is_generated_context.is_(True),
    )
    deleted_rows = bind.execute(messages.delete().where(sidecar_filter)).rowcount
    print(
        "generated-context contraction: "
        f"covered_humans={len(humans)} deleted_sidecars={deleted_rows} anomalies=0"
    )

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


def downgrade() -> None:
    raise RuntimeError(
        "0050 is intentionally one-way: restore a database backup to recover "
        "exact generated-context sidecar rows."
    )
