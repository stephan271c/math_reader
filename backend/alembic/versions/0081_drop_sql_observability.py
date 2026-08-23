"""drop product-SQL observability event stores

Revision ID: 0081_drop_sql_observability
Revises: 0080_chunk_part_membership
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0081_drop_sql_observability"
down_revision = "0080_chunk_part_membership"
branch_labels = None
depends_on = None


def _json_type() -> sa.types.TypeEngine[Any]:
    return (
        postgresql.JSONB() if op.get_bind().dialect.name == "postgresql" else sa.JSON()
    )


def upgrade() -> None:
    op.drop_table("llm_usage_events")
    op.drop_table("observability_events")


def downgrade() -> None:
    op.create_table(
        "observability_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("level", sa.String(length=16), nullable=False),
        sa.Column("event_type", sa.String(length=128), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=64), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("error_type", sa.String(length=255), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("correlation_json", _json_type(), nullable=False),
        sa.Column("payload_json", _json_type(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_observability_events_created_at",
        "observability_events",
        ["created_at"],
    )
    op.create_index(
        "ix_observability_events_event_type_created_at",
        "observability_events",
        ["event_type", "created_at"],
    )
    op.create_table(
        "llm_usage_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("request_id", sa.String(length=255), nullable=True),
        sa.Column("parent_request_id", sa.String(length=255), nullable=True),
        sa.Column("celery_task_id", sa.String(length=255), nullable=True),
        sa.Column("document_id", sa.Uuid(), nullable=True),
        sa.Column("project_id", sa.Uuid(), nullable=True),
        sa.Column("thread_id", sa.Uuid(), nullable=True),
        sa.Column("chat_message_id", sa.Uuid(), nullable=True),
        sa.Column("chat_turn_id", sa.Uuid(), nullable=True),
        sa.Column("pipeline_phase", sa.String(length=128), nullable=True),
        sa.Column("llm_call_id", sa.String(length=255), nullable=True),
        sa.Column("operation", sa.String(length=128), nullable=False),
        sa.Column("provider", sa.String(length=128), nullable=True),
        sa.Column("model", sa.String(length=255), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("cached_input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("reasoning_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("cost", sa.Numeric(precision=18, scale=8), nullable=True),
        sa.Column("cost_source", sa.String(length=128), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("error_type", sa.String(length=255), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_llm_usage_events_created_at",
        "llm_usage_events",
        ["created_at"],
    )
    op.create_index(
        "ix_llm_usage_events_provider_model_created_at",
        "llm_usage_events",
        ["provider", "model", "created_at"],
    )
