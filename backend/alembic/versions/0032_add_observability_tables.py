"""add observability tables

Revision ID: 0032_add_observability_tables
Revises: 0031_canonicalize_generated_context_metadata
Create Date: 2026-06-07 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0032_add_observability_tables"
down_revision = "0031_canonicalize_generated_context_metadata"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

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
        sa.Column("logger_name", sa.String(length=255), nullable=True),
        sa.Column("request_id", sa.String(length=255), nullable=True),
        sa.Column("parent_request_id", sa.String(length=255), nullable=True),
        sa.Column("celery_task_id", sa.String(length=255), nullable=True),
        sa.Column("document_id", sa.Uuid(), nullable=True),
        sa.Column("project_id", sa.Uuid(), nullable=True),
        sa.Column("thread_id", sa.Uuid(), nullable=True),
        sa.Column("chat_message_id", sa.Uuid(), nullable=True),
        sa.Column("chat_turn_id", sa.Uuid(), nullable=True),
        sa.Column("pipeline_phase", sa.String(length=128), nullable=True),
        sa.Column("status", sa.String(length=64), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("error_type", sa.String(length=255), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("payload_json", json_type, nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_observability_events_created_at",
        "observability_events",
        ["created_at"],
    )
    op.create_index(
        "ix_observability_events_event_type",
        "observability_events",
        ["event_type"],
    )
    op.create_index(
        "ix_observability_events_request_id",
        "observability_events",
        ["request_id"],
    )
    op.create_index(
        "ix_observability_events_parent_request_id",
        "observability_events",
        ["parent_request_id"],
    )
    op.create_index(
        "ix_observability_events_celery_task_id",
        "observability_events",
        ["celery_task_id"],
    )
    op.create_index(
        "ix_observability_events_document_id",
        "observability_events",
        ["document_id"],
    )
    op.create_index(
        "ix_observability_events_project_id",
        "observability_events",
        ["project_id"],
    )
    op.create_index(
        "ix_observability_events_thread_id",
        "observability_events",
        ["thread_id"],
    )
    op.create_index(
        "ix_observability_events_chat_message_id",
        "observability_events",
        ["chat_message_id"],
    )
    op.create_index(
        "ix_observability_events_chat_turn_id",
        "observability_events",
        ["chat_turn_id"],
    )
    op.create_index(
        "ix_observability_events_pipeline_phase",
        "observability_events",
        ["pipeline_phase"],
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
        sa.Column("cost_usd", sa.Numeric(18, 8), nullable=True),
        sa.Column("cost_source", sa.String(length=128), nullable=True),
        sa.Column(
            "currency", sa.String(length=3), nullable=False, server_default="USD"
        ),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("error_type", sa.String(length=255), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("raw_usage_json", json_type, nullable=True),
        sa.Column("raw_response_metadata_json", json_type, nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_llm_usage_events_created_at",
        "llm_usage_events",
        ["created_at"],
    )
    op.create_index(
        "ix_llm_usage_events_request_id",
        "llm_usage_events",
        ["request_id"],
    )
    op.create_index(
        "ix_llm_usage_events_parent_request_id",
        "llm_usage_events",
        ["parent_request_id"],
    )
    op.create_index(
        "ix_llm_usage_events_celery_task_id",
        "llm_usage_events",
        ["celery_task_id"],
    )
    op.create_index(
        "ix_llm_usage_events_document_id",
        "llm_usage_events",
        ["document_id"],
    )
    op.create_index(
        "ix_llm_usage_events_project_id",
        "llm_usage_events",
        ["project_id"],
    )
    op.create_index(
        "ix_llm_usage_events_thread_id",
        "llm_usage_events",
        ["thread_id"],
    )
    op.create_index(
        "ix_llm_usage_events_chat_message_id",
        "llm_usage_events",
        ["chat_message_id"],
    )
    op.create_index(
        "ix_llm_usage_events_chat_turn_id",
        "llm_usage_events",
        ["chat_turn_id"],
    )
    op.create_index(
        "ix_llm_usage_events_pipeline_phase",
        "llm_usage_events",
        ["pipeline_phase"],
    )
    op.create_index(
        "ix_llm_usage_events_llm_call_id",
        "llm_usage_events",
        ["llm_call_id"],
    )
    op.create_index(
        "ix_llm_usage_events_model_created_at",
        "llm_usage_events",
        ["model", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_llm_usage_events_model_created_at",
        table_name="llm_usage_events",
    )
    op.drop_index("ix_llm_usage_events_llm_call_id", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_pipeline_phase", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_chat_turn_id", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_chat_message_id", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_thread_id", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_project_id", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_document_id", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_celery_task_id", table_name="llm_usage_events")
    op.drop_index(
        "ix_llm_usage_events_parent_request_id",
        table_name="llm_usage_events",
    )
    op.drop_index("ix_llm_usage_events_request_id", table_name="llm_usage_events")
    op.drop_index("ix_llm_usage_events_created_at", table_name="llm_usage_events")
    op.drop_table("llm_usage_events")

    op.drop_index(
        "ix_observability_events_pipeline_phase",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_chat_turn_id",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_chat_message_id",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_thread_id", table_name="observability_events"
    )
    op.drop_index(
        "ix_observability_events_project_id", table_name="observability_events"
    )
    op.drop_index(
        "ix_observability_events_document_id",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_celery_task_id",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_parent_request_id",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_request_id",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_event_type",
        table_name="observability_events",
    )
    op.drop_index(
        "ix_observability_events_created_at",
        table_name="observability_events",
    )
    op.drop_table("observability_events")
