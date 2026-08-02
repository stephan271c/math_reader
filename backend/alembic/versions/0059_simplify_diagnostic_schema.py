"""simplify diagnostic and LLM usage storage

Revision ID: 0059_simplify_diagnostics
Revises: 0058_rag_keyword_bm25
"""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0059_simplify_diagnostics"
down_revision = "0058_rag_keyword_bm25"
branch_labels = None
depends_on = None


DIAGNOSTIC_LEGACY_INDEXES = (
    "ix_observability_events_event_type",
    "ix_observability_events_request_id",
    "ix_observability_events_parent_request_id",
    "ix_observability_events_celery_task_id",
    "ix_observability_events_document_id",
    "ix_observability_events_project_id",
    "ix_observability_events_thread_id",
    "ix_observability_events_chat_message_id",
    "ix_observability_events_chat_turn_id",
    "ix_observability_events_pipeline_phase",
)
LLM_USAGE_LEGACY_INDEXES = (
    "ix_llm_usage_events_request_id",
    "ix_llm_usage_events_parent_request_id",
    "ix_llm_usage_events_celery_task_id",
    "ix_llm_usage_events_document_id",
    "ix_llm_usage_events_project_id",
    "ix_llm_usage_events_thread_id",
    "ix_llm_usage_events_chat_message_id",
    "ix_llm_usage_events_chat_turn_id",
    "ix_llm_usage_events_pipeline_phase",
    "ix_llm_usage_events_llm_call_id",
    "ix_llm_usage_events_model_created_at",
)
CORRELATION_COLUMNS = (
    "request_id",
    "parent_request_id",
    "celery_task_id",
    "document_id",
    "project_id",
    "thread_id",
    "chat_message_id",
    "chat_turn_id",
    "pipeline_phase",
)
UUID_CORRELATION_COLUMNS = frozenset(
    {
        "document_id",
        "project_id",
        "thread_id",
        "chat_message_id",
        "chat_turn_id",
    }
)


def _json_type() -> sa.JSON:
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    bind = op.get_bind()
    for index_name in DIAGNOSTIC_LEGACY_INDEXES:
        op.drop_index(index_name, table_name="observability_events")

    op.add_column(
        "observability_events",
        sa.Column("correlation_json", _json_type(), nullable=True),
    )
    diagnostics = sa.Table(
        "observability_events",
        sa.MetaData(),
        sa.Column("id", sa.Uuid()),
        sa.Column("payload_json", _json_type()),
        sa.Column("correlation_json", _json_type()),
        *(sa.Column(name, sa.String()) for name in CORRELATION_COLUMNS),
    )
    for row in bind.execute(sa.select(diagnostics)).mappings():
        correlation = {
            name: (
                str(UUID(str(row[name])))
                if name in UUID_CORRELATION_COLUMNS
                else str(row[name])
            )
            for name in CORRELATION_COLUMNS
            if row[name] is not None
        }
        fields = row["payload_json"]
        bind.execute(
            diagnostics.update()
            .where(diagnostics.c.id == row["id"])
            .values(correlation_json=correlation, payload_json=fields or {})
        )

    with op.batch_alter_table("observability_events") as batch_op:
        batch_op.alter_column(
            "payload_json",
            existing_type=_json_type(),
            nullable=False,
        )
        batch_op.alter_column(
            "correlation_json", existing_type=_json_type(), nullable=False
        )
        batch_op.drop_column("logger_name")
        for column_name in CORRELATION_COLUMNS:
            batch_op.drop_column(column_name)
    op.create_index(
        "ix_observability_events_event_type_created_at",
        "observability_events",
        ["event_type", "created_at"],
    )

    for index_name in LLM_USAGE_LEGACY_INDEXES:
        op.drop_index(index_name, table_name="llm_usage_events")
    with op.batch_alter_table("llm_usage_events") as batch_op:
        batch_op.drop_column("raw_usage_json")
        batch_op.drop_column("raw_response_metadata_json")
        batch_op.drop_column("observability_metadata_json")
    op.create_index(
        "ix_llm_usage_events_provider_model_created_at",
        "llm_usage_events",
        ["provider", "model", "created_at"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    op.drop_index(
        "ix_llm_usage_events_provider_model_created_at",
        table_name="llm_usage_events",
    )
    with op.batch_alter_table("llm_usage_events") as batch_op:
        batch_op.add_column(sa.Column("raw_usage_json", _json_type(), nullable=True))
        batch_op.add_column(
            sa.Column("raw_response_metadata_json", _json_type(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("observability_metadata_json", _json_type(), nullable=True)
        )
    for index_name in LLM_USAGE_LEGACY_INDEXES[:-1]:
        column_name = index_name.removeprefix("ix_llm_usage_events_")
        op.create_index(index_name, "llm_usage_events", [column_name])
    op.create_index(
        LLM_USAGE_LEGACY_INDEXES[-1],
        "llm_usage_events",
        ["model", "created_at"],
    )

    op.drop_index(
        "ix_observability_events_event_type_created_at",
        table_name="observability_events",
    )
    with op.batch_alter_table("observability_events") as batch_op:
        batch_op.alter_column(
            "payload_json",
            existing_type=_json_type(),
            nullable=True,
        )
        batch_op.add_column(
            sa.Column("logger_name", sa.String(length=255), nullable=True)
        )
        batch_op.add_column(sa.Column("request_id", sa.String(length=255)))
        batch_op.add_column(sa.Column("parent_request_id", sa.String(length=255)))
        batch_op.add_column(sa.Column("celery_task_id", sa.String(length=255)))
        for column_name in UUID_CORRELATION_COLUMNS:
            batch_op.add_column(sa.Column(column_name, sa.Uuid(), nullable=True))
        batch_op.add_column(sa.Column("pipeline_phase", sa.String(length=128)))

    diagnostics = sa.Table("observability_events", sa.MetaData(), autoload_with=bind)
    for row in bind.execute(
        sa.select(diagnostics.c.id, diagnostics.c.correlation_json)
    ).mappings():
        raw_correlation = row["correlation_json"]
        correlation = raw_correlation if isinstance(raw_correlation, Mapping) else {}
        restored = {
            name: (
                (
                    UUID(str(correlation[name]))
                    if bind.dialect.name == "postgresql"
                    else UUID(str(correlation[name])).hex
                )
                if name in UUID_CORRELATION_COLUMNS
                else correlation[name]
            )
            for name in CORRELATION_COLUMNS
            if correlation.get(name) is not None
        }
        bind.execute(
            diagnostics.update().where(diagnostics.c.id == row["id"]).values(**restored)
        )
    with op.batch_alter_table("observability_events") as batch_op:
        batch_op.drop_column("correlation_json")
    for index_name in DIAGNOSTIC_LEGACY_INDEXES:
        column_name = index_name.removeprefix("ix_observability_events_")
        op.create_index(index_name, "observability_events", [column_name])
