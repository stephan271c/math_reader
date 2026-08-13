"""add backend-owned LLM task selections

Revision ID: 0070_llm_task_selections
Revises: 0069_llm_registry
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0070_llm_task_selections"
down_revision = "0069_add_llm_registry"
branch_labels = None
depends_on = None


def upgrade() -> None:
    options_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
    op.create_table(
        "llm_task_selections",
        sa.Column("task_kind", sa.String(64), nullable=False),
        sa.Column("provider_id", sa.Uuid(), nullable=False),
        sa.Column("credential_id", sa.Uuid(), nullable=False),
        sa.Column("model_id", sa.Uuid(), nullable=False),
        sa.Column("options_json", options_type, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "task_kind IN ('agent_chat', 'statement_extraction', 'subagent_default')",
            name="ck_llm_task_selections_task_kind",
        ),
        sa.ForeignKeyConstraint(
            ["provider_id", "credential_id"],
            ["llm_credentials.provider_id", "llm_credentials.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["provider_id", "model_id"],
            ["llm_provider_models.provider_id", "llm_provider_models.id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("task_kind"),
    )
    op.add_column(
        "extraction_pipeline_configs",
        sa.Column("provider_id", sa.Uuid(), nullable=True),
    )
    op.add_column(
        "extraction_pipeline_configs",
        sa.Column("credential_id", sa.Uuid(), nullable=True),
    )
    op.add_column(
        "extraction_pipeline_configs", sa.Column("model_id", sa.Uuid(), nullable=True)
    )
    op.create_foreign_key(
        "fk_extraction_pipeline_configs_registry_credential",
        "extraction_pipeline_configs",
        "llm_credentials",
        ["provider_id", "credential_id"],
        ["provider_id", "id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        "fk_extraction_pipeline_configs_registry_model",
        "extraction_pipeline_configs",
        "llm_provider_models",
        ["provider_id", "model_id"],
        ["provider_id", "id"],
        ondelete="RESTRICT",
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_extraction_pipeline_configs_registry_model",
        "extraction_pipeline_configs",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_extraction_pipeline_configs_registry_credential",
        "extraction_pipeline_configs",
        type_="foreignkey",
    )
    op.drop_column("extraction_pipeline_configs", "model_id")
    op.drop_column("extraction_pipeline_configs", "credential_id")
    op.drop_column("extraction_pipeline_configs", "provider_id")
    op.drop_table("llm_task_selections")
