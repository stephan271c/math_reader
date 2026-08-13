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
            ["provider_id", "model_id"],
            ["llm_provider_models.provider_id", "llm_provider_models.id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("task_kind"),
    )
    with op.batch_alter_table("extraction_pipeline_configs") as batch_op:
        batch_op.add_column(sa.Column("provider_id", sa.Uuid(), nullable=True))
        batch_op.add_column(sa.Column("model_id", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(
            "fk_extraction_pipeline_configs_registry_model",
            "llm_provider_models",
            ["provider_id", "model_id"],
            ["provider_id", "id"],
            ondelete="RESTRICT",
        )


def downgrade() -> None:
    with op.batch_alter_table("extraction_pipeline_configs") as batch_op:
        batch_op.drop_constraint(
            "fk_extraction_pipeline_configs_registry_model", type_="foreignkey"
        )
        batch_op.drop_column("model_id")
        batch_op.drop_column("provider_id")
    op.drop_table("llm_task_selections")
