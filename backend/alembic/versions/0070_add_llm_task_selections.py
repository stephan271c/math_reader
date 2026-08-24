"""add symbolic LLM task selections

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

_TASK_KINDS = ("agent_chat", "statement_extraction", "subagent_default")


def upgrade() -> None:
    op.create_table(
        "llm_task_selections",
        sa.Column("task_kind", sa.String(64), primary_key=True),
        sa.Column("provider_slug", sa.String(64), nullable=False),
        sa.Column("remote_model_id", sa.String(512), nullable=False),
        sa.Column("reasoning_effort", sa.String(32)),
        sa.CheckConstraint(
            f"task_kind IN {repr(_TASK_KINDS)}", name="ck_llm_task_selections_task_kind"
        ),
        sa.CheckConstraint(
            "reasoning_effort IS NULL OR reasoning_effort IN ('default', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')",
            name="ck_llm_task_selections_reasoning_effort",
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "statement_extraction_config_reference_json",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
        ),
    )


def downgrade() -> None:
    op.drop_column("documents", "statement_extraction_config_reference_json")
    op.drop_table("llm_task_selections")
