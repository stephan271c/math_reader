"""establish the sparse LLM model catalog

Revision ID: 0003_llm_model_catalog
Revises: 0002_chat_message_parts_v2
Create Date: 2026-09-01

The former protocol and enablement revisions were never deployed. They are
combined here as replaceable pre-release history, with 0001 remaining the sole
old supported upgrade boundary.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0003_llm_model_catalog"
down_revision = "0002_chat_message_parts_v2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "llm_provider_models",
        sa.Column(
            "api_protocol",
            sa.String(length=32),
            server_default=sa.text("'chat_completions'"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_llm_provider_models_api_protocol",
        "llm_provider_models",
        "api_protocol IN ('chat_completions', 'responses')",
    )
    op.add_column(
        "llm_provider_models",
        sa.Column(
            "enabled",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "llm_provider_connections",
        sa.Column("discovery_overlay_json", postgresql.JSONB(), nullable=True),
    )
    # Existing rows represented the application's selectable catalog. Preserve
    # that intent while future bundled entries remain row-free until enabled.
    op.execute("UPDATE llm_provider_models SET enabled = true")
    providers = sa.table(
        "llm_providers",
        sa.column("slug", sa.String()),
        sa.column("display_name", sa.String()),
        sa.column("adapter_family", sa.String()),
        sa.column("default_base_url", sa.String()),
        sa.column("discovery_capability", sa.String()),
    )
    op.bulk_insert(
        providers,
        [
            {
                "slug": slug,
                "display_name": display_name,
                "adapter_family": "openai_compatible",
                "default_base_url": base_url,
                "discovery_capability": "remote",
            }
            for slug, display_name, base_url in (
                ("deepseek", "DeepSeek", "https://api.deepseek.com"),
                ("xai", "xAI", "https://api.x.ai/v1"),
                ("groq", "Groq", "https://api.groq.com/openai/v1"),
                ("mistral", "Mistral AI", "https://api.mistral.ai/v1"),
                ("together_ai", "Together AI", "https://api.together.xyz/v1"),
                ("cerebras", "Cerebras", "https://api.cerebras.ai/v1"),
            )
        ],
    )
    # A task identity may have survived an old remote-catalog replacement after
    # its model row was deleted. Retain only those few selected identities; do
    # not materialize the bundled catalog.
    op.execute(
        "INSERT INTO llm_provider_models "
        "(provider_slug, remote_model_id, display_name, capability_hints, "
        "discovery_source, api_protocol, enabled) "
        "SELECT selection.provider_slug, selection.remote_model_id, "
        "selection.remote_model_id, "
        "jsonb_build_object('schema_version', 1, 'reasoning_control', NULL), "
        "'retained', 'chat_completions', true "
        "FROM llm_task_selections AS selection "
        "JOIN llm_providers AS provider "
        "ON provider.slug = selection.provider_slug "
        "ON CONFLICT (provider_slug, remote_model_id) DO NOTHING"
    )
    # Freeze the installed LiteLLM 1.98 Responses-mode facts into the durable
    # TODO 2034 protocol authority. Future catalog changes require an explicit
    # migration or a user enable operation; runtime never infers protocol.
    responses_model_ids = (
        "codex-mini-latest",
        "gpt-5-codex",
        "gpt-5-pro",
        "gpt-5-pro-2025-10-06",
        "gpt-5.1-codex",
        "gpt-5.1-codex-max",
        "gpt-5.1-codex-mini",
        "gpt-5.2-codex",
        "gpt-5.2-pro",
        "gpt-5.2-pro-2025-12-11",
        "gpt-5.3-codex",
        "gpt-5.4-pro",
        "gpt-5.4-pro-2026-03-05",
        "gpt-5.5-pro",
        "gpt-5.5-pro-2026-04-23",
        "o1-pro",
        "o1-pro-2025-03-19",
        "o3-deep-research",
        "o3-deep-research-2025-06-26",
        "o3-pro",
        "o3-pro-2025-06-10",
        "o4-mini-deep-research",
        "o4-mini-deep-research-2025-06-26",
    )
    quoted_ids = ", ".join(f"'{model_id}'" for model_id in responses_model_ids)
    op.execute(
        "UPDATE llm_provider_models SET api_protocol = 'responses' "
        "WHERE provider_slug = 'openai' AND remote_model_id IN "
        f"({quoted_ids})"
    )


def downgrade() -> None:
    # Task selections intentionally keep symbolic identities without a provider
    # foreign key, so remove routes that the downgraded descriptor set cannot own.
    op.execute(
        "DELETE FROM llm_task_selections WHERE provider_slug IN "
        "('deepseek', 'xai', 'groq', 'mistral', 'together_ai', 'cerebras')"
    )
    op.execute(
        "DELETE FROM llm_providers WHERE slug IN "
        "('deepseek', 'xai', 'groq', 'mistral', 'together_ai', 'cerebras')"
    )
    op.drop_column("llm_provider_connections", "discovery_overlay_json")
    op.drop_column("llm_provider_models", "enabled")
    op.drop_constraint(
        "ck_llm_provider_models_api_protocol",
        "llm_provider_models",
        type_="check",
    )
    op.drop_column("llm_provider_models", "api_protocol")
