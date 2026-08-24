"""add the symbolic LLM provider registry

Revision ID: 0069_add_llm_registry
Revises: 0068_statement_extraction_lease
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0069_add_llm_registry"
down_revision = "0068_statement_extraction_lease"
branch_labels = None
depends_on = None

PROVIDERS = (
    ("zai", "Z.ai", "zai", "https://api.z.ai/api/paas/v4", "remote"),
    ("openai", "OpenAI", "openai", "https://api.openai.com/v1", "remote"),
    ("openai-compatible", "OpenAI-compatible", "openai_compatible", None, "manual"),
    (
        "openrouter",
        "OpenRouter",
        "openrouter",
        "https://openrouter.ai/api/v1",
        "remote",
    ),
    ("anthropic", "Anthropic", "anthropic", "https://api.anthropic.com/v1", "remote"),
)


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
    op.create_table(
        "llm_providers",
        sa.Column("slug", sa.String(64), primary_key=True),
        sa.Column("display_name", sa.String(128), nullable=False),
        sa.Column("adapter_family", sa.String(64), nullable=False),
        sa.Column("default_base_url", sa.String(2048)),
        sa.Column("discovery_capability", sa.String(32), nullable=False),
    )
    op.create_table(
        "llm_provider_connections",
        sa.Column(
            "provider_slug",
            sa.String(64),
            sa.ForeignKey("llm_providers.slug", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("base_url_override", sa.String(2048)),
        sa.Column("api_key_ciphertext", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
    )
    op.create_table(
        "llm_provider_models",
        sa.Column(
            "provider_slug",
            sa.String(64),
            sa.ForeignKey("llm_providers.slug", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("remote_model_id", sa.String(512), primary_key=True),
        sa.Column("display_name", sa.String(512), nullable=False),
        sa.Column("capability_hints", json_type, nullable=False),
        sa.Column("context_limit", sa.Integer()),
        sa.Column("output_limit", sa.Integer()),
        sa.Column("discovery_source", sa.String(32), nullable=False),
        sa.Column("available", sa.Boolean(), server_default=sa.true(), nullable=False),
    )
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
                "display_name": display,
                "adapter_family": family,
                "default_base_url": url,
                "discovery_capability": discovery,
            }
            for slug, display, family, url, discovery in PROVIDERS
        ],
    )


def downgrade() -> None:
    op.drop_table("llm_provider_models")
    op.drop_table("llm_provider_connections")
    op.drop_table("llm_providers")
