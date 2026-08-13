"""add backend-owned LLM provider, credential, and model registry

Revision ID: 0069_add_llm_registry
Revises: 0068_statement_extraction_lease
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from uuid import UUID


revision = "0069_add_llm_registry"
down_revision = "0068_statement_extraction_lease"
branch_labels = None
depends_on = None


PROVIDERS = (
    (
        "64e45779-c1f7-5c6a-a2c0-124576870001",
        "zai",
        "Z.ai",
        "zai",
        "https://api.z.ai/api/paas/v4",
        "remote",
    ),
    (
        "64e45779-c1f7-5c6a-a2c0-124576870002",
        "openai",
        "OpenAI",
        "openai",
        "https://api.openai.com/v1",
        "remote",
    ),
    (
        "64e45779-c1f7-5c6a-a2c0-124576870003",
        "openai-compatible",
        "OpenAI-compatible",
        "openai_compatible",
        None,
        "manual",
    ),
    (
        "64e45779-c1f7-5c6a-a2c0-124576870004",
        "openrouter",
        "OpenRouter",
        "openrouter",
        "https://openrouter.ai/api/v1",
        "remote",
    ),
    (
        "64e45779-c1f7-5c6a-a2c0-124576870005",
        "anthropic",
        "Anthropic",
        "anthropic",
        "https://api.anthropic.com/v1",
        "remote",
    ),
)


def upgrade() -> None:
    op.create_table(
        "llm_providers",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("slug", sa.String(64), nullable=False),
        sa.Column("display_name", sa.String(128), nullable=False),
        sa.Column("adapter_family", sa.String(64), nullable=False),
        sa.Column("default_base_url", sa.String(2048)),
        sa.Column("discovery_capability", sa.String(32), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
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
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("slug"),
    )
    op.create_table(
        "llm_credentials",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("provider_id", sa.Uuid(), nullable=False),
        sa.Column("label", sa.String(128), nullable=False),
        sa.Column("base_url_override", sa.String(2048)),
        sa.Column("authentication_kind", sa.String(64), nullable=False),
        sa.Column("secret_json", sa.JSON(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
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
        sa.ForeignKeyConstraint(
            ["provider_id"], ["llm_providers.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "provider_id", "id", name="uq_llm_credentials_provider_id_id"
        ),
        sa.UniqueConstraint(
            "provider_id", "label", name="uq_llm_credentials_provider_label"
        ),
    )
    op.create_index(
        "ix_llm_credentials_provider_id", "llm_credentials", ["provider_id"]
    )
    op.create_table(
        "llm_provider_models",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("provider_id", sa.Uuid(), nullable=False),
        sa.Column("remote_model_id", sa.String(512), nullable=False),
        sa.Column("display_name", sa.String(512), nullable=False),
        sa.Column("capability_hints", sa.JSON(), nullable=False),
        sa.Column("context_limit", sa.Integer()),
        sa.Column("output_limit", sa.Integer()),
        sa.Column("discovery_source", sa.String(32), nullable=False),
        sa.Column("discovered_at", sa.DateTime(timezone=True)),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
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
        sa.ForeignKeyConstraint(
            ["provider_id"], ["llm_providers.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "provider_id", "id", name="uq_llm_provider_models_provider_id_id"
        ),
        sa.UniqueConstraint(
            "provider_id", "remote_model_id", name="uq_llm_provider_models_remote_id"
        ),
    )
    op.create_index(
        "ix_llm_provider_models_provider_id", "llm_provider_models", ["provider_id"]
    )
    op.create_table(
        "llm_credential_model_availability",
        sa.Column("provider_id", sa.Uuid(), nullable=False),
        sa.Column("credential_id", sa.Uuid(), nullable=False),
        sa.Column("model_id", sa.Uuid(), nullable=False),
        sa.Column("available", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True)),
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
        sa.ForeignKeyConstraint(
            ["provider_id", "credential_id"],
            ["llm_credentials.provider_id", "llm_credentials.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["provider_id", "model_id"],
            ["llm_provider_models.provider_id", "llm_provider_models.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("provider_id", "credential_id", "model_id"),
    )
    op.create_index(
        "ix_llm_credential_model_availability_model_id",
        "llm_credential_model_availability",
        ["model_id"],
    )

    providers = sa.table(
        "llm_providers",
        sa.column("id", sa.Uuid()),
        sa.column("slug", sa.String()),
        sa.column("display_name", sa.String()),
        sa.column("adapter_family", sa.String()),
        sa.column("default_base_url", sa.String()),
        sa.column("discovery_capability", sa.String()),
        sa.column("enabled", sa.Boolean()),
    )
    op.bulk_insert(
        providers,
        [
            {
                "id": UUID(id_),
                "slug": slug,
                "display_name": display,
                "adapter_family": family,
                "default_base_url": url,
                "discovery_capability": discovery,
                "enabled": True,
            }
            for id_, slug, display, family, url, discovery in PROVIDERS
        ],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_llm_credential_model_availability_model_id",
        table_name="llm_credential_model_availability",
    )
    op.drop_table("llm_credential_model_availability")
    op.drop_index(
        "ix_llm_provider_models_provider_id", table_name="llm_provider_models"
    )
    op.drop_table("llm_provider_models")
    op.drop_index("ix_llm_credentials_provider_id", table_name="llm_credentials")
    op.drop_table("llm_credentials")
    op.drop_table("llm_providers")
