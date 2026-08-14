"""add durable external-source preferences

Revision ID: 0073_external_source_settings
Revises: 0072_external_source_public_id
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0073_external_source_settings"
down_revision = "0072_external_source_public_id"
branch_labels = None
depends_on = None


DEFAULTS = (
    ("nlab", True),
    ("stacks", True),
    ("arxiv", True),
    ("wikipedia", False),
)


def upgrade() -> None:
    timestamp = sa.DateTime(timezone=True)
    now = sa.text("CURRENT_TIMESTAMP")
    op.create_table(
        "external_source_settings",
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("preference_version", sa.Integer(), nullable=False),
        sa.Column("created_at", timestamp, server_default=now, nullable=False),
        sa.Column("updated_at", timestamp, server_default=now, nullable=False),
        sa.CheckConstraint(
            "source IN ('nlab', 'stacks', 'arxiv', 'wikipedia')",
            name="ck_external_source_settings_source",
        ),
        sa.CheckConstraint(
            "preference_version >= 1",
            name="ck_external_source_settings_version",
        ),
        sa.PrimaryKeyConstraint("source"),
    )
    table = sa.table(
        "external_source_settings",
        sa.column("source", sa.String(32)),
        sa.column("enabled", sa.Boolean()),
        sa.column("preference_version", sa.Integer()),
    )
    op.bulk_insert(
        table,
        [
            {"source": source, "enabled": enabled, "preference_version": 1}
            for source, enabled in DEFAULTS
        ],
    )


def downgrade() -> None:
    op.drop_table("external_source_settings")
