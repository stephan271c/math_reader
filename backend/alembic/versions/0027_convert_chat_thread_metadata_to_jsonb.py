"""convert chat thread metadata to jsonb

Revision ID: 0027_convert_chat_thread_metadata_to_jsonb
Revises: 0026_normalize_app_region_schema
Create Date: 2026-05-25 00:00:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "0027_convert_chat_thread_metadata_to_jsonb"
down_revision = "0026_normalize_app_region_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute(
        """
        ALTER TABLE chat_threads
        ALTER COLUMN metadata_json TYPE jsonb
        USING metadata_json::jsonb
        """
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute(
        """
        ALTER TABLE chat_threads
        ALTER COLUMN metadata_json TYPE json
        USING metadata_json::json
        """
    )
