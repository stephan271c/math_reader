"""drop document content type

Revision ID: 0036_drop_document_content_type
Revises: 0035_harden_extraction_config_document_fk
Create Date: 2026-06-20 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0036_drop_document_content_type"
down_revision = "0035_harden_extraction_config_document_fk"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_column("content_type")


def downgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(sa.Column("content_type", sa.String(length=255)))
