"""persist parser-owned external-source labels

Revision ID: 0077_external_source_labels
Revises: 0076_statement_location_v5
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0077_external_source_labels"
down_revision = "0076_statement_location_v5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("external_source_sections") as batch_op:
        batch_op.add_column(sa.Column("label", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("external_source_sections") as batch_op:
        batch_op.drop_column("label")
