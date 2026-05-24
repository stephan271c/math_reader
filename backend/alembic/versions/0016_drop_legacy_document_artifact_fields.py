"""drop legacy document artifact fields

Revision ID: 0016_drop_legacy_document_artifact_fields
Revises: 0015_add_document_statement_index
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0016_drop_legacy_document_artifact_fields"
down_revision = "0015_add_document_statement_index"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.drop_column("selection_alignment_json")
        batch_op.drop_column("statement_highlights_json")
        batch_op.drop_column("artifact_version")


def downgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(
            sa.Column("selection_alignment_json", json_type, nullable=True)
        )
        batch_op.add_column(
            sa.Column("statement_highlights_json", json_type, nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                "artifact_version",
                sa.Integer(),
                nullable=False,
                server_default="1",
            )
        )
