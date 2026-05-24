"""add statement proof metadata

Revision ID: 0019_add_statement_proof_metadata
Revises: 0018_add_document_chunk_citation_fields
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0019_add_statement_proof_metadata"
down_revision = "0018_add_document_chunk_citation_fields"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(
            sa.Column("proof_source_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_source_end_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_document_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_document_end_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_highlight_regions_json", json_type, nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_line_regions_json", json_type, nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_column("proof_line_regions_json")
        batch_op.drop_column("proof_highlight_regions_json")
        batch_op.drop_column("proof_document_end_offset")
        batch_op.drop_column("proof_document_start_offset")
        batch_op.drop_column("proof_source_end_offset")
        batch_op.drop_column("proof_source_start_offset")
