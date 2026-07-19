"""drop document chunk run provenance

Revision ID: 0040_drop_document_chunk_run_provenance
Revises: 0039_collapse_current_pdf_context
Create Date: 2026-07-18 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0040_drop_document_chunk_run_provenance"
down_revision = "0039_collapse_current_pdf_context"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def upgrade() -> None:
    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_column("chunker_config_json")
        batch_op.drop_column("chunker_version")
        batch_op.drop_column("source_pdf_sha256")
        batch_op.drop_column("source_ocr_blocks_sha256")
        batch_op.drop_column("source_ocr_markdown_sha256")


def downgrade() -> None:
    json_type = _json_type(op.get_bind().dialect.name)
    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.add_column(
            sa.Column(
                "source_ocr_markdown_sha256",
                sa.String(length=64),
                nullable=True,
            )
        )
        batch_op.add_column(
            sa.Column(
                "source_ocr_blocks_sha256",
                sa.String(length=64),
                nullable=True,
            )
        )
        batch_op.add_column(
            sa.Column("source_pdf_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("chunker_version", sa.String(length=32), nullable=True)
        )
        batch_op.add_column(sa.Column("chunker_config_json", json_type, nullable=True))
