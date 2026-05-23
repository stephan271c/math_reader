"""add artifact source hashes

Revision ID: 0014_add_artifact_source_hashes
Revises: 0013_add_document_alignment_pages
Create Date: 2026-05-23 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0014_add_artifact_source_hashes"
down_revision = "0013_add_document_alignment_pages"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "document_artifacts",
        sa.Column("ocr_markdown_sha256", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "document_artifacts",
        sa.Column("ocr_blocks_sha256", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "document_artifacts",
        sa.Column("source_pdf_sha256", sa.String(length=64), nullable=True),
    )

    # Existing alignment caches are derived data and may be in the legacy
    # document-wide/v1 shard format. Let the application rebuild v2 page shards.
    op.execute("DELETE FROM document_alignment_pages")
    op.execute("UPDATE document_artifacts SET selection_alignment_json = NULL")


def downgrade() -> None:
    op.drop_column("document_artifacts", "source_pdf_sha256")
    op.drop_column("document_artifacts", "ocr_blocks_sha256")
    op.drop_column("document_artifacts", "ocr_markdown_sha256")
