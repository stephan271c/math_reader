"""add document chunks text search index

Revision ID: 0007_add_document_chunks_text_search_index
Revises: 0006_add_hnsw_inner_product_index
Create Date: 2026-05-18 00:00:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "0007_add_document_chunks_text_search_index"
down_revision = "0006_add_hnsw_inner_product_index"
branch_labels = None
depends_on = None

INDEX_NAME = "ix_document_chunks_text_search_gin"


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(
            f"""
            CREATE INDEX CONCURRENTLY {INDEX_NAME}
            ON document_chunks
            USING gin (to_tsvector('simple', text))
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
