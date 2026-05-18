"""add hnsw inner product index

Revision ID: 0006_add_hnsw_inner_product_index
Revises: 0005_add_selection_alignment
Create Date: 2026-05-18 00:00:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "0006_add_hnsw_inner_product_index"
down_revision = "0005_add_selection_alignment"
branch_labels = None
depends_on = None

INDEX_NAME = "ix_document_chunks_embedding_hnsw_ip"


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(
            f"""
            CREATE INDEX CONCURRENTLY {INDEX_NAME}
            ON document_chunks
            USING hnsw (embedding vector_ip_ops)
            WITH (m = 16, ef_construction = 64)
            WHERE embedding IS NOT NULL
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
