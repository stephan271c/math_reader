"""use English stemming for normalized RAG full-text search

Revision ID: 0055_use_english_rag_fts
Revises: 0054_repair_observability_cost
"""

from __future__ import annotations

from alembic import op


revision = "0055_use_english_rag_fts"
down_revision = "0054_repair_observability_cost"
branch_labels = None
depends_on = None


SIMPLE_INDEX_NAME = "ix_document_chunks_search_text_gin"
ENGLISH_INDEX_NAME = "ix_document_chunks_search_text_english_gin"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(
            f"""
            CREATE INDEX CONCURRENTLY {ENGLISH_INDEX_NAME}
            ON document_chunks
            USING gin (to_tsvector('english', search_text))
            """
        )

    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {SIMPLE_INDEX_NAME}")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(
            f"""
            CREATE INDEX CONCURRENTLY {SIMPLE_INDEX_NAME}
            ON document_chunks
            USING gin (to_tsvector('simple', search_text))
            """
        )

    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {ENGLISH_INDEX_NAME}")
