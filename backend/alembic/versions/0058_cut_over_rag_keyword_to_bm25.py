"""cut production RAG keyword retrieval over to pg_textsearch BM25

Revision ID: 0058_rag_keyword_bm25
Revises: 0057_restore_tex_origin
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0058_rag_keyword_bm25"
down_revision = "0057_restore_tex_origin"
branch_labels = None
depends_on = None


BM25_INDEX_NAME = "ix_document_chunks_search_text_english_bm25"
ENGLISH_GIN_INDEX_NAME = "ix_document_chunks_search_text_english_gin"
EXTENSION_NAME = "pg_textsearch"


def _require_pg_textsearch_preload(bind: sa.Connection) -> None:
    configured = bind.scalar(
        sa.text("SELECT current_setting('shared_preload_libraries')")
    )
    libraries = {
        library.strip()
        for library in str(configured or "").split(",")
        if library.strip()
    }
    if EXTENSION_NAME not in libraries:
        raise RuntimeError(
            "0058_rag_keyword_bm25 requires pg_textsearch in "
            "shared_preload_libraries; recreate or restart PostgreSQL with "
            "shared_preload_libraries including pg_textsearch, then retry the "
            "migration."
        )


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    _require_pg_textsearch_preload(bind)
    op.execute(f"CREATE EXTENSION IF NOT EXISTS {EXTENSION_NAME}")
    op.execute(
        f"""
        CREATE INDEX {BM25_INDEX_NAME}
        ON document_chunks
        USING bm25 (search_text)
        WITH (text_config='english')
        """
    )
    op.execute(f"DROP INDEX {ENGLISH_GIN_INDEX_NAME}")


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute(
        f"""
        CREATE INDEX {ENGLISH_GIN_INDEX_NAME}
        ON document_chunks
        USING gin (to_tsvector('english', search_text))
        """
    )
    op.execute(f"DROP INDEX {BM25_INDEX_NAME}")
    op.execute(f"DROP EXTENSION {EXTENSION_NAME}")
