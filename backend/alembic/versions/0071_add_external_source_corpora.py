"""add mutable local mathematical external-source corpora

Revision ID: 0071_external_sources
Revises: 0070_llm_task_selections
"""

from __future__ import annotations

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0071_external_sources"
down_revision = "0070_llm_task_selections"
branch_labels = None
depends_on = None

BM25_INDEX_NAME = "ix_external_source_chunks_search_text_english_bm25"


def _string_list_type(dialect_name: str) -> sa.types.TypeEngine[object]:
    if dialect_name == "postgresql":
        return postgresql.ARRAY(sa.Text())
    return sa.JSON()


def _embedding_type(dialect_name: str) -> sa.types.TypeEngine[object]:
    if dialect_name == "postgresql":
        return Vector(1024)
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    string_list = _string_list_type(dialect_name)
    timestamp = sa.DateTime(timezone=True)
    now = sa.text("CURRENT_TIMESTAMP")
    source_check = "source IN ('nlab', 'stacks')"

    op.create_table(
        "external_source_sync_states",
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("upstream_commit", sa.String(64), nullable=False),
        sa.Column("last_synced_at", timestamp, nullable=False),
        sa.Column("created_at", timestamp, server_default=now, nullable=False),
        sa.Column("updated_at", timestamp, server_default=now, nullable=False),
        sa.CheckConstraint(source_check, name="ck_external_source_sync_states_source"),
        sa.PrimaryKeyConstraint("source"),
    )
    op.create_table(
        "external_source_documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("source_key", sa.String(1024), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("normalized_title", sa.Text(), nullable=False),
        sa.Column("canonical_url", sa.Text(), nullable=False),
        sa.Column("raw_source", sa.Text(), nullable=False),
        sa.Column("markdown", sa.Text(), nullable=False),
        sa.Column("created_at", timestamp, server_default=now, nullable=False),
        sa.Column("updated_at", timestamp, server_default=now, nullable=False),
        sa.CheckConstraint(source_check, name="ck_external_source_documents_source"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "source", "source_key", name="uq_external_source_document_key"
        ),
    )
    op.create_index(
        "ix_external_source_documents_source_normalized_title",
        "external_source_documents",
        ["source", "normalized_title"],
    )
    op.create_table(
        "external_source_sections",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("section_key", sa.String(1024), nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("heading_path", string_list, nullable=False),
        sa.Column("parent_key", sa.String(1024), nullable=True),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("tag", sa.String(32), nullable=True),
        sa.Column("linked_section_keys", string_list, nullable=False),
        sa.CheckConstraint(source_check, name="ck_external_source_sections_source"),
        sa.CheckConstraint(
            "start_offset >= 0 AND end_offset >= start_offset",
            name="ck_external_source_sections_offsets",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "section_key", name="uq_external_source_section_key"
        ),
    )
    op.create_index(
        "ix_external_source_sections_source_tag",
        "external_source_sections",
        ["source", "tag"],
    )
    op.create_table(
        "external_source_search_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("chunk_key", sa.String(1024), nullable=False),
        sa.Column("represented_section_keys", string_list, nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("heading_path", string_list, nullable=False),
        sa.Column("canonical_text", sa.Text(), nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column(
            "is_oversized", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("diagnostics", string_list, nullable=False),
        sa.Column("embedding", _embedding_type(dialect_name), nullable=True),
        sa.CheckConstraint(source_check, name="ck_external_source_chunks_source"),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "chunk_key", name="uq_external_source_chunk_key"
        ),
    )
    op.create_index(
        "ix_external_source_chunks_source",
        "external_source_search_chunks",
        ["source"],
    )
    if dialect_name == "postgresql":
        op.execute(
            f"CREATE INDEX {BM25_INDEX_NAME} ON external_source_search_chunks "
            "USING bm25 (search_text) WITH (text_config='english')"
        )


def downgrade() -> None:
    op.drop_table("external_source_search_chunks")
    op.drop_table("external_source_sections")
    op.drop_table("external_source_documents")
    op.drop_table("external_source_sync_states")
