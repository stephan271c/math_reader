"""simplify RAG authority around resumable embeddings

Revision ID: 0063_simplify_rag_resume
Revises: 0062_generation_owned_ocr_alignment
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0063_simplify_rag_resume"
down_revision = "0062_generation_owned_ocr_alignment"
branch_labels = None
depends_on = None


_REMOVED_COLUMNS = (
    sa.Column("rag_indexing_owner_task_id", sa.String(length=255), nullable=True),
    sa.Column("rag_indexing_celery_task_id", sa.String(length=255), nullable=True),
    sa.Column("rag_indexing_dispatch_token", sa.Uuid(), nullable=True),
    sa.Column("rag_indexing_request_id", sa.String(length=255), nullable=True),
)


def upgrade() -> None:
    bind = op.get_bind()

    # Old plan digests did not include the embedding contract. Interrupted
    # checkpoints therefore cannot safely be treated as the new cache key.
    bind.execute(
        sa.text(
            "DELETE FROM document_chunks WHERE document_id IN ("
            "SELECT id FROM documents WHERE rag_indexing_state IN "
            "('interrupted', 'queued', 'active'))"
        )
    )
    bind.execute(sa.text("UPDATE documents SET rag_indexing_plan_sha256 = NULL"))
    bind.execute(
        sa.text(
            "UPDATE documents SET processing_progress_json = NULL, "
            "status = CASE WHEN rag_indexing_state IN ('queued', 'active') "
            "THEN 'indexing_failed' ELSE status END, "
            "rag_indexing_state = CASE WHEN rag_indexing_state IN ('queued', 'active') "
            "THEN 'interrupted' ELSE rag_indexing_state END, "
            "rag_indexing_lease_expires_at = CASE "
            "WHEN rag_indexing_state IN ('queued', 'active') THEN NULL "
            "ELSE rag_indexing_lease_expires_at END "
            "WHERE rag_indexing_state IN ('interrupted', 'queued', 'active')"
        )
    )

    # Modern SQLite supports both operations directly. Avoid batch table
    # recreation here: dropping the old documents table would fire ON DELETE
    # cascades and erase otherwise unrelated historical child rows.
    op.alter_column(
        "documents",
        "rag_indexing_plan_sha256",
        new_column_name="rag_embedding_plan_key",
        existing_type=sa.String(length=64),
        existing_nullable=True,
    )
    for column in _REMOVED_COLUMNS:
        op.drop_column("documents", column.name)


def downgrade() -> None:
    for column in _REMOVED_COLUMNS:
        op.add_column("documents", column)
    op.alter_column(
        "documents",
        "rag_embedding_plan_key",
        new_column_name="rag_indexing_plan_sha256",
        existing_type=sa.String(length=64),
        existing_nullable=True,
    )
