"""add source-fenced RAG indexing authority

Revision ID: 0053_rag_indexing_authority
Revises: 0052_chat_canonical_revision
"""

from __future__ import annotations

import json
from uuid import uuid4

from alembic import op
import sqlalchemy as sa


revision = "0053_rag_indexing_authority"
down_revision = "0052_chat_canonical_revision"
branch_labels = None
depends_on = None


_COLUMNS = (
    sa.Column("rag_indexing_state", sa.String(length=11), nullable=True),
    sa.Column("rag_indexing_run_token", sa.Uuid(), nullable=True),
    sa.Column("rag_indexing_owner_task_id", sa.String(length=255), nullable=True),
    sa.Column("rag_indexing_celery_task_id", sa.String(length=255), nullable=True),
    sa.Column("rag_indexing_dispatch_token", sa.Uuid(), nullable=True),
    sa.Column("rag_indexing_request_id", sa.String(length=255), nullable=True),
    sa.Column(
        "rag_indexing_source_ocr_markdown_sha256", sa.String(length=64), nullable=True
    ),
    sa.Column(
        "rag_indexing_source_ocr_blocks_sha256", sa.String(length=64), nullable=True
    ),
    sa.Column("rag_indexing_source_pdf_sha256", sa.String(length=64), nullable=True),
    sa.Column("rag_indexing_plan_sha256", sa.String(length=64), nullable=True),
    sa.Column(
        "rag_indexing_lease_expires_at", sa.DateTime(timezone=True), nullable=True
    ),
)


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        for column in _COLUMNS:
            batch_op.add_column(column)

    bind = op.get_bind()
    rows = bind.execute(
        sa.text(
            "SELECT d.id, d.status, d.processing_progress_json, "
            "a.ocr_markdown_sha256, a.ocr_blocks_sha256, a.source_pdf_sha256, "
            "a.pdf_line_index_version, a.pdf_line_index_source_pdf_sha256, "
            "a.source_pdf IS NOT NULL AS has_pdf, "
            "a.ocr_markdown IS NOT NULL AS has_markdown, "
            "a.ocr_blocks_json IS NOT NULL AS has_blocks, "
            "a.pdf_line_index_json IS NOT NULL AS has_line_index "
            "FROM documents d LEFT JOIN document_artifacts a ON a.document_id = d.id"
        )
    ).mappings()
    for row in rows:
        if not all(
            row[key]
            for key in (
                "has_pdf",
                "has_markdown",
                "has_blocks",
                "has_line_index",
                "ocr_markdown_sha256",
                "ocr_blocks_sha256",
                "source_pdf_sha256",
            )
        ):
            continue
        if (
            row["pdf_line_index_version"] != 2
            or row["pdf_line_index_source_pdf_sha256"] != row["source_pdf_sha256"]
        ):
            continue
        total = bind.execute(
            sa.text(
                "SELECT count(id) FROM document_chunks WHERE document_id = :document_id"
            ),
            {"document_id": row["id"]},
        ).scalar_one()
        state = _legacy_state(row, total=int(total))
        if state is None:
            continue
        bind.execute(
            sa.text(
                "UPDATE documents SET rag_indexing_state = :state, "
                "rag_indexing_run_token = :run_token, "
                "rag_indexing_source_ocr_markdown_sha256 = :markdown_sha256, "
                "rag_indexing_source_ocr_blocks_sha256 = :blocks_sha256, "
                "rag_indexing_source_pdf_sha256 = :pdf_sha256 "
                "WHERE id = :document_id"
            ),
            {
                "state": state,
                "run_token": uuid4(),
                "markdown_sha256": row["ocr_markdown_sha256"],
                "blocks_sha256": row["ocr_blocks_sha256"],
                "pdf_sha256": row["source_pdf_sha256"],
                "document_id": row["id"],
            },
        )


def downgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        for column in reversed(_COLUMNS):
            batch_op.drop_column(column.name)


def _legacy_state(row, *, total: int) -> str | None:
    status = row["status"]
    if status == "indexed":
        # Historical manifests do not retain the deterministic chunk plan, so
        # source hashes and vector counts alone cannot prove safe completion.
        return None
    if status in {"indexing_failed", "chunks_pending"}:
        return "interrupted"
    if status == "indexing_pending" and (
        total > 0 or _is_indexing_progress(row["processing_progress_json"])
    ):
        return "interrupted"
    return None


def _json_object(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _is_indexing_progress(value) -> bool:
    return _json_object(value).get("phase") == "indexing"
