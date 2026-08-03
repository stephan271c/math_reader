"""make OCR line geometry and alignment generation-owned

Revision ID: 0062_generation_owned_ocr_alignment
Revises: 0061_document_pipeline_generation
"""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from alembic import op
import sqlalchemy as sa


revision = "0062_generation_owned_ocr_alignment"
down_revision = "0061_document_pipeline_generation"
branch_labels = None
depends_on = None

_PDF_LINE_INDEX_VERSION = 2


def upgrade() -> None:
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(
            sa.Column("ocr_revision", sa.Integer(), nullable=False, server_default="0")
        )
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.alter_column(
            "ocr_revision",
            existing_type=sa.Integer(),
            existing_nullable=False,
            server_default=None,
        )

    with op.batch_alter_table("document_alignment_pages") as batch_op:
        batch_op.add_column(
            sa.Column("pipeline_generation_id", sa.Uuid(), nullable=True)
        )

    bind = op.get_bind()
    metadata = sa.MetaData()
    documents = sa.Table("documents", metadata, autoload_with=bind)
    artifacts = sa.Table("document_artifacts", metadata, autoload_with=bind)
    pages = sa.Table("document_alignment_pages", metadata, autoload_with=bind)

    stale_line_index_documents = tuple(
        bind.execute(
            sa.select(artifacts.c.document_id).where(
                artifacts.c.pdf_line_index_json.is_not(None),
                sa.or_(
                    artifacts.c.pdf_line_index_source_pdf_sha256.is_(None),
                    artifacts.c.source_pdf_sha256.is_(None),
                    artifacts.c.pdf_line_index_source_pdf_sha256
                    != artifacts.c.source_pdf_sha256,
                ),
            )
        ).scalars()
    )
    if stale_line_index_documents:
        bind.execute(
            artifacts.update()
            .where(artifacts.c.document_id.in_(stale_line_index_documents))
            .values(pdf_line_index_json=None, pdf_line_index_version=None)
        )

    legacy_ocr_rows = bind.execute(
        sa.select(
            artifacts.c.document_id,
            artifacts.c.source_pdf,
            artifacts.c.ocr_markdown,
            artifacts.c.ocr_blocks_json,
            artifacts.c.pdf_line_index_json,
            artifacts.c.pdf_line_index_version,
        )
    ).mappings()
    for row in legacy_ocr_rows:
        if _legacy_ocr_bundle_is_complete(row):
            bind.execute(
                artifacts.update()
                .where(artifacts.c.document_id == row["document_id"])
                .values(ocr_revision=1)
            )

    rows = bind.execute(
        sa.select(
            pages.c.document_id,
            pages.c.page_index,
            pages.c.alignment_version,
            pages.c.source_ocr_markdown_sha256,
            pages.c.source_ocr_blocks_sha256,
            pages.c.source_pdf_sha256,
            pages.c.alignment_json,
            documents.c.pipeline_generation_id,
            artifacts.c.ocr_markdown_sha256.label("artifact_ocr_markdown_sha256"),
            artifacts.c.ocr_blocks_sha256.label("artifact_ocr_blocks_sha256"),
            artifacts.c.source_pdf_sha256.label("artifact_source_pdf_sha256"),
        )
        .join(documents, documents.c.id == pages.c.document_id)
        .outerjoin(artifacts, artifacts.c.document_id == pages.c.document_id)
    ).mappings()
    for row in rows:
        if not _legacy_alignment_page_is_current(
            row,
            stale_line_index_documents=stale_line_index_documents,
        ):
            bind.execute(
                pages.delete().where(
                    pages.c.document_id == row["document_id"],
                    pages.c.page_index == row["page_index"],
                )
            )
            continue
        generation_id = row["pipeline_generation_id"]
        payload = dict(row["alignment_json"])
        payload.pop("source_hashes", None)
        payload["pipeline_generation_id"] = str(UUID(str(generation_id)))
        payload["version"] = 5
        bind.execute(
            pages.update()
            .where(
                pages.c.document_id == row["document_id"],
                pages.c.page_index == row["page_index"],
            )
            .values(
                pipeline_generation_id=generation_id,
                alignment_json=payload,
            )
        )

    with op.batch_alter_table("document_alignment_pages") as batch_op:
        batch_op.alter_column(
            "pipeline_generation_id",
            existing_type=sa.Uuid(),
            nullable=False,
        )
        batch_op.drop_column("source_pdf_sha256")
        batch_op.drop_column("source_ocr_blocks_sha256")
        batch_op.drop_column("source_ocr_markdown_sha256")

    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.drop_column("pdf_line_index_source_pdf_sha256")


def _legacy_ocr_bundle_is_complete(row: Mapping[str, object]) -> bool:
    source_pdf = row["source_pdf"]
    markdown = row["ocr_markdown"]
    return bool(
        isinstance(source_pdf, (bytes, bytearray, memoryview))
        and source_pdf
        and isinstance(markdown, str)
        and markdown.strip()
        and row["ocr_blocks_json"] is not None
        and row["pdf_line_index_json"] is not None
        and row["pdf_line_index_version"] == _PDF_LINE_INDEX_VERSION
    )


def _legacy_alignment_page_is_current(
    row: Mapping[str, object],
    *,
    stale_line_index_documents: tuple[object, ...],
) -> bool:
    payload = row["alignment_json"]
    if not isinstance(payload, dict):
        return False
    source_hashes = payload.get("source_hashes")
    if not isinstance(source_hashes, dict):
        return False
    if not all(
        _is_canonical_sha256(source_hashes.get(field_name))
        for field_name in (
            "ocr_markdown_sha256",
            "ocr_blocks_sha256",
            "source_pdf_sha256",
        )
    ):
        return False
    return bool(
        row["document_id"] not in stale_line_index_documents
        and row["alignment_version"] == 9
        and payload.get("version") == 4
        and payload.get("source_alignment_version") == 9
        and payload.get("document_id") == str(UUID(str(row["document_id"])))
        and payload.get("page_index") == row["page_index"]
        and row["source_ocr_markdown_sha256"]
        == row["artifact_ocr_markdown_sha256"]
        == source_hashes.get("ocr_markdown_sha256")
        and row["source_ocr_blocks_sha256"]
        == row["artifact_ocr_blocks_sha256"]
        == source_hashes.get("ocr_blocks_sha256")
        and row["source_pdf_sha256"]
        == row["artifact_source_pdf_sha256"]
        == source_hashes.get("source_pdf_sha256")
    )


def _is_canonical_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def downgrade() -> None:
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(
            sa.Column(
                "pdf_line_index_source_pdf_sha256",
                sa.String(length=64),
                nullable=True,
            )
        )
    op.execute(
        "UPDATE document_artifacts "
        "SET pdf_line_index_source_pdf_sha256 = source_pdf_sha256 "
        "WHERE pdf_line_index_json IS NOT NULL"
    )

    # Pre-generation alignment readers cannot establish the removed source-hash
    # identity. Alignment rows are derived and are rebuilt on demand.
    op.execute("DELETE FROM document_alignment_pages")
    with op.batch_alter_table("document_alignment_pages") as batch_op:
        batch_op.add_column(
            sa.Column("source_ocr_markdown_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("source_ocr_blocks_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("source_pdf_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.drop_column("pipeline_generation_id")
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.drop_column("ocr_revision")
