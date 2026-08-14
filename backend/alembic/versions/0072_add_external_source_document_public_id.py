"""add opaque public external-source document identities

Revision ID: 0072_external_source_public_id
Revises: 0071_external_sources
"""

from __future__ import annotations

from base64 import urlsafe_b64encode
from hashlib import sha256

from alembic import op
import sqlalchemy as sa


revision = "0072_external_source_public_id"
down_revision = "0071_external_sources"
branch_labels = None
depends_on = None


def _public_id(source: str, source_key: str) -> str:
    digest = sha256(f"{source}\0{source_key}".encode("utf-8")).digest()
    return urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def upgrade() -> None:
    op.add_column(
        "external_source_documents",
        sa.Column("public_id", sa.String(length=43), nullable=True),
    )
    bind = op.get_bind()
    documents = sa.table(
        "external_source_documents",
        sa.column("id", sa.Uuid()),
        sa.column("source", sa.String()),
        sa.column("source_key", sa.String()),
        sa.column("public_id", sa.String()),
    )
    for row in bind.execute(
        sa.select(documents.c.id, documents.c.source, documents.c.source_key)
    ).mappings():
        bind.execute(
            documents.update()
            .where(documents.c.id == row["id"])
            .values(public_id=_public_id(row["source"], row["source_key"]))
        )
    with op.batch_alter_table("external_source_documents") as batch_op:
        batch_op.alter_column(
            "public_id",
            existing_type=sa.String(length=43),
            nullable=False,
        )
        batch_op.create_unique_constraint(
            "uq_external_source_document_public_id",
            ["source", "public_id"],
        )


def downgrade() -> None:
    with op.batch_alter_table("external_source_documents") as batch_op:
        batch_op.drop_constraint(
            "uq_external_source_document_public_id",
            type_="unique",
        )
        batch_op.drop_column("public_id")
