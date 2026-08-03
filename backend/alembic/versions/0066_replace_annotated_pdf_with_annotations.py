"""replace annotated PDF blobs with structured annotation snapshots

Revision ID: 0066_structured_annotations
Revises: 0065_chat_canonical_indexes
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0066_structured_annotations"
down_revision = "0065_chat_canonical_indexes"
branch_labels = None
depends_on = None


def _json_type() -> sa.types.TypeEngine[object]:
    if op.get_bind().dialect.name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    json_type = _json_type()
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(sa.Column("annotations_json", json_type, nullable=True))

    artifacts = sa.table(
        "document_artifacts",
        sa.column("annotations_json", json_type),
        sa.column("annotation_revision", sa.Integer()),
    )
    op.get_bind().execute(
        artifacts.update().values(
            annotations_json={
                "version": 1,
                "annotations": [],
                "deleted_annotation_ids": [],
            },
            annotation_revision=0,
        )
    )

    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.alter_column(
            "annotations_json",
            existing_type=json_type,
            nullable=False,
        )
        batch_op.drop_column("annotated_pdf")


def downgrade() -> None:
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(sa.Column("annotated_pdf", sa.LargeBinary(), nullable=True))
        batch_op.drop_column("annotations_json")
