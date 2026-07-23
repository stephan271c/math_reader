"""persist canonical PDF line index with OCR artifacts

Revision ID: 0044_add_pdf_line_index_artifact
Revises: 0043_harden_arxiv_source_invariants
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0044_add_pdf_line_index_artifact"
down_revision = "0043_harden_arxiv_source_invariants"
branch_labels = None
depends_on = None


def _json_type() -> sa.JSON:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.add_column(
            sa.Column("pdf_line_index_json", _json_type(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("pdf_line_index_version", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                "pdf_line_index_source_pdf_sha256",
                sa.String(length=64),
                nullable=True,
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("document_artifacts") as batch_op:
        batch_op.drop_column("pdf_line_index_source_pdf_sha256")
        batch_op.drop_column("pdf_line_index_version")
        batch_op.drop_column("pdf_line_index_json")
