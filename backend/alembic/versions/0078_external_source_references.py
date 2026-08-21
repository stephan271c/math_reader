"""materialize readable external-source projections and forward references

Revision ID: 0078_external_references
Revises: 0077_external_source_labels
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0078_external_references"
down_revision = "0077_external_source_labels"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str) -> sa.types.TypeEngine[object]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _string_list_type(dialect_name: str) -> sa.types.TypeEngine[object]:
    return postgresql.ARRAY(sa.Text()) if dialect_name == "postgresql" else sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    # This index is explicitly predeployment. Rebuild every derived row so no
    # legacy canonical-text vector can masquerade as a model-text vector.
    # Delete children explicitly because SQLite migration connections do not
    # universally enforce foreign-key cascades.
    bind.execute(sa.text("DELETE FROM external_source_search_chunks"))
    bind.execute(sa.text("DELETE FROM external_source_sections"))
    bind.execute(sa.text("DELETE FROM external_source_documents"))
    bind.execute(
        sa.text("UPDATE external_source_sync_states SET upstream_commit = NULL")
    )

    with op.batch_alter_table("external_source_search_chunks") as batch:
        batch.add_column(sa.Column("model_text", sa.Text(), nullable=False))
        batch.add_column(sa.Column("start_offset", sa.Integer(), nullable=False))
        batch.add_column(sa.Column("end_offset", sa.Integer(), nullable=False))
        batch.add_column(
            sa.Column("references_json", _json_type(dialect_name), nullable=False)
        )

    op.create_table(
        "external_source_link_occurrences",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("syntax", sa.String(32), nullable=False),
        sa.Column("relation", sa.String(32), nullable=False),
        sa.Column("raw_target", sa.Text(), nullable=False),
        sa.Column("display_text", sa.Text(), nullable=False),
        sa.Column("fragment", sa.Text(), nullable=True),
        sa.Column("resolution_status", sa.String(32), nullable=False),
        sa.Column("target_source", sa.String(32), nullable=True),
        sa.Column("target_title", sa.Text(), nullable=True),
        sa.Column("target_source_key", sa.String(1024), nullable=True),
        sa.Column("target_section_key", sa.String(1024), nullable=True),
        sa.Column("source_chunk_keys", _string_list_type(dialect_name), nullable=False),
        sa.CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset",
            name="ck_external_source_link_occurrence_offsets",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "ordinal", name="uq_external_source_link_occurrence_order"
        ),
    )
    op.create_index(
        "ix_external_source_link_occurrences_target",
        "external_source_link_occurrences",
        ["target_source", "target_source_key", "target_section_key"],
    )


def downgrade() -> None:
    op.drop_table("external_source_link_occurrences")
    with op.batch_alter_table("external_source_search_chunks") as batch:
        batch.drop_column("references_json")
        batch.drop_column("end_offset")
        batch.drop_column("start_offset")
        batch.drop_column("model_text")
