"""enforce the exact production storage contract

Revision ID: 0090_exact_production_schema
Revises: 0089_symbolic_model_routes
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0090_exact_production_schema"
down_revision = "0089_symbolic_model_routes"
branch_labels = None
depends_on = None

_VECTOR_TABLES = ("document_chunks", "external_source_search_chunks")
_REBUILT_CONSTRAINT_NAMES = {
    (
        "arxiv_document_sources",
        "arxiv_document_sources_v2_document_id_fkey",
    ): "arxiv_document_sources_document_id_fkey",
    (
        "arxiv_document_sources",
        "arxiv_document_sources_v2_pkey",
    ): "arxiv_document_sources_pkey",
    (
        "document_statement_extraction_parts",
        "document_statement_extraction_parts_v2_document_id_fkey",
    ): "document_statement_extraction_parts_document_id_fkey",
    (
        "document_statement_extraction_parts",
        "document_statement_extraction_parts_v2_pkey",
    ): "document_statement_extraction_parts_pkey",
}


def upgrade() -> None:
    connection = op.get_bind()
    duplicate_memberships = int(
        connection.scalar(
            sa.text(
                """
                SELECT count(*) FROM (
                    SELECT project_id, document_id
                    FROM project_documents
                    GROUP BY project_id, document_id
                    HAVING count(*) > 1
                ) AS duplicate_memberships
                """
            )
        )
        or 0
    )
    if duplicate_memberships:
        raise RuntimeError(
            f"0090 found {duplicate_memberships} duplicate project-document "
            "membership key(s). Reconcile duplicate memberships before retrying; "
            "no schema changes were applied."
        )
    if connection.dialect.name == "postgresql":
        for table_name in _VECTOR_TABLES:
            mismatched = int(
                connection.scalar(
                    sa.text(
                        f"SELECT count(*) FROM {table_name} WHERE embedding IS NOT NULL "
                        "AND vector_dims(embedding) <> 1024"
                    )
                )
                or 0
            )
            if mismatched:
                raise RuntimeError(
                    f"0090 found {mismatched} {table_name} embedding row(s) outside "
                    "the required 1024-dimensional storage contract. Rebuild those "
                    "derived embeddings before retrying; no schema changes were applied."
                )

    if (
        not sa.inspect(connection)
        .get_pk_constraint("project_documents")
        .get("constrained_columns")
    ):
        op.create_primary_key(
            "project_documents_pkey",
            "project_documents",
            ["project_id", "document_id"],
        )
    if connection.dialect.name == "postgresql":
        _canonicalize_rebuild_constraint_names(connection)
        for table_name in _VECTOR_TABLES:
            op.execute(
                sa.text(
                    f"ALTER TABLE {table_name} ALTER COLUMN embedding TYPE "
                    "vector(1024) USING embedding::vector(1024)"
                )
            )

    op.drop_index(
        "ix_external_source_chunks_document", table_name="external_source_search_chunks"
    )
    op.drop_index(
        "ix_external_source_nlab_aliases_document",
        table_name="external_source_nlab_aliases",
    )
    for table_name in (
        "document_artifacts",
        "document_alignment_pages",
        "external_source_settings",
    ):
        with op.batch_alter_table(table_name) as batch:
            batch.drop_column("updated_at")
            batch.drop_column("created_at")
    with op.batch_alter_table("chat_threads") as batch:
        batch.drop_column("created_at")
    with op.batch_alter_table("project_documents") as batch:
        batch.drop_column("updated_at")
    with op.batch_alter_table("projects") as batch:
        batch.drop_column("updated_at")


def downgrade() -> None:
    raise RuntimeError(
        "0090 discards legacy timestamps and is irreversible. Restore a pre-0090 "
        "backup to roll back."
    )


def _canonicalize_rebuild_constraint_names(
    connection: sa.engine.Connection,
) -> None:
    """Remove temporary-table spellings left by atomic rebuild migrations."""

    preparer = connection.dialect.identifier_preparer
    lookup = sa.text(
        """
        SELECT EXISTS (
            SELECT 1
            FROM pg_constraint AS con
            JOIN pg_class AS table_class ON table_class.oid = con.conrelid
            JOIN pg_namespace AS namespace ON namespace.oid = table_class.relnamespace
            WHERE namespace.nspname = current_schema()
              AND table_class.relname = :table_name
              AND con.conname = :constraint_name
        )
        """
    )
    for (table_name, old_name), new_name in _REBUILT_CONSTRAINT_NAMES.items():
        if not connection.scalar(
            lookup,
            {"table_name": table_name, "constraint_name": old_name},
        ):
            continue
        connection.execute(
            sa.text(
                f"ALTER TABLE {preparer.quote(table_name)} "
                f"RENAME CONSTRAINT {preparer.quote(old_name)} "
                f"TO {preparer.quote(new_name)}"
            )
        )
