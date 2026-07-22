"""harden arxiv source payload invariants

Revision ID: 0043_harden_arxiv_source_invariants
Revises: 0042_add_arxiv_document_sources
"""

from alembic import op


revision = "0043_harden_arxiv_source_invariants"
down_revision = "0042_add_arxiv_document_sources"
branch_labels = None
depends_on = None

_CHECK = (
    "(source_fetch_status = 'downloaded' AND source_archive IS NOT NULL "
    "AND source_size IS NOT NULL AND source_sha256 IS NOT NULL "
    "AND source_magic_type IN ('gzip_tar', 'tar', 'gzip_tex', 'tex')) OR "
    "(source_fetch_status IN ('unavailable', 'transient_failure') "
    "AND source_archive IS NULL AND source_size IS NULL "
    "AND source_sha256 IS NULL AND source_magic_type IS NULL)"
)


def upgrade() -> None:
    op.execute(
        "UPDATE arxiv_document_sources SET source_archive = NULL, source_size = NULL, "
        "source_sha256 = NULL, source_magic_type = NULL "
        "WHERE source_fetch_status != 'downloaded'"
    )
    with op.batch_alter_table("arxiv_document_sources") as batch_op:
        batch_op.create_check_constraint(
            "ck_arxiv_sources_complete_downloaded_payload", _CHECK
        )


def downgrade() -> None:
    with op.batch_alter_table("arxiv_document_sources") as batch_op:
        batch_op.drop_constraint(
            "ck_arxiv_sources_complete_downloaded_payload", type_="check"
        )
