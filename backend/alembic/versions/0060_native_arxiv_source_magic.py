"""store arXiv source magic as a native PostgreSQL enum

Revision ID: 0060_native_arxiv_source_magic
Revises: 0059_simplify_diagnostics
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0060_native_arxiv_source_magic"
down_revision = "0059_simplify_diagnostics"
branch_labels = None
depends_on = None


_ENUM_NAME = "arxiv_source_magic_type"
_ENUM_VALUES = ("gzip_tar", "tar", "gzip_tex", "tex", "pdf", "unknown")
_SOURCE_PAYLOAD_CHECK = (
    "(source_fetch_status = 'downloaded' AND source_archive IS NOT NULL "
    "AND source_size IS NOT NULL AND source_sha256 IS NOT NULL "
    "AND source_magic_type IN ('gzip_tar', 'tar', 'gzip_tex', 'tex')) OR "
    "(source_fetch_status IN ('unavailable', 'transient_failure') "
    "AND source_archive IS NULL AND source_size IS NULL "
    "AND source_sha256 IS NULL AND source_magic_type IS NULL)"
)
_SOURCE_PAYLOAD_CONSTRAINT = "ck_arxiv_sources_complete_downloaded_payload"


def _native_enum() -> postgresql.ENUM:
    return postgresql.ENUM(
        *_ENUM_VALUES,
        name=_ENUM_NAME,
        create_type=False,
    )


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    native_enum = _native_enum()
    op.drop_constraint(
        _SOURCE_PAYLOAD_CONSTRAINT,
        "arxiv_document_sources",
        type_="check",
    )
    native_enum.create(bind, checkfirst=False)
    op.alter_column(
        "arxiv_document_sources",
        "source_magic_type",
        existing_type=sa.String(length=32),
        type_=native_enum,
        existing_nullable=True,
        postgresql_using=f"source_magic_type::text::{_ENUM_NAME}",
    )
    op.create_check_constraint(
        _SOURCE_PAYLOAD_CONSTRAINT,
        "arxiv_document_sources",
        _SOURCE_PAYLOAD_CHECK,
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    native_enum = _native_enum()
    op.drop_constraint(
        _SOURCE_PAYLOAD_CONSTRAINT,
        "arxiv_document_sources",
        type_="check",
    )
    op.alter_column(
        "arxiv_document_sources",
        "source_magic_type",
        existing_type=native_enum,
        type_=sa.String(length=32),
        existing_nullable=True,
        postgresql_using="source_magic_type::text",
    )
    op.create_check_constraint(
        _SOURCE_PAYLOAD_CONSTRAINT,
        "arxiv_document_sources",
        _SOURCE_PAYLOAD_CHECK,
    )
    native_enum.drop(bind, checkfirst=False)
