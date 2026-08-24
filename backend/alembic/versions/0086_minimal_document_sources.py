"""reduce imported-document source metadata to product identity

Revision ID: 0086_minimal_document_sources
Revises: 0085_processing_checkpoints
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import json
import re

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0086_minimal_document_sources"
down_revision = "0085_processing_checkpoints"
branch_labels = None
depends_on = None


_ENUM_NAME = "arxiv_source_magic_type"
_ENUM_VALUES = ("gzip_tar", "tar", "gzip_tex", "tex", "pdf", "unknown")
_LEGACY_TEX_PROMOTION_STATUSES = {"statements_pending", "statement_failed"}
_RUNTIME_TEX_CHECKPOINT_STATUSES = {
    "ocr_pending",
    "ocr_ready",
    *_LEGACY_TEX_PROMOTION_STATUSES,
}
_MODERN_ID_RE = re.compile(
    r"(?P<year>\d{2})(?P<month>\d{2})\."
    r"(?P<sequence>\d{4,5})v(?P<version>[1-9]\d*)"
)
_LEGACY_ID_RE = re.compile(
    r"(?P<archive>[a-z]+(?:-[a-z]+)*)/"
    r"(?P<year>\d{2})(?P<month>\d{2})(?P<sequence>\d{3})"
    r"v(?P<version>[1-9]\d*)"
)
_LEGACY_ARCHIVES = frozenset(
    {
        "acc-phys",
        "adap-org",
        "alg-geom",
        "ao-sci",
        "astro-ph",
        "atom-ph",
        "bayes-an",
        "chao-dyn",
        "chem-ph",
        "cmp-lg",
        "comp-gas",
        "cond-mat",
        "cs",
        "dg-ga",
        "funct-an",
        "gr-qc",
        "hep-ex",
        "hep-lat",
        "hep-ph",
        "hep-th",
        "math",
        "math-ph",
        "mtrl-th",
        "nlin",
        "nucl-ex",
        "nucl-th",
        "patt-sol",
        "physics",
        "plasm-ph",
        "q-alg",
        "q-bio",
        "q-fin",
        "quant-ph",
        "solv-int",
        "stat",
        "supr-con",
    }
)


def upgrade() -> None:
    connection = op.get_bind()
    metadata = sa.MetaData()
    sources = sa.Table("arxiv_document_sources", metadata, autoload_with=connection)
    rows = list(
        connection.execute(
            sa.select(
                sources.c.document_id,
                sources.c.base_id,
                sources.c.requested_version,
                sources.c.resolved_arxiv_id,
                sources.c.resolved_version,
                sources.c.abstract_url,
                sources.c.pdf_url,
                sources.c.source_url,
            )
        ).mappings()
    )
    for row in rows:
        _validate_legacy_identity(row)

    _discard_unowned_tex_checkpoints(connection)
    _copy_missing_active_tex_checkpoints(connection)
    op.create_table(
        "arxiv_document_sources_v2",
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("arxiv_id", sa.String(72), nullable=False),
    )
    minimal = sa.Table(
        "arxiv_document_sources_v2", sa.MetaData(), autoload_with=connection
    )
    if rows:
        connection.execute(
            minimal.insert(),
            [
                {
                    "document_id": row["document_id"],
                    "arxiv_id": row["resolved_arxiv_id"],
                }
                for row in rows
            ],
        )
    op.drop_table("arxiv_document_sources")
    op.rename_table("arxiv_document_sources_v2", "arxiv_document_sources")
    if connection.dialect.name == "postgresql":
        _native_enum().drop(connection, checkfirst=True)

    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(
            sa.Column(
                "media_type",
                sa.String(255),
                nullable=False,
                server_default="application/pdf",
            )
        )
        batch_op.drop_column("checksum_sha256")
        batch_op.drop_column("file_size")
        batch_op.drop_column("updated_at")
        batch_op.drop_column("created_at")


def downgrade() -> None:
    connection = op.get_bind()
    metadata = sa.MetaData()
    minimal = sa.Table("arxiv_document_sources", metadata, autoload_with=connection)
    rows = list(connection.execute(sa.select(minimal)).mappings())

    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(sa.Column("file_size", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("checksum_sha256", sa.String(64), nullable=True))
        batch_op.add_column(
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True)
        )

    downgrade_metadata = sa.MetaData()
    documents = sa.Table("documents", downgrade_metadata, autoload_with=connection)
    artifacts = sa.Table(
        "document_artifacts", downgrade_metadata, autoload_with=connection
    )
    memberships = sa.Table(
        "project_documents", downgrade_metadata, autoload_with=connection
    )
    earliest_membership = (
        sa.select(
            memberships.c.document_id,
            sa.func.min(memberships.c.created_at).label("created_at"),
        )
        .group_by(memberships.c.document_id)
        .subquery()
    )
    migration_time = datetime.now(UTC)
    document_rows = connection.execute(
        sa.select(
            documents.c.id,
            artifacts.c.source_pdf,
            earliest_membership.c.created_at,
        )
        .outerjoin(artifacts, artifacts.c.document_id == documents.c.id)
        .outerjoin(
            earliest_membership,
            earliest_membership.c.document_id == documents.c.id,
        )
    ).mappings()
    for row in document_rows:
        payload_value = row["source_pdf"]
        payload = (
            bytes(payload_value)
            if isinstance(payload_value, (bytes, bytearray, memoryview))
            else b""
        )
        created_at = row["created_at"] or migration_time
        connection.execute(
            documents.update()
            .where(documents.c.id == row["id"])
            .values(
                file_size=len(payload),
                checksum_sha256=hashlib.sha256(payload).hexdigest(),
                created_at=created_at,
                updated_at=created_at,
            )
        )
    with op.batch_alter_table("documents") as batch_op:
        batch_op.alter_column("file_size", existing_type=sa.Integer(), nullable=False)
        batch_op.alter_column(
            "checksum_sha256", existing_type=sa.String(64), nullable=False
        )
        batch_op.alter_column(
            "created_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        )
        batch_op.alter_column(
            "updated_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        )
        batch_op.drop_column("media_type")

    if connection.dialect.name == "postgresql":
        _native_enum().create(connection, checkfirst=True)
    op.create_table(
        "arxiv_document_sources_v1",
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("base_id", sa.String(64), nullable=False),
        sa.Column("requested_version", sa.Integer(), nullable=True),
        sa.Column("resolved_arxiv_id", sa.String(72), nullable=False),
        sa.Column("resolved_version", sa.Integer(), nullable=False),
        sa.Column("abstract_url", sa.Text(), nullable=False),
        sa.Column("pdf_url", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("metadata_title", sa.Text(), nullable=True),
        sa.Column("license_uri", sa.Text(), nullable=True),
        sa.Column("source_fetch_status", sa.String(32), nullable=False),
        sa.Column("source_fetch_diagnostic", sa.String(255), nullable=False),
        sa.Column("source_archive", sa.LargeBinary(), nullable=True),
        sa.Column("source_size", sa.Integer(), nullable=True),
        sa.Column("source_magic_type", _source_magic_type(connection), nullable=True),
        sa.Column("source_sha256", sa.String(64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "requested_version IS NULL OR requested_version >= 1",
            name="ck_arxiv_sources_requested_version_positive",
        ),
        sa.CheckConstraint(
            "resolved_version >= 1",
            name="ck_arxiv_sources_resolved_version_positive",
        ),
        sa.CheckConstraint(
            "source_fetch_status IN ('downloaded', 'unavailable', 'transient_failure')",
            name="ck_arxiv_sources_fetch_status",
        ),
        sa.CheckConstraint(
            "(source_fetch_status = 'downloaded' AND source_archive IS NOT NULL "
            "AND source_size IS NOT NULL AND source_sha256 IS NOT NULL "
            "AND source_magic_type IN ('gzip_tar', 'tar', 'gzip_tex', 'tex')) OR "
            "(source_fetch_status IN ('unavailable', 'transient_failure') "
            "AND source_archive IS NULL AND source_size IS NULL "
            "AND source_sha256 IS NULL AND source_magic_type IS NULL)",
            name="ck_arxiv_sources_complete_downloaded_payload",
        ),
    )
    legacy = sa.Table(
        "arxiv_document_sources_v1", sa.MetaData(), autoload_with=connection
    )
    restored = []
    for row in rows:
        base_id, version = _parse_exact_id(row["arxiv_id"])
        restored.append(
            {
                "document_id": row["document_id"],
                "base_id": base_id,
                "requested_version": version,
                "resolved_arxiv_id": row["arxiv_id"],
                "resolved_version": version,
                "abstract_url": f"https://arxiv.org/abs/{row['arxiv_id']}",
                "pdf_url": f"https://arxiv.org/pdf/{row['arxiv_id']}.pdf",
                "source_url": f"https://arxiv.org/e-print/{row['arxiv_id']}",
                "source_fetch_status": "unavailable",
                "source_fetch_diagnostic": "source_not_retained",
            }
        )
    if restored:
        connection.execute(legacy.insert(), restored)
    op.drop_table("arxiv_document_sources")
    op.rename_table("arxiv_document_sources_v1", "arxiv_document_sources")


def _validate_legacy_identity(row: sa.RowMapping) -> None:
    try:
        exact_id = row["resolved_arxiv_id"]
        base_id, version = _parse_exact_id(exact_id)
        valid = (
            row["base_id"] == base_id
            and row["resolved_version"] == version
            and row["requested_version"] in {None, version}
            and row["abstract_url"] == f"https://arxiv.org/abs/{exact_id}"
            and row["pdf_url"] == f"https://arxiv.org/pdf/{exact_id}.pdf"
            and row["source_url"] == f"https://arxiv.org/e-print/{exact_id}"
        )
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise RuntimeError(
            "Cannot minimize arXiv source metadata: contradictory identity "
            "projections require re-import."
        )


def _parse_exact_id(value: object) -> tuple[str, int]:
    if not isinstance(value, str):
        raise ValueError("invalid exact arXiv id")
    match = _MODERN_ID_RE.fullmatch(value)
    if match is not None:
        year_month = int(match["year"]), int(match["month"])
        sequence = match["sequence"]
        expected_length = 4 if year_month < (15, 1) else 5
        if (
            not 1 <= year_month[1] <= 12
            or year_month < (7, 4)
            or len(sequence) != expected_length
            or int(sequence) == 0
        ):
            raise ValueError("invalid exact arXiv id")
    else:
        match = _LEGACY_ID_RE.fullmatch(value)
        if (
            match is None
            or match["archive"] not in _LEGACY_ARCHIVES
            or not 1 <= int(match["month"]) <= 12
            or int(match["sequence"]) == 0
        ):
            raise ValueError("invalid exact arXiv id")
    suffix = f"v{match['version']}"
    return value.removesuffix(suffix), int(match["version"])


def _copy_missing_active_tex_checkpoints(connection) -> None:
    """Retain only source inputs owned by admitted legacy statement work."""

    metadata = sa.MetaData()
    documents = sa.Table("documents", metadata, autoload_with=connection)
    sources = sa.Table("arxiv_document_sources", metadata, autoload_with=connection)
    checkpoints = sa.Table(
        "document_tex_source_checkpoints", metadata, autoload_with=connection
    )
    expires_at = datetime.now(UTC) + timedelta(hours=24)
    rows = connection.execute(
        sa.select(
            sources.c.document_id,
            sources.c.source_archive,
            sources.c.source_magic_type,
            sources.c.source_sha256,
            documents.c.pipeline_generation_id,
            documents.c.status,
        ).join(documents, documents.c.id == sources.c.document_id)
    ).mappings()
    for row in rows:
        archive_value = row["source_archive"]
        archive = (
            bytes(archive_value)
            if isinstance(archive_value, (bytes, bytearray, memoryview))
            else None
        )
        magic_type = row["source_magic_type"]
        if (
            row["status"] not in _LEGACY_TEX_PROMOTION_STATUSES
            or not archive
            or magic_type is None
        ):
            continue
        exists = connection.scalar(
            sa.select(sa.func.count())
            .select_from(checkpoints)
            .where(
                checkpoints.c.document_id == row["document_id"],
                checkpoints.c.pipeline_generation_id == row["pipeline_generation_id"],
            )
        )
        if exists:
            continue
        archive_sha = row["source_sha256"] or hashlib.sha256(archive).hexdigest()
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "source_magic_type": str(magic_type),
                    "source_sha256": archive_sha,
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        connection.execute(
            checkpoints.insert().values(
                document_id=row["document_id"],
                pipeline_generation_id=row["pipeline_generation_id"],
                input_fingerprint=fingerprint,
                source_archive=archive,
                source_magic_type=str(magic_type),
                expires_at=expires_at,
            )
        )


def _discard_unowned_tex_checkpoints(connection) -> None:
    """Remove checkpoints without a current admitted processing owner.

    Migration 0085 does not promote OCR-status archives. A current-generation
    OCR-status row present afterward was staged by the runtime for a pipeline
    that also admitted statement work, so it remains a valid temporary input.
    """

    metadata = sa.MetaData()
    documents = sa.Table("documents", metadata, autoload_with=connection)
    checkpoints = sa.Table(
        "document_tex_source_checkpoints", metadata, autoload_with=connection
    )
    current_checkpoint_owner = sa.exists(
        sa.select(documents.c.id).where(
            documents.c.id == checkpoints.c.document_id,
            documents.c.pipeline_generation_id == checkpoints.c.pipeline_generation_id,
            documents.c.status.in_(_RUNTIME_TEX_CHECKPOINT_STATUSES),
        )
    )
    connection.execute(checkpoints.delete().where(~current_checkpoint_owner))


def _native_enum() -> postgresql.ENUM:
    return postgresql.ENUM(*_ENUM_VALUES, name=_ENUM_NAME, create_type=False)


def _source_magic_type(connection) -> sa.types.TypeEngine:
    return _native_enum() if connection.dialect.name == "postgresql" else sa.String(32)
