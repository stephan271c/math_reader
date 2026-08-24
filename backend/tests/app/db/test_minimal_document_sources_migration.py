from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
import sqlalchemy as sa

from tests.app.db.migration_test_support import load_migration_module


def _legacy_schema(connection) -> None:
    metadata = sa.MetaData()
    documents = sa.Table(
        "documents",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("original_filename", sa.String(255), nullable=False),
        sa.Column("file_size", sa.Integer(), nullable=False),
        sa.Column("checksum_sha256", sa.String(64), nullable=False),
        sa.Column("pipeline_generation_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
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
    )
    sa.Table(
        "arxiv_document_sources",
        metadata,
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey(documents.c.id, ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("base_id", sa.String(64), nullable=False),
        sa.Column("requested_version", sa.Integer()),
        sa.Column("resolved_arxiv_id", sa.String(72), nullable=False),
        sa.Column("resolved_version", sa.Integer(), nullable=False),
        sa.Column("abstract_url", sa.Text(), nullable=False),
        sa.Column("pdf_url", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("metadata_title", sa.Text()),
        sa.Column("license_uri", sa.Text()),
        sa.Column("source_fetch_status", sa.String(32), nullable=False),
        sa.Column("source_fetch_diagnostic", sa.String(255), nullable=False),
        sa.Column("source_archive", sa.LargeBinary()),
        sa.Column("source_size", sa.Integer()),
        sa.Column("source_magic_type", sa.String(32)),
        sa.Column("source_sha256", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
    )
    sa.Table(
        "document_artifacts",
        metadata,
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey(documents.c.id, ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("source_pdf", sa.LargeBinary()),
    )
    sa.Table(
        "document_tex_source_checkpoints",
        metadata,
        sa.Column("document_id", sa.Uuid(), primary_key=True),
        sa.Column("pipeline_generation_id", sa.Uuid(), primary_key=True),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("source_archive", sa.LargeBinary(), nullable=False),
        sa.Column("source_magic_type", sa.String(32), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    sa.Table(
        "project_documents",
        metadata,
        sa.Column("project_id", sa.Uuid(), primary_key=True),
        sa.Column(
            "document_id",
            sa.Uuid(),
            sa.ForeignKey(documents.c.id, ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    metadata.create_all(connection)


def _run_migration(connection, operation: str) -> None:
    module = load_migration_module("0086_minimal_document_sources.py")
    module.op = Operations(MigrationContext.configure(connection))
    getattr(module, operation)()


def _insert_document(connection, *, status: str) -> object:
    document_id = uuid4().hex
    connection.execute(
        sa.text(
            "INSERT INTO documents ("
            "id, title, original_filename, file_size, checksum_sha256, "
            "pipeline_generation_id, status"
            ") VALUES ("
            ":id, 'Imported paper', 'paper.pdf', 17, :checksum, "
            ":generation_id, :status)"
        ),
        {
            "id": document_id,
            "checksum": "a" * 64,
            "generation_id": uuid4().hex,
            "status": status,
        },
    )
    return document_id


def _insert_arxiv_source(
    connection,
    *,
    document_id: object,
    exact_id: str,
    base_id: str,
    version: int,
    source_url: str | None = None,
    archive: bytes | None = None,
) -> None:
    connection.execute(
        sa.text(
            "INSERT INTO arxiv_document_sources ("
            "document_id, base_id, requested_version, resolved_arxiv_id, "
            "resolved_version, abstract_url, pdf_url, source_url, "
            "source_fetch_status, source_fetch_diagnostic, source_archive, "
            "source_size, source_magic_type, source_sha256"
            ") VALUES ("
            ":document_id, :base_id, NULL, :exact_id, :version, :abstract_url, "
            ":pdf_url, :source_url, :fetch_status, :diagnostic, :archive, "
            ":source_size, :magic_type, :source_sha256)"
        ),
        {
            "document_id": document_id,
            "base_id": base_id,
            "exact_id": exact_id,
            "version": version,
            "abstract_url": f"https://arxiv.org/abs/{exact_id}",
            "pdf_url": f"https://arxiv.org/pdf/{exact_id}.pdf",
            "source_url": source_url or f"https://arxiv.org/e-print/{exact_id}",
            "fetch_status": "downloaded" if archive else "unavailable",
            "diagnostic": "source_downloaded" if archive else "source_404",
            "archive": archive,
            "source_size": len(archive) if archive else None,
            "magic_type": "tex" if archive else None,
            "source_sha256": "b" * 64 if archive else None,
        },
    )


def _insert_tex_checkpoint(
    connection,
    *,
    document_id: object,
    archive: bytes,
    generation_id: object | None = None,
) -> None:
    if generation_id is None:
        generation_id = connection.scalar(
            sa.text(
                "SELECT pipeline_generation_id FROM documents WHERE id = :document_id"
            ),
            {"document_id": document_id},
        )
    connection.execute(
        sa.text(
            "INSERT INTO document_tex_source_checkpoints ("
            "document_id, pipeline_generation_id, input_fingerprint, "
            "source_archive, source_magic_type, expires_at"
            ") VALUES ("
            ":document_id, :generation_id, :fingerprint, :archive, 'tex', :expires_at"
            ")"
        ),
        {
            "document_id": document_id,
            "generation_id": generation_id,
            "fingerprint": hashlib.sha256(archive).hexdigest(),
            "archive": archive,
            "expires_at": datetime.now(UTC) + timedelta(hours=24),
        },
    )


def test_minimal_source_migration_keeps_exact_ids_and_admitted_tex_only() -> None:
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _legacy_schema(connection)
        active_id = _insert_document(connection, status="statements_pending")
        failed_id = _insert_document(connection, status="statement_failed")
        ocr_pending_id = _insert_document(connection, status="ocr_pending")
        ocr_ready_id = _insert_document(connection, status="ocr_ready")
        runtime_ocr_pending_id = _insert_document(connection, status="ocr_pending")
        runtime_ocr_ready_id = _insert_document(connection, status="ocr_ready")
        inactive_id = _insert_document(connection, status="indexed")
        idle_uploaded_id = _insert_document(connection, status="uploaded")
        stale_generation_id = _insert_document(connection, status="statements_pending")
        membership_created_at = datetime(2025, 4, 3, tzinfo=UTC)
        connection.execute(
            sa.text(
                "INSERT INTO project_documents "
                "(project_id, document_id, created_at) "
                "VALUES (:project_id, :document_id, :created_at)"
            ),
            {
                "project_id": uuid4().hex,
                "document_id": active_id,
                "created_at": membership_created_at,
            },
        )
        source_pdf = b"%PDF-downgrade-source"
        connection.execute(
            sa.text(
                "INSERT INTO document_artifacts (document_id, source_pdf) "
                "VALUES (:document_id, :source_pdf)"
            ),
            {"document_id": active_id, "source_pdf": source_pdf},
        )
        _insert_arxiv_source(
            connection,
            document_id=active_id,
            exact_id="2012.34567v2",
            base_id="2012.34567",
            version=2,
            archive=b"private-tex-input",
        )
        _insert_arxiv_source(
            connection,
            document_id=inactive_id,
            exact_id="math/0312999v4",
            base_id="math/0312999",
            version=4,
        )
        _insert_arxiv_source(
            connection,
            document_id=failed_id,
            exact_id="2012.40002v1",
            base_id="2012.40002",
            version=1,
            archive=b"failed-statement-source",
        )
        _insert_arxiv_source(
            connection,
            document_id=ocr_pending_id,
            exact_id="2012.40003v1",
            base_id="2012.40003",
            version=1,
            archive=b"ocr-pending-source-must-be-discarded",
        )
        _insert_arxiv_source(
            connection,
            document_id=ocr_ready_id,
            exact_id="2012.40004v1",
            base_id="2012.40004",
            version=1,
            archive=b"ocr-ready-source-must-be-discarded",
        )
        _insert_arxiv_source(
            connection,
            document_id=runtime_ocr_pending_id,
            exact_id="2012.40006v1",
            base_id="2012.40006",
            version=1,
            archive=b"runtime-staged-ocr-pending-source",
        )
        _insert_arxiv_source(
            connection,
            document_id=runtime_ocr_ready_id,
            exact_id="2012.40007v1",
            base_id="2012.40007",
            version=1,
            archive=b"runtime-staged-ocr-ready-source",
        )
        _insert_arxiv_source(
            connection,
            document_id=idle_uploaded_id,
            exact_id="2012.40001v1",
            base_id="2012.40001",
            version=1,
            archive=b"idle-uploaded-source-must-be-discarded",
        )
        _insert_arxiv_source(
            connection,
            document_id=stale_generation_id,
            exact_id="2012.40005v1",
            base_id="2012.40005",
            version=1,
        )
        _insert_tex_checkpoint(
            connection,
            document_id=runtime_ocr_pending_id,
            archive=b"runtime-staged-ocr-pending-source",
        )
        _insert_tex_checkpoint(
            connection,
            document_id=runtime_ocr_ready_id,
            archive=b"runtime-staged-ocr-ready-source",
        )
        _insert_tex_checkpoint(
            connection,
            document_id=inactive_id,
            archive=b"inactive-source-must-be-discarded",
        )
        _insert_tex_checkpoint(
            connection,
            document_id=stale_generation_id,
            generation_id=uuid4().hex,
            archive=b"stale-generation-source-must-be-discarded",
        )

        _run_migration(connection, "upgrade")

        inspector = sa.inspect(connection)
        assert {
            column["name"] for column in inspector.get_columns("arxiv_document_sources")
        } == {"document_id", "arxiv_id"}
        document_columns = {
            column["name"] for column in inspector.get_columns("documents")
        }
        assert "media_type" in document_columns
        assert {
            "file_size",
            "checksum_sha256",
            "created_at",
            "updated_at",
        }.isdisjoint(document_columns)
        identities = set(
            connection.execute(
                sa.text("SELECT document_id, arxiv_id FROM arxiv_document_sources")
            ).all()
        )
        checkpoints = connection.execute(
            sa.text(
                "SELECT document_id, source_archive "
                "FROM document_tex_source_checkpoints"
            )
        ).all()
        assert identities == {
            (active_id, "2012.34567v2"),
            (failed_id, "2012.40002v1"),
            (ocr_pending_id, "2012.40003v1"),
            (ocr_ready_id, "2012.40004v1"),
            (runtime_ocr_pending_id, "2012.40006v1"),
            (runtime_ocr_ready_id, "2012.40007v1"),
            (inactive_id, "math/0312999v4"),
            (idle_uploaded_id, "2012.40001v1"),
            (stale_generation_id, "2012.40005v1"),
        }
        assert set(checkpoints) == {
            (active_id, b"private-tex-input"),
            (failed_id, b"failed-statement-source"),
            (runtime_ocr_pending_id, b"runtime-staged-ocr-pending-source"),
            (runtime_ocr_ready_id, b"runtime-staged-ocr-ready-source"),
        }

        _run_migration(connection, "downgrade")
        downgraded_columns = {
            column["name"]
            for column in sa.inspect(connection).get_columns("arxiv_document_sources")
        }
        assert {"resolved_arxiv_id", "source_archive", "created_at"}.issubset(
            downgraded_columns
        )
        downgraded_size, downgraded_sha, created_at, updated_at = connection.execute(
            sa.text(
                "SELECT file_size, checksum_sha256, created_at, updated_at "
                "FROM documents WHERE id = :id"
            ),
            {"id": active_id},
        ).one()
        assert downgraded_size == len(source_pdf)
        assert downgraded_sha == hashlib.sha256(source_pdf).hexdigest()
        restored_created_at = datetime.fromisoformat(created_at)
        if restored_created_at.tzinfo is None:
            restored_created_at = restored_created_at.replace(tzinfo=UTC)
        assert restored_created_at == membership_created_at
        assert updated_at == created_at


@pytest.mark.parametrize(
    ("base_id", "source_url"),
    [
        ("2012.99999", None),
        ("2012.34567", "https://arxiv.org/e-print/2012.34567v3"),
    ],
)
def test_minimal_source_migration_rejects_contradictory_projections_privately(
    base_id: str,
    source_url: str | None,
) -> None:
    secret = b"source-payload-that-must-not-appear"
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _legacy_schema(connection)
        document_id = _insert_document(connection, status="ocr_ready")
        _insert_arxiv_source(
            connection,
            document_id=document_id,
            exact_id="2012.34567v2",
            base_id=base_id,
            version=2,
            source_url=source_url,
            archive=secret,
        )
        with pytest.raises(RuntimeError, match="require re-import") as raised:
            _run_migration(connection, "upgrade")

    assert secret.decode() not in str(raised.value)
