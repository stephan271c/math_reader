from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from alembic import command
import pytest
from sqlalchemy import MetaData, Table, inspect, select
from sqlalchemy.engine import Engine

from app.projects.snapshots import ProjectDocumentSnapshot
from tests.app.db.migration_test_support import migration_database
from tests.app.db.migration_test_support import load_migration_module


@pytest.mark.parametrize("legacy_digest", [None, "malformed", "A" * 64])
def test_legacy_alignment_currentness_rejects_noncanonical_digests(
    legacy_digest: object,
) -> None:
    module = load_migration_module("0062_generation_owned_ocr_alignment.py")
    document_id = uuid4()
    source_hashes = {
        "ocr_markdown_sha256": legacy_digest,
        "ocr_blocks_sha256": legacy_digest,
        "source_pdf_sha256": legacy_digest,
    }
    row = {
        "document_id": document_id,
        "page_index": 0,
        "alignment_version": 9,
        "source_ocr_markdown_sha256": legacy_digest,
        "source_ocr_blocks_sha256": legacy_digest,
        "source_pdf_sha256": legacy_digest,
        "artifact_ocr_markdown_sha256": legacy_digest,
        "artifact_ocr_blocks_sha256": legacy_digest,
        "artifact_source_pdf_sha256": legacy_digest,
        "alignment_json": {
            "version": 4,
            "source_alignment_version": 9,
            "document_id": str(document_id),
            "page_index": 0,
            "source_hashes": source_hashes,
        },
    }

    currentness_check = getattr(module, "_legacy_alignment_page_is_current")
    assert not currentness_check(row, stale_line_index_documents=())


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("source_pdf", b""),
        ("ocr_markdown", "  "),
        ("ocr_blocks_json", None),
        ("pdf_line_index_json", None),
        ("pdf_line_index_version", 1),
    ],
)
def test_legacy_ocr_completeness_requires_the_atomic_ocr_bundle(
    field_name: str,
    value: object,
) -> None:
    module = load_migration_module("0062_generation_owned_ocr_alignment.py")
    row = {
        "source_pdf": b"%PDF",
        "ocr_markdown": "OCR markdown.",
        "ocr_blocks_json": [],
        "pdf_line_index_json": {"version": 2, "pages": []},
        "pdf_line_index_version": 2,
    }
    row[field_name] = value

    completeness_check = getattr(module, "_legacy_ocr_bundle_is_complete")
    assert not completeness_check(row)


def test_generation_owned_ocr_alignment_migration_backfills_and_rewrites_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-generation-owned-ocr-alignment.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0061_document_pipeline_generation")

        document_id = uuid4()
        generation_id = uuid4()
        legacy_nested_generation_id = uuid4()
        assert legacy_nested_generation_id != generation_id
        stale_document_id = uuid4()
        stale_generation_id = uuid4()
        source_pdf_sha256 = "c" * 64
        legacy_alignment = {
            "version": 4,
            "source_alignment_version": 9,
            "document_id": str(document_id),
            "page_index": 0,
            "pipeline_generation_id": str(legacy_nested_generation_id),
            "source_hashes": {
                "ocr_markdown_sha256": "a" * 64,
                "ocr_blocks_sha256": "b" * 64,
                "source_pdf_sha256": source_pdf_sha256,
            },
            "lines": [],
            "build_summary": {"line_count": 0, "mapped_line_count": 0},
        }
        line_index = {"version": 2, "pages": []}
        metadata = MetaData()
        documents = Table("documents", metadata, autoload_with=engine)
        artifacts = Table("document_artifacts", metadata, autoload_with=engine)
        pages = Table("document_alignment_pages", metadata, autoload_with=engine)
        with engine.begin() as connection:
            connection.execute(
                documents.insert(),
                [
                    {
                        "id": document_id.hex,
                        "pipeline_generation_id": generation_id.hex,
                        "title": "Legacy aligned document",
                        "original_filename": "legacy.pdf",
                        "file_size": 4,
                        "checksum_sha256": source_pdf_sha256,
                        "status": "failed",
                    },
                    {
                        "id": stale_document_id.hex,
                        "pipeline_generation_id": stale_generation_id.hex,
                        "title": "Stale legacy alignment",
                        "original_filename": "stale.pdf",
                        "file_size": 4,
                        "checksum_sha256": source_pdf_sha256,
                        "status": "ocr_ready",
                    },
                ],
            )
            connection.execute(
                artifacts.insert(),
                [
                    {
                        "document_id": document_id.hex,
                        "source_pdf": b"%PDF",
                        "source_pdf_sha256": source_pdf_sha256,
                        "ocr_markdown": "Mapped markdown.",
                        "ocr_markdown_sha256": "a" * 64,
                        "ocr_blocks_json": [],
                        "ocr_blocks_sha256": "b" * 64,
                        "pdf_line_index_json": line_index,
                        "pdf_line_index_version": 2,
                        "pdf_line_index_source_pdf_sha256": source_pdf_sha256,
                    },
                    {
                        "document_id": stale_document_id.hex,
                        "source_pdf": b"%PDF",
                        "source_pdf_sha256": source_pdf_sha256,
                        "ocr_markdown": "Current markdown.",
                        "ocr_markdown_sha256": "d" * 64,
                        "ocr_blocks_json": [],
                        "ocr_blocks_sha256": "b" * 64,
                        "pdf_line_index_json": line_index,
                        "pdf_line_index_version": 2,
                        "pdf_line_index_source_pdf_sha256": "e" * 64,
                    },
                ],
            )
            connection.execute(
                pages.insert(),
                [
                    {
                        "document_id": document_id.hex,
                        "page_index": 0,
                        "alignment_version": 9,
                        "source_ocr_markdown_sha256": "a" * 64,
                        "source_ocr_blocks_sha256": "b" * 64,
                        "source_pdf_sha256": source_pdf_sha256,
                        "alignment_json": legacy_alignment,
                    },
                    {
                        "document_id": stale_document_id.hex,
                        "page_index": 0,
                        "alignment_version": 9,
                        "source_ocr_markdown_sha256": "a" * 64,
                        "source_ocr_blocks_sha256": "b" * 64,
                        "source_pdf_sha256": source_pdf_sha256,
                        "alignment_json": {
                            **legacy_alignment,
                            "document_id": str(stale_document_id),
                        },
                    },
                ],
            )

        command.upgrade(config, "0062_generation_owned_ocr_alignment")

        artifact_columns = _column_names(engine, "document_artifacts")
        assert "ocr_revision" in artifact_columns
        assert "pdf_line_index_source_pdf_sha256" not in artifact_columns
        alignment_columns = _column_names(engine, "document_alignment_pages")
        assert "pipeline_generation_id" in alignment_columns
        assert {
            "source_ocr_markdown_sha256",
            "source_ocr_blocks_sha256",
            "source_pdf_sha256",
        }.isdisjoint(alignment_columns)

        upgraded = MetaData()
        upgraded_artifacts = Table("document_artifacts", upgraded, autoload_with=engine)
        upgraded_pages = Table(
            "document_alignment_pages", upgraded, autoload_with=engine
        )
        with engine.connect() as connection:
            artifact_row = connection.execute(
                select(upgraded_artifacts).where(
                    upgraded_artifacts.c.document_id == document_id.hex
                )
            ).one()
            page_row = connection.execute(
                select(upgraded_pages).where(
                    upgraded_pages.c.document_id == document_id.hex
                )
            ).one()
            stale_artifact_row = connection.execute(
                select(upgraded_artifacts).where(
                    upgraded_artifacts.c.document_id == stale_document_id.hex
                )
            ).one()
            stale_page = connection.execute(
                select(upgraded_pages).where(
                    upgraded_pages.c.document_id == stale_document_id.hex
                )
            ).one_or_none()

        assert artifact_row.ocr_revision == 1
        assert ProjectDocumentSnapshot(
            id=str(document_id),
            title="Legacy aligned document",
            status="failed",
            pipeline_generation_id=str(generation_id),
            ocr_revision=artifact_row.ocr_revision,
        ).has_ocr
        assert artifact_row.ocr_markdown == "Mapped markdown."
        assert artifact_row.pdf_line_index_json == line_index
        assert UUID(str(page_row.pipeline_generation_id)) == generation_id
        assert page_row.alignment_version == 9
        expected_alignment = dict(legacy_alignment)
        expected_alignment.pop("source_hashes")
        expected_alignment.pop("pipeline_generation_id")
        expected_alignment.update(version=5)
        assert page_row.alignment_json == expected_alignment
        assert "source_hashes" not in page_row.alignment_json
        assert "pipeline_generation_id" not in page_row.alignment_json
        assert stale_artifact_row.pdf_line_index_json is None
        assert stale_artifact_row.pdf_line_index_version is None
        assert stale_page is None

        command.downgrade(config, "0061_document_pipeline_generation")

        downgraded_artifact_columns = _column_names(engine, "document_artifacts")
        assert "ocr_revision" not in downgraded_artifact_columns
        assert "pdf_line_index_source_pdf_sha256" in downgraded_artifact_columns
        downgraded_alignment_columns = _column_names(engine, "document_alignment_pages")
        assert "pipeline_generation_id" not in downgraded_alignment_columns
        assert {
            "source_ocr_markdown_sha256",
            "source_ocr_blocks_sha256",
            "source_pdf_sha256",
        }.issubset(downgraded_alignment_columns)
        with engine.connect() as connection:
            restored_line_source = connection.scalar(
                select(
                    Table(
                        "document_artifacts",
                        MetaData(),
                        autoload_with=engine,
                    ).c.pdf_line_index_source_pdf_sha256
                )
            )
            remaining_pages = connection.scalar(
                select(
                    Table(
                        "document_alignment_pages",
                        MetaData(),
                        autoload_with=engine,
                    ).c.document_id
                )
            )
        assert restored_line_source == source_pdf_sha256
        assert remaining_pages is None


def test_generation_owned_ocr_alignment_migration_leaves_incomplete_ocr_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-generation-owned-incomplete-ocr.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0061_document_pipeline_generation")

        missing_document_id = uuid4()
        partial_document_id = uuid4()
        partial_generation_id = uuid4()
        metadata = MetaData()
        documents = Table("documents", metadata, autoload_with=engine)
        artifacts = Table("document_artifacts", metadata, autoload_with=engine)
        with engine.begin() as connection:
            connection.execute(
                documents.insert(),
                [
                    {
                        "id": missing_document_id.hex,
                        "pipeline_generation_id": uuid4().hex,
                        "title": "Missing OCR",
                        "original_filename": "missing.pdf",
                        "file_size": 4,
                        "checksum_sha256": "a" * 64,
                        "status": "failed",
                    },
                    {
                        "id": partial_document_id.hex,
                        "pipeline_generation_id": partial_generation_id.hex,
                        "title": "Partial OCR",
                        "original_filename": "partial.pdf",
                        "file_size": 4,
                        "checksum_sha256": "b" * 64,
                        "status": "failed",
                    },
                ],
            )
            connection.execute(
                artifacts.insert().values(
                    document_id=partial_document_id.hex,
                    source_pdf=b"%PDF",
                    source_pdf_sha256="b" * 64,
                    ocr_markdown="Partial markdown.",
                    ocr_markdown_sha256="c" * 64,
                    ocr_blocks_json=[],
                    ocr_blocks_sha256="d" * 64,
                    pdf_line_index_json=None,
                    pdf_line_index_version=None,
                    pdf_line_index_source_pdf_sha256=None,
                )
            )

        command.upgrade(config, "0062_generation_owned_ocr_alignment")

        upgraded_artifacts = Table(
            "document_artifacts", MetaData(), autoload_with=engine
        )
        with engine.connect() as connection:
            partial_revision = connection.scalar(
                select(upgraded_artifacts.c.ocr_revision).where(
                    upgraded_artifacts.c.document_id == partial_document_id.hex
                )
            )
            missing_artifact = connection.scalar(
                select(upgraded_artifacts.c.document_id).where(
                    upgraded_artifacts.c.document_id == missing_document_id.hex
                )
            )

        assert partial_revision == 0
        assert missing_artifact is None
        assert not ProjectDocumentSnapshot(
            id=str(partial_document_id),
            title="Partial OCR",
            status="failed",
            pipeline_generation_id=str(partial_generation_id),
            ocr_revision=partial_revision,
        ).has_ocr


def _column_names(engine: Engine, table_name: str) -> set[str]:
    return {str(column["name"]) for column in inspect(engine).get_columns(table_name)}
