from __future__ import annotations

import json

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
from sqlalchemy import Connection, create_engine, inspect, text

from tests.app.db.migration_test_support import load_migration_module


def _create_pre_compact_schema(
    connection: Connection,
    *,
    malformed: bool,
    block_kind: str = "text",
    alignment_pages: set[int] | None = None,
    invalid_legacy_payload: bool = False,
) -> None:
    text_block = {
        "index": 0,
        "label": "text",
        "native_label": "paragraph",
        "content": "different OCR",
        "bbox_2d": [100, 100, 900, 300],
        "polygon": [[100, 100], [900, 100], [900, 300], [100, 300]],
    }
    image_block = {
        "index": 1,
        "label": "image",
        "native_label": "figure",
        "content": None,
        "bbox_2d": [200, 200, 800, 600],
        "polygon": [[200, 200], [800, 200], [800, 600], [200, 600]],
    }
    markdown = "first second"
    pdf_pages = [{"page_index": 0, "width": 100.0, "height": 100.0}]
    if block_kind == "mixed":
        blocks: object = [[text_block, image_block]]
    elif block_kind == "image_only":
        markdown = "first\nimage caption"
        pdf_pages.append({"page_index": 1, "width": 100.0, "height": 100.0})
        blocks = [
            [{**text_block, "content": "first"}],
            [{**image_block, "index": 0}],
        ]
    else:
        blocks = [[text_block]]

    connection.execute(
        text(
            "CREATE TABLE documents ("
            "id TEXT PRIMARY KEY, pipeline_generation_id TEXT NOT NULL)"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_artifacts ("
            "document_id TEXT PRIMARY KEY, pdf_line_index_json JSON, "
            "pdf_line_index_version INTEGER, "
            "ocr_revision INTEGER NOT NULL, ocr_markdown TEXT, "
            "ocr_blocks_json JSON)"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_alignment_pages ("
            "document_id TEXT NOT NULL, page_index INTEGER NOT NULL, "
            "alignment_version INTEGER NOT NULL, pipeline_generation_id TEXT NOT NULL, "
            "alignment_json JSON NOT NULL, pdf_line_count INTEGER NOT NULL, "
            "mapped_line_count INTEGER NOT NULL, markdown_start_offset INTEGER, "
            "markdown_end_offset INTEGER, markdown_start_line INTEGER, "
            "markdown_end_line INTEGER, confidence VARCHAR(32), "
            "PRIMARY KEY (document_id, page_index))"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_statements ("
            "document_id TEXT NOT NULL, markdown_start_offset INTEGER, "
            "markdown_end_offset INTEGER, proof_markdown_start_offset INTEGER, "
            "proof_markdown_end_offset INTEGER)"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_chunks ("
            "document_id TEXT NOT NULL, markdown_start_offset INTEGER, "
            "markdown_end_offset INTEGER)"
        )
    )
    canonical_line = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "global_line_index": 0,
        "bbox_2d": [10.0, 10.0, 90.0, 20.0],
        "text": "first",
    }
    connection.execute(
        text("INSERT INTO documents VALUES (:document_id, :generation)"),
        {
            "document_id": "document-one",
            "generation": "00000000-0000-4000-8000-000000000001",
        },
    )
    connection.execute(
        text(
            "INSERT INTO document_artifacts VALUES "
            "(:document_id, :pdf, 2, 3, :markdown, :blocks)"
        ),
        {
            "document_id": "document-one",
            "pdf": json.dumps(
                {
                    "pages": pdf_pages,
                    "lines": [canonical_line],
                }
            ),
            "markdown": markdown,
            "blocks": ("not-json" if malformed else json.dumps(blocks)),
        },
    )
    expected_alignment_pages = (
        ({0, 1} if block_kind == "image_only" else {0})
        if alignment_pages is None
        else alignment_pages
    )
    if block_kind == "image_only" and 1 in expected_alignment_pages:
        connection.execute(
            text(
                "INSERT INTO document_alignment_pages VALUES "
                "(:document_id, 1, 9, :generation, :alignment, 0, 0, NULL, NULL, "
                "NULL, NULL, NULL)"
            ),
            {
                "document_id": "document-one",
                "generation": "00000000-0000-4000-8000-000000000001",
                "alignment": json.dumps({"lines": []}),
            },
        )
    if 0 in expected_alignment_pages:
        legacy_line = {
            **canonical_line,
            "markdown_fragments": [{"markdown_offsets": {"start": 0, "end": 5}}],
        }
        if invalid_legacy_payload:
            legacy_line["text"] = "stale copied line"
        connection.execute(
            text(
                "INSERT INTO document_alignment_pages VALUES "
                "(:document_id, 0, 9, :generation, :alignment, 1, 1, 0, 5, "
                "1, 1, 'high')"
            ),
            {
                "document_id": "document-one",
                "generation": "00000000-0000-4000-8000-000000000001",
                "alignment": json.dumps({"lines": [legacy_line]}),
            },
        )


def test_compact_alignment_migration_validates_canonical_pdf_line() -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    canonical = {
        7: {
            "page_index": 1,
            "block_index": 2,
            "line_index": 3,
            "global_line_index": 7,
            "bbox_2d": [1.0, 2.0, 30.0, 12.0],
            "text": "Canonical",
        }
    }
    legacy = {
        "lines": [
            {
                **canonical[7],
                "markdown_fragments": [{"markdown_offsets": {"start": 4, "end": 13}}],
            }
        ]
    }

    assert migration._compact_page(
        legacy, page_index=1, canonical_lines=canonical, markdown_length=20
    ) == {
        "version": 6,
        "mappings": [
            {
                "markdown_start": 4,
                "markdown_end": 13,
                "global_pdf_line_index": 7,
            }
        ],
    }

    legacy["lines"][0]["text"] = "Stale copy"
    with pytest.raises(ValueError, match="differs from canonical"):
        migration._compact_page(
            legacy, page_index=1, canonical_lines=canonical, markdown_length=20
        )


def test_compact_alignment_migration_rejects_out_of_bounds_offsets() -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    canonical = {
        0: {
            "page_index": 0,
            "block_index": 0,
            "line_index": 0,
            "global_line_index": 0,
            "bbox_2d": [0.0, 0.0, 10.0, 10.0],
            "text": "text",
        }
    }
    legacy = {
        "lines": [
            {
                **canonical[0],
                "markdown_fragments": [{"markdown_offsets": {"start": 0, "end": 5}}],
            }
        ]
    }

    with pytest.raises(ValueError, match="range is malformed"):
        migration._compact_page(
            legacy, page_index=0, canonical_lines=canonical, markdown_length=4
        )


def test_compact_alignment_migration_requires_nonblank_range_coverage() -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    mappings = [{"markdown_start": 0, "markdown_end": 5, "global_pdf_line_index": 0}]

    assert (
        migration._covers_nonblank_text("first\n\nsecond", mappings, [(0, 13)]) is False
    )
    assert migration._covers_nonblank_text("first\n\n", mappings, [(0, 7)]) is True


def test_compact_alignment_migration_rejects_cross_page_legacy_mapping() -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    pages = {
        0: {
            "version": 6,
            "mappings": [
                {
                    "markdown_start": 0,
                    "markdown_end": 10,
                    "global_pdf_line_index": 0,
                }
            ],
        },
        1: {
            "version": 6,
            "mappings": [
                {
                    "markdown_start": 6,
                    "markdown_end": 14,
                    "global_pdf_line_index": 1,
                }
            ],
        },
    }

    assert not migration._mappings_follow_page_ownership(
        pages,
        (
            migration.PageMarkdownRange(0, 6),
            migration.PageMarkdownRange(6, 14),
        ),
    )


def test_compact_alignment_upgrade_preflight_aborts_with_bounded_diagnostics() -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    invalid_documents = {f"document-{index:02d}" for index in range(14)}

    with pytest.raises(migration.AlignmentMigrationPreflightError) as exc_info:
        migration._require_all_documents_convertible(invalid_documents)

    message = str(exc_info.value)
    assert "repair or reprocess" in message
    assert "canonical OCR/PDF artifacts before upgrading" in message
    assert "invalid_document_count=14" in message
    assert "document-00" in message
    assert "document-09" in message
    assert "document-10" not in message


@pytest.mark.parametrize(
    ("alignment_pages", "block_kind", "invalid_legacy_payload", "expected_pages"),
    [
        (set(), "text", False, [0]),
        ({0}, "image_only", False, [0, 1]),
        ({0}, "text", True, [0]),
    ],
    ids=("zero-rows", "missing-page", "invalid-legacy-payload"),
)
def test_compact_alignment_upgrade_publishes_one_complete_replacement_set(
    monkeypatch: pytest.MonkeyPatch,
    alignment_pages: set[int],
    block_kind: str,
    invalid_legacy_payload: bool,
    expected_pages: list[int],
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(
            connection,
            malformed=False,
            block_kind=block_kind,
            alignment_pages=alignment_pages,
            invalid_legacy_payload=invalid_legacy_payload,
        )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        migration.upgrade()

        rows = (
            connection.execute(
                text(
                    "SELECT page_index, alignment_version, alignment_json, "
                    "pipeline_generation_id, ocr_revision, alignment_build_id "
                    "FROM document_alignment_pages ORDER BY page_index"
                )
            )
            .mappings()
            .all()
        )
        assert [row["page_index"] for row in rows] == expected_pages
        assert {row["alignment_build_id"] for row in rows} == {
            rows[0]["alignment_build_id"]
        }
        assert all(row["alignment_version"] == 10 for row in rows)
        assert all(row["ocr_revision"] == 3 for row in rows)
        for row in rows:
            payload = json.loads(row["alignment_json"])
            assert set(payload) == {"version", "mappings"}
            assert payload["version"] == 6
            assert all(
                "text" not in mapping
                and "lines" not in mapping
                and "confidence" not in mapping
                for mapping in payload["mappings"]
            )


def test_compact_alignment_upgrade_retains_exact_complete_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(connection, malformed=False)
        blocks = json.loads(
            connection.execute(
                text("SELECT ocr_blocks_json FROM document_artifacts")
            ).scalar_one()
        )
        blocks[0][0]["content"] = "first"
        connection.execute(
            text(
                "UPDATE document_artifacts SET ocr_markdown = 'first', "
                "ocr_blocks_json = :blocks"
            ),
            {"blocks": json.dumps(blocks)},
        )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        migration.upgrade()

        payload = json.loads(
            connection.execute(
                text("SELECT alignment_json FROM document_alignment_pages")
            ).scalar_one()
        )
    assert payload == {
        "version": 6,
        "mappings": [
            {
                "markdown_start": 0,
                "markdown_end": 5,
                "global_pdf_line_index": 0,
            }
        ],
    }


def test_compact_alignment_upgrade_rebuilds_legacy_mapping_outside_page_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(
            connection,
            malformed=False,
            block_kind="image_only",
        )
        legacy = json.loads(
            connection.execute(
                text(
                    "SELECT alignment_json FROM document_alignment_pages "
                    "WHERE page_index = 0"
                )
            ).scalar_one()
        )
        legacy["lines"][0]["markdown_fragments"][0]["markdown_offsets"] = {
            "start": 0,
            "end": len("first\nimage caption"),
        }
        connection.execute(
            text(
                "UPDATE document_alignment_pages SET alignment_json = :alignment "
                "WHERE page_index = 0"
            ),
            {"alignment": json.dumps(legacy)},
        )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        migration.upgrade()

        payloads = {
            row["page_index"]: json.loads(row["alignment_json"])
            for row in connection.execute(
                text(
                    "SELECT page_index, alignment_json "
                    "FROM document_alignment_pages ORDER BY page_index"
                )
            ).mappings()
        }
        assert payloads[0]["mappings"] == [
            {
                "markdown_start": 0,
                "markdown_end": len("first"),
                "global_pdf_line_index": None,
                "page_index": 0,
                "inferred_bbox": [10.0, 10.0, 90.0, 30.0],
            }
        ]
        assert payloads[1]["mappings"][0]["markdown_start"] == len("first")
        assert payloads[1]["mappings"][0]["markdown_end"] == len("first\nimage caption")


def test_compact_alignment_upgrade_keeps_retained_ranges_drawable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(
            connection,
            malformed=False,
            alignment_pages=set(),
        )
        connection.execute(
            text("INSERT INTO document_statements VALUES ('document-one', 0, 5, 6, 12)")
        )
        connection.execute(
            text("INSERT INTO document_chunks VALUES ('document-one', 0, 12)")
        )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        migration.upgrade()

        payload = json.loads(
            connection.execute(
                text("SELECT alignment_json FROM document_alignment_pages")
            ).scalar_one()
        )
        assert migration._covers_nonblank_text(
            "first second",
            payload["mappings"],
            [(0, 5), (6, 12), (0, 12)],
        )


@pytest.mark.parametrize(
    ("block_kind", "expected_bbox"),
    [
        ("mixed", [10.0, 10.0, 90.0, 60.0]),
        ("image_only", [20.0, 20.0, 80.0, 60.0]),
    ],
)
def test_compact_alignment_upgrade_rebuilds_with_image_block_geometry(
    monkeypatch: pytest.MonkeyPatch,
    block_kind: str,
    expected_bbox: list[float],
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(
            connection,
            malformed=False,
            block_kind=block_kind,
        )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )
        migration.upgrade()
        rows = (
            connection.execute(
                text(
                    "SELECT page_index, alignment_version, alignment_json, "
                    "ocr_revision, alignment_build_id "
                    "FROM document_alignment_pages ORDER BY page_index"
                )
            )
            .mappings()
            .all()
        )
        assert all(row["alignment_version"] == 10 for row in rows)
        assert all(row["ocr_revision"] == 3 for row in rows)
        assert all(row["alignment_build_id"] for row in rows)
        payloads = [json.loads(row["alignment_json"]) for row in rows]
        if block_kind == "image_only":
            assert [row["page_index"] for row in rows] == [0, 1]
            caption_start = len("first\n")
            page_zero_mappings = payloads[0]["mappings"]
            [image_page_mapping] = payloads[1]["mappings"]
            assert all(
                mapping["markdown_end"] <= caption_start
                for mapping in page_zero_mappings
            )
            assert image_page_mapping == {
                "markdown_start": len("first"),
                "markdown_end": len("first\nimage caption"),
                "global_pdf_line_index": None,
                "page_index": 1,
                "inferred_bbox": expected_bbox,
            }
            assert image_page_mapping["markdown_start"] <= caption_start
        else:
            assert payloads == [
                {
                    "version": 6,
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": 12,
                            "global_pdf_line_index": None,
                            "page_index": 0,
                            "inferred_bbox": expected_bbox,
                        }
                    ],
                }
            ]
        columns = {
            column["name"]
            for column in inspect(connection).get_columns("document_alignment_pages")
        }
        assert "pdf_line_count" not in columns
        assert {"ocr_revision", "alignment_build_id"} <= columns


def test_compact_alignment_upgrade_rolls_back_malformed_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(connection, malformed=True)
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )
        transaction = connection.begin()
        with pytest.raises(
            migration.AlignmentMigrationPreflightError,
            match="invalid_document_count=1",
        ):
            migration.upgrade()
        transaction.rollback()

        row = (
            connection.execute(
                text(
                    "SELECT alignment_version, alignment_json "
                    "FROM document_alignment_pages"
                )
            )
            .mappings()
            .one()
        )
        assert row["alignment_version"] == 9
        assert json.loads(row["alignment_json"])["lines"]
        columns = {
            column["name"]
            for column in inspect(connection).get_columns("document_alignment_pages")
        }
        assert "pdf_line_count" in columns
        assert "ocr_revision" not in columns
        assert "alignment_build_id" not in columns


def test_compact_alignment_upgrade_skips_unused_pre_line_index_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(
            connection,
            malformed=False,
            alignment_pages=set(),
        )
        connection.execute(
            text(
                "UPDATE document_artifacts SET ocr_revision = 0, "
                "pdf_line_index_json = NULL, pdf_line_index_version = NULL"
            )
        )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        migration.upgrade()

        assert (
            connection.execute(
                text("SELECT COUNT(*) FROM document_alignment_pages")
            ).scalar_one()
            == 0
        )
        columns = {
            column["name"]
            for column in inspect(connection).get_columns("document_alignment_pages")
        }
        assert "pdf_line_count" not in columns
        assert {"ocr_revision", "alignment_build_id"} <= columns


@pytest.mark.parametrize(
    ("ocr_revision", "has_retained_range"),
    [(0, True), (3, False)],
    ids=("retained-range", "current-revision"),
)
def test_compact_alignment_upgrade_rejects_required_incomplete_ocr(
    monkeypatch: pytest.MonkeyPatch,
    ocr_revision: int,
    has_retained_range: bool,
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(
            connection,
            malformed=False,
            alignment_pages=set(),
        )
        connection.execute(
            text(
                "UPDATE document_artifacts SET ocr_revision = :ocr_revision, "
                "pdf_line_index_json = NULL, pdf_line_index_version = NULL"
            ),
            {"ocr_revision": ocr_revision},
        )
        if has_retained_range:
            connection.execute(
                text("INSERT INTO document_chunks VALUES ('document-one', 0, 5)")
            )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        transaction = connection.begin()
        with pytest.raises(
            migration.AlignmentMigrationPreflightError,
            match="invalid_document_count=1",
        ):
            migration.upgrade()
        transaction.rollback()

        columns = {
            column["name"]
            for column in inspect(connection).get_columns("document_alignment_pages")
        }
        assert "pdf_line_count" in columns
        assert "ocr_revision" not in columns
        assert "alignment_build_id" not in columns


@pytest.mark.parametrize(
    ("artifact_column", "payload_path"),
    [
        ("ocr_blocks_json", (0, 0, "label")),
        ("pdf_line_index_json", ("lines", 0, "text")),
    ],
    ids=("incomplete-ocr-block", "incomplete-pdf-line"),
)
def test_compact_alignment_upgrade_rejects_incomplete_canonical_schema(
    monkeypatch: pytest.MonkeyPatch,
    artifact_column: str,
    payload_path: tuple[object, ...],
) -> None:
    migration = load_migration_module("0083_compact_alignment.py")
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        _create_pre_compact_schema(connection, malformed=False)
        payload = json.loads(
            connection.execute(
                text(f"SELECT {artifact_column} FROM document_artifacts")
            ).scalar_one()
        )
        parent = payload
        for path_component in payload_path[:-1]:
            parent = parent[path_component]
        del parent[payload_path[-1]]
        connection.execute(
            text(f"UPDATE document_artifacts SET {artifact_column} = :payload"),
            {"payload": json.dumps(payload)},
        )
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        transaction = connection.begin()
        with pytest.raises(
            migration.AlignmentMigrationPreflightError,
            match="invalid_document_count=1",
        ):
            migration.upgrade()
        transaction.rollback()

        row = (
            connection.execute(
                text(
                    "SELECT alignment_version, alignment_json "
                    "FROM document_alignment_pages"
                )
            )
            .mappings()
            .one()
        )
        assert row["alignment_version"] == 9
        assert json.loads(row["alignment_json"])["lines"]
        columns = {
            column["name"]
            for column in inspect(connection).get_columns("document_alignment_pages")
        }
        assert "pdf_line_count" in columns
        assert "ocr_revision" not in columns
        assert "alignment_build_id" not in columns
