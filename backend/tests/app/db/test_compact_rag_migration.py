from __future__ import annotations

from datetime import UTC, datetime
import json
from uuid import UUID, uuid4

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
from sqlalchemy import Connection, create_engine, inspect, text

from tests.app.db.migration_test_support import load_migration_module


_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000001")
_RUN_TOKEN = UUID("00000000-0000-4000-8000-000000000002")
_MARKDOWN = "Statement.\nProof.\nTail."
_LINE_BBOX = [1.0, 2.0, 90.0, 20.0]


def _pdf_line_index_payload(*, include_second_page: bool = False) -> dict:
    pages = [{"page_index": 0, "width": 100.0, "height": 100.0}]
    if include_second_page:
        pages.append({"page_index": 1, "width": 100.0, "height": 100.0})
    return {
        "pages": pages,
        "lines": [
            {
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "global_line_index": 0,
                "bbox_2d": _LINE_BBOX,
                "text": _MARKDOWN,
                "norm": "statement proof tail",
            }
        ],
    }


def _create_pre_compact_rag_schema(
    connection: Connection,
    *,
    unsafe_membership: bool = False,
    state: str = "completed",
) -> UUID:
    document_id = uuid4()
    connection.execute(
        text(
            "CREATE TABLE documents (id TEXT PRIMARY KEY, status TEXT NOT NULL, "
            "processing_progress_json JSON, pipeline_generation_id TEXT NOT NULL, "
            "rag_indexing_state TEXT, rag_indexing_run_token TEXT, "
            "rag_embedding_plan_key TEXT)"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_artifacts (document_id TEXT PRIMARY KEY, "
            "ocr_markdown TEXT, ocr_revision INTEGER NOT NULL, "
            "pdf_line_index_json JSON, pdf_line_index_version INTEGER, "
            "rag_manifest_json JSON)"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_alignment_pages (document_id TEXT NOT NULL, "
            "page_index INTEGER NOT NULL, alignment_version INTEGER NOT NULL, "
            "pipeline_generation_id TEXT NOT NULL, ocr_revision INTEGER NOT NULL, "
            "alignment_build_id TEXT, alignment_json JSON NOT NULL, "
            "PRIMARY KEY (document_id, page_index))"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_statements (id TEXT PRIMARY KEY, "
            "document_id TEXT NOT NULL, statement_index INTEGER NOT NULL, "
            "markdown_start_offset INTEGER NOT NULL, "
            "markdown_end_offset INTEGER NOT NULL, proof_text TEXT, "
            "proof_markdown_start_offset INTEGER, proof_markdown_end_offset INTEGER)"
        )
    )
    connection.execute(
        text(
            "CREATE TABLE document_chunks (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, "
            "chunk_id TEXT NOT NULL, text TEXT NOT NULL, search_text TEXT NOT NULL, "
            "source_offsets JSON, markdown_start_offset INTEGER, "
            "markdown_end_offset INTEGER, markdown_start_line INTEGER, "
            "markdown_end_line INTEGER, page_start_index INTEGER, page_end_index INTEGER, "
            "page_indices_json JSON, pdf_regions_json JSON, line_regions_json JSON, "
            "statement_indices_json JSON, statement_part_memberships_json JSON, "
            "math_spans_json JSON, is_oversized BOOLEAN NOT NULL, embedding JSON, "
            "created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, "
            "CONSTRAINT uq_document_chunk_id UNIQUE (document_id, chunk_id))"
        )
    )

    status = "indexed" if state == "completed" else "indexing_pending"
    connection.execute(
        text(
            "INSERT INTO documents VALUES (:id, :status, :progress, :generation, "
            ":state, :token, :plan)"
        ),
        {
            "id": str(document_id),
            "status": status,
            "progress": json.dumps(
                {
                    "phase": "embedding",
                    "completed": 1,
                    "total": 3,
                    "unit": "chunks",
                    "message": None,
                }
            ),
            "generation": str(_GENERATION_ID),
            "state": state,
            "token": str(_RUN_TOKEN),
            "plan": "a" * 64,
        },
    )
    connection.execute(
        text(
            "INSERT INTO document_artifacts VALUES "
            "(:id, :markdown, 4, :pdf_lines, 2, :manifest)"
        ),
        {
            "id": str(document_id),
            "markdown": _MARKDOWN,
            "pdf_lines": json.dumps(_pdf_line_index_payload()),
            "manifest": json.dumps({"chunk_count": 3}),
        },
    )
    connection.execute(
        text(
            "INSERT INTO document_alignment_pages VALUES "
            "(:id, 0, 10, :generation, 4, 'build-1', :alignment)"
        ),
        {
            "id": str(document_id),
            "generation": str(_GENERATION_ID),
            "alignment": json.dumps(
                {
                    "version": 6,
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(_MARKDOWN),
                            "global_pdf_line_index": 0,
                        }
                    ],
                }
            ),
        },
    )
    connection.execute(
        text(
            "INSERT INTO document_statements VALUES "
            "(:statement_id, :id, 0, 0, 10, 'Proof.', 11, 17)"
        ),
        {"statement_id": str(uuid4()), "id": str(document_id)},
    )
    now = datetime.now(UTC).isoformat()
    chunks = [
        (
            "statement",
            0,
            10,
            [0],
            (
                [{"statement_index": 0, "parts": ["proof"]}]
                if unsafe_membership
                else None
            ),
        ),
        ("proof", 11, 17, [0], None),
        ("tail", 18, len(_MARKDOWN), [], []),
    ]
    for chunk_id, start, end, owners, memberships in chunks:
        connection.execute(
            text(
                "INSERT INTO document_chunks VALUES "
                "(:chunk_pk, :id, :chunk_id, :chunk_text, :search_text, :source, "
                ":start, :end, 1, 1, 0, 0, :pages, :pdf, :lines, :owners, "
                ":memberships, :math, 0, :embedding, :created, :updated)"
            ),
            {
                "chunk_pk": str(uuid4()),
                "id": str(document_id),
                "chunk_id": chunk_id,
                "chunk_text": _MARKDOWN[start:end],
                "search_text": _MARKDOWN[start:end].lower(),
                "source": json.dumps({"start": start, "end": end}),
                "start": start,
                "end": end,
                "pages": json.dumps([0]),
                "pdf": json.dumps([{"page_index": 0, "bbox_2d": _LINE_BBOX}]),
                "lines": json.dumps(
                    [
                        {
                            "page_index": 0,
                            "bbox_2d": _LINE_BBOX,
                            "global_line_index": 0,
                            "block_index": 0,
                            "line_index": 0,
                        }
                    ]
                ),
                "owners": json.dumps(owners),
                "memberships": (
                    json.dumps(memberships) if memberships is not None else None
                ),
                "math": json.dumps([]),
                "embedding": json.dumps([0.1, 0.2]),
                "created": now,
                "updated": now,
            },
        )
    return document_id


def _upgrade(connection: Connection, monkeypatch: pytest.MonkeyPatch):
    migration = load_migration_module("0088_compact_rag.py")
    monkeypatch.setattr(
        migration,
        "op",
        Operations(MigrationContext.configure(connection)),
    )
    migration.upgrade()
    return migration


def _assert_reindexed(connection: Connection, document_id: UUID) -> None:
    assert (
        connection.execute(text("SELECT count(*) FROM document_chunks")).scalar_one()
        == 0
    )
    row = (
        connection.execute(
            text(
                "SELECT status, rag_indexing_state, rag_embedding_plan_key, "
                "processing_progress_json FROM documents WHERE id = :id"
            ),
            {"id": str(document_id)},
        )
        .mappings()
        .one()
    )
    assert row == {
        "status": "indexing_failed",
        "rag_indexing_state": "interrupted",
        "rag_embedding_plan_key": None,
        "processing_progress_json": None,
    }


def test_compact_rag_upgrade_derives_exact_membership_and_minimal_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        document_id = _create_pre_compact_rag_schema(connection)
        connection.commit()
        migration = _upgrade(connection, monkeypatch)

        rows = connection.execute(
            text(
                "SELECT chunk_id, markdown_start_offset, markdown_end_offset, "
                "statement_part_memberships_json FROM document_chunks ORDER BY chunk_id"
            )
        ).mappings()
        memberships = {
            row["chunk_id"]: json.loads(row["statement_part_memberships_json"])
            for row in rows
        }
        assert memberships == {
            "proof": [{"statement_index": 0, "parts": ["proof"]}],
            "statement": [{"statement_index": 0, "parts": ["statement"]}],
            "tail": [],
        }
        assert {
            column["name"]
            for column in inspect(connection).get_columns("document_chunks")
        } == {
            "id",
            "document_id",
            "chunk_id",
            "text",
            "search_text",
            "markdown_start_offset",
            "markdown_end_offset",
            "statement_part_memberships_json",
            "embedding",
        }
        assert "rag_manifest_json" not in {
            column["name"]
            for column in inspect(connection).get_columns("document_artifacts")
        }
        state = (
            connection.execute(
                text(
                    "SELECT status, rag_indexing_state, rag_embedding_plan_key "
                    "FROM documents WHERE id = :id"
                ),
                {"id": str(document_id)},
            )
            .mappings()
            .one()
        )
        assert state == {
            "status": "indexed",
            "rag_indexing_state": "completed",
            "rag_embedding_plan_key": "a" * 64,
        }

        migration.downgrade()
        downgraded = (
            connection.execute(
                text(
                    "SELECT source_offsets, statement_indices_json FROM document_chunks "
                    "WHERE chunk_id = 'proof'"
                )
            )
            .mappings()
            .one()
        )
        assert json.loads(downgraded["source_offsets"]) == {"start": 11, "end": 17}
        assert json.loads(downgraded["statement_indices_json"]) == [0]


@pytest.mark.parametrize(
    ("unsafe_membership", "state"),
    [(True, "completed"), (False, "active")],
)
def test_compact_rag_upgrade_explicitly_reindexes_unsafe_rows(
    monkeypatch: pytest.MonkeyPatch,
    unsafe_membership: bool,
    state: str,
) -> None:
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        document_id = _create_pre_compact_rag_schema(
            connection,
            unsafe_membership=unsafe_membership,
            state=state,
        )
        connection.commit()
        _upgrade(connection, monkeypatch)

        _assert_reindexed(connection, document_id)


@pytest.mark.parametrize(
    "corruption",
    [
        "stale_alignment",
        "stale_pdf_lines",
        "malformed_pdf_lines",
        "partial_pages",
        "missing_canonical_line",
        "malformed_inferred_bbox",
        "missing_build_identity",
    ],
)
def test_compact_rag_upgrade_reindexes_unservable_alignment(
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        document_id = _create_pre_compact_rag_schema(connection)
        if corruption == "stale_alignment":
            connection.execute(
                text("UPDATE document_alignment_pages SET alignment_version = 9")
            )
        elif corruption == "stale_pdf_lines":
            connection.execute(
                text("UPDATE document_artifacts SET pdf_line_index_version = 1")
            )
        elif corruption == "malformed_pdf_lines":
            payload = _pdf_line_index_payload()
            payload["lines"][0]["bbox_2d"] = [4, 4, 1, 1]
            connection.execute(
                text("UPDATE document_artifacts SET pdf_line_index_json = :payload"),
                {"payload": json.dumps(payload)},
            )
        elif corruption == "partial_pages":
            connection.execute(
                text("UPDATE document_artifacts SET pdf_line_index_json = :payload"),
                {
                    "payload": json.dumps(
                        _pdf_line_index_payload(include_second_page=True)
                    )
                },
            )
        elif corruption == "missing_canonical_line":
            connection.execute(
                text("UPDATE document_alignment_pages SET alignment_json = :payload"),
                {
                    "payload": json.dumps(
                        {
                            "version": 6,
                            "mappings": [
                                {
                                    "markdown_start": 0,
                                    "markdown_end": len(_MARKDOWN),
                                    "global_pdf_line_index": 99,
                                }
                            ],
                        }
                    )
                },
            )
        elif corruption == "malformed_inferred_bbox":
            connection.execute(
                text("UPDATE document_alignment_pages SET alignment_json = :payload"),
                {
                    "payload": json.dumps(
                        {
                            "version": 6,
                            "mappings": [
                                {
                                    "markdown_start": 0,
                                    "markdown_end": len(_MARKDOWN),
                                    "global_pdf_line_index": None,
                                    "page_index": 0,
                                    "inferred_bbox": [4, 4, 1, 1],
                                }
                            ],
                        }
                    )
                },
            )
        else:
            connection.execute(
                text("UPDATE document_alignment_pages SET alignment_build_id = NULL")
            )
        connection.commit()

        _upgrade(connection, monkeypatch)

        _assert_reindexed(connection, document_id)


def test_compact_rag_upgrade_retains_exact_inferred_alignment_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine("sqlite://")
    inferred_bbox = [5.0, 6.0, 70.0, 30.0]
    with engine.connect() as connection:
        _create_pre_compact_rag_schema(connection)
        connection.execute(
            text("UPDATE document_alignment_pages SET alignment_json = :payload"),
            {
                "payload": json.dumps(
                    {
                        "version": 6,
                        "mappings": [
                            {
                                "markdown_start": 0,
                                "markdown_end": len(_MARKDOWN),
                                "global_pdf_line_index": None,
                                "page_index": 0,
                                "inferred_bbox": inferred_bbox,
                            }
                        ],
                    }
                )
            },
        )
        connection.execute(
            text(
                "UPDATE document_chunks SET pdf_regions_json = :pdf, "
                "line_regions_json = :lines"
            ),
            {
                "pdf": json.dumps([{"page_index": 0, "bbox_2d": inferred_bbox}]),
                "lines": json.dumps([{"page_index": 0, "bbox_2d": inferred_bbox}]),
            },
        )
        connection.commit()

        _upgrade(connection, monkeypatch)

        assert (
            connection.execute(
                text("SELECT count(*) FROM document_chunks")
            ).scalar_one()
            == 3
        )


def test_compact_rag_upgrade_reindexes_legacy_geometry_disagreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        document_id = _create_pre_compact_rag_schema(connection)
        connection.execute(
            text(
                "UPDATE document_chunks SET pdf_regions_json = :regions "
                "WHERE chunk_id = 'tail'"
            ),
            {"regions": json.dumps([{"page_index": 0, "bbox_2d": [0, 0, 1, 1]}])},
        )
        connection.commit()

        _upgrade(connection, monkeypatch)

        _assert_reindexed(connection, document_id)


@pytest.mark.parametrize("ownership_failure", ["zero", "split", "multiple"])
def test_compact_rag_upgrade_reindexes_nonatomic_statement_part_ownership(
    monkeypatch: pytest.MonkeyPatch,
    ownership_failure: str,
) -> None:
    engine = create_engine("sqlite://")
    with engine.connect() as connection:
        document_id = _create_pre_compact_rag_schema(connection)
        if ownership_failure == "zero":
            connection.execute(
                text("DELETE FROM document_chunks WHERE chunk_id = 'statement'")
            )
        elif ownership_failure == "split":
            connection.execute(
                text(
                    "UPDATE document_chunks SET text = 'State', "
                    "search_text = 'state', source_offsets = :source, "
                    "markdown_end_offset = 5, statement_indices_json = '[]', "
                    "statement_part_memberships_json = '[]' "
                    "WHERE chunk_id = 'statement'"
                ),
                {"source": json.dumps({"start": 0, "end": 5})},
            )
        else:
            connection.execute(
                text(
                    "INSERT INTO document_chunks SELECT :new_id, document_id, "
                    "'statement-copy', text, search_text, source_offsets, "
                    "markdown_start_offset, markdown_end_offset, markdown_start_line, "
                    "markdown_end_line, page_start_index, page_end_index, "
                    "page_indices_json, pdf_regions_json, line_regions_json, "
                    "statement_indices_json, statement_part_memberships_json, "
                    "math_spans_json, is_oversized, embedding, created_at, updated_at "
                    "FROM document_chunks WHERE chunk_id = 'statement'"
                ),
                {"new_id": str(uuid4())},
            )
        connection.commit()

        _upgrade(connection, monkeypatch)

        _assert_reindexed(connection, document_id)
