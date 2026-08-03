from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import MetaData, Table, inspect, select, text

from app.chat.context.project_documents import (
    project_document_context_diff,
    document_ledger_from_metadata,
)
from app.projects.snapshots import ProjectDocumentSnapshot
from tests.app.db.migration_test_support import migration_database
from tests.app.db.migration_test_support import load_migration_module


LEGACY_REVISION = "0063_simplify_rag_resume"
CURRENT_REVISION = "0064_remove_runtime_fingerprints"


def _legacy_snapshot(
    document_id: object,
    *,
    title: str,
    status: str = "indexing_pending",
    checksum_sha256: object = "a" * 64,
    source_pdf_sha256: object = "b" * 64,
    ocr_markdown_sha256: object = "c" * 64,
    ocr_blocks_sha256: object = "d" * 64,
) -> dict[str, object]:
    return {
        "id": str(document_id),
        "title": title,
        "status": status,
        "checksum_sha256": checksum_sha256,
        "source_pdf_sha256": source_pdf_sha256,
        "ocr_markdown_sha256": ocr_markdown_sha256,
        "ocr_blocks_sha256": ocr_blocks_sha256,
    }


def _current_pdf(document_id: object) -> dict[str, object]:
    return {
        "name": "Historical title",
        "document_id": str(document_id),
        "page": None,
    }


def _legacy_turn_context(
    current_snapshot: dict[str, object],
    orphan_snapshot: dict[str, object],
) -> dict[str, object]:
    return {
        "version": 1,
        "frozen_model_context": "Keep these historical model bytes unchanged.",
        "selections": [],
        "project_documents_added": [
            {
                "snapshot": current_snapshot,
                "model_status": "ocr_markdown_no_rag_chunks",
            },
            {
                "snapshot": orphan_snapshot,
                "model_status": "no_ocr_markdown",
            },
        ],
        "project_documents_changed": [],
        "mentioned_statements": None,
        "emitted_reading_position": None,
        "last_announced_reading_position": None,
    }


@pytest.mark.parametrize(
    "digest",
    ["broken", "a" * 63, "A" * 64, "g" * 64, ""],
)
def test_legacy_snapshot_matching_rejects_noncanonical_digests(digest: str) -> None:
    module = load_migration_module("0064_remove_obsolete_runtime_fingerprints.py")
    document_id = uuid4()
    snapshot = _legacy_snapshot(
        document_id,
        title="Malformed",
        status="failed",
        checksum_sha256=digest,
        source_pdf_sha256=digest,
        ocr_markdown_sha256=digest,
        ocr_blocks_sha256=digest,
    )
    identity = module._DocumentIdentity(  # noqa: SLF001
        pipeline_generation_id=str(uuid4()),
        ocr_revision=1,
        checksum_sha256=digest,
        source_pdf_sha256=digest,
        ocr_markdown_sha256=digest,
        ocr_blocks_sha256=digest,
    )

    assert not module._legacy_snapshot_matches_current(snapshot, identity)  # noqa: SLF001
    assert not module._legacy_snapshot_has_ocr(snapshot)  # noqa: SLF001


@pytest.mark.parametrize(
    "digest",
    ["broken", "a" * 63, "A" * 64, "g" * 64, ""],
)
def test_runtime_fingerprint_migration_omits_malformed_ocr_ready_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    digest: str,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        f"migration-remove-malformed-ocr-ready-{len(digest)}-{ord(digest[:1] or '0')}.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        metadata = MetaData()
        projects = Table("projects", metadata, autoload_with=engine)
        documents = Table("documents", metadata, autoload_with=engine)
        threads = Table("chat_threads", metadata, autoload_with=engine)
        messages = Table("chat_messages", metadata, autoload_with=engine)
        project_id = uuid4()
        document_id = uuid4()
        thread_id = uuid4()
        snapshot = _legacy_snapshot(
            document_id,
            title="Malformed OCR identity",
            status="ocr_ready",
            checksum_sha256=digest,
            source_pdf_sha256=digest,
            ocr_markdown_sha256=digest,
            ocr_blocks_sha256=digest,
        )

        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(id=project_id.hex, name="Malformed identity")
            )
            connection.execute(
                documents.insert().values(
                    id=document_id.hex,
                    title="Current document",
                    original_filename="current.pdf",
                    file_size=4,
                    checksum_sha256="a" * 64,
                    pipeline_generation_id=uuid4().hex,
                    status="ocr_ready",
                )
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id.hex,
                    project_id=project_id.hex,
                    title="Malformed identity thread",
                    metadata_json={
                        "context_baseline": {
                            "schemaVersion": 3,
                            "projectDocumentSnapshots": [snapshot],
                            "initialCurrentPdf": None,
                        },
                        "project_document_snapshot_ledger": {
                            "schema_version": 1,
                            "snapshots": [snapshot],
                        },
                    },
                )
            )
            connection.execute(
                messages.insert().values(
                    id=uuid4().hex,
                    thread_id=thread_id.hex,
                    role="human",
                    content="Question",
                    metadata_json=None,
                    turn_context_json=_legacy_turn_context(snapshot, snapshot),
                    turn_id=uuid4().hex,
                )
            )

        command.upgrade(config, CURRENT_REVISION)

        migrated = MetaData()
        migrated_threads = Table("chat_threads", migrated, autoload_with=engine)
        migrated_messages = Table("chat_messages", migrated, autoload_with=engine)
        with engine.connect() as connection:
            thread_metadata = connection.scalar(
                select(migrated_threads.c.metadata_json).where(
                    migrated_threads.c.id == thread_id.hex
                )
            )
            turn_context = connection.scalar(
                select(migrated_messages.c.turn_context_json).where(
                    migrated_messages.c.thread_id == thread_id.hex
                )
            )

        assert thread_metadata["context_baseline"]["projectDocumentSnapshots"] == []
        assert thread_metadata["project_document_snapshot_ledger"]["snapshots"] == []
        assert turn_context["project_documents_added"] == []


def test_runtime_fingerprint_migration_prunes_orphans_before_discarded_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-remove-runtime-fingerprints-prune-orphans.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        metadata = MetaData()
        projects = Table("projects", metadata, autoload_with=engine)
        documents = Table("documents", metadata, autoload_with=engine)
        artifacts = Table("document_artifacts", metadata, autoload_with=engine)
        threads = Table("chat_threads", metadata, autoload_with=engine)
        messages = Table("chat_messages", metadata, autoload_with=engine)
        project_id = uuid4()
        document_id = uuid4()
        orphan_id = uuid4()
        generation_id = uuid4()
        legacy_thread_id = uuid4()
        current_thread_id = uuid4()
        live_legacy = _legacy_snapshot(document_id, title="Historical title")
        legacy_orphans: list[dict[str, object]] = [
            {"id": str(orphan_id)},
            {"id": 17, "title": None, "status": None},
            {"id": "not-a-uuid", "title": None, "status": None},
            {},
        ]
        live_current = {
            "id": str(document_id),
            "title": "Current-shaped title",
            "status": "indexing_pending",
            "pipeline_generation_id": str(generation_id),
            "ocr_revision": 1,
        }
        current_orphan = {
            "id": str(orphan_id),
            "title": None,
            "status": None,
            "pipeline_generation_id": "not-a-generation",
            "ocr_revision": "not-a-revision",
        }

        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(id=project_id.hex, name="Orphan pruning")
            )
            connection.execute(
                documents.insert().values(
                    id=document_id.hex,
                    title="Current title",
                    original_filename="current.pdf",
                    file_size=4,
                    checksum_sha256="a" * 64,
                    pipeline_generation_id=generation_id.hex,
                    status="indexing_pending",
                )
            )
            connection.execute(
                artifacts.insert().values(
                    document_id=document_id.hex,
                    source_pdf=b"%PDF",
                    source_pdf_sha256="b" * 64,
                    ocr_markdown="Markdown",
                    ocr_markdown_sha256="c" * 64,
                    ocr_blocks_json=[],
                    ocr_blocks_sha256="d" * 64,
                    ocr_revision=1,
                )
            )
            connection.execute(
                threads.insert(),
                [
                    {
                        "id": legacy_thread_id.hex,
                        "project_id": project_id.hex,
                        "title": "Legacy snapshots",
                        "metadata_json": {
                            "context_baseline": {
                                "schemaVersion": 3,
                                "projectDocumentSnapshots": [
                                    live_legacy,
                                    *legacy_orphans,
                                ],
                                "initialCurrentPdf": None,
                            },
                            "project_document_snapshot_ledger": {
                                "schema_version": 1,
                                "snapshots": [live_legacy, *legacy_orphans],
                            },
                        },
                    },
                    {
                        "id": current_thread_id.hex,
                        "project_id": project_id.hex,
                        "title": "Current snapshots",
                        "metadata_json": {
                            "context_baseline": {
                                "schemaVersion": 4,
                                "projectDocumentSnapshots": [
                                    live_current,
                                    current_orphan,
                                ],
                                "initialCurrentPdf": None,
                            },
                            "project_document_snapshot_ledger": {
                                "schema_version": 2,
                                "snapshots": [live_current, current_orphan],
                            },
                        },
                    },
                ],
            )
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": uuid4().hex,
                        "thread_id": legacy_thread_id.hex,
                        "role": "human",
                        "content": "Legacy question",
                        "metadata_json": None,
                        "turn_context_json": {
                            **_legacy_turn_context(live_legacy, legacy_orphans[0]),
                            "project_documents_added": [
                                {
                                    "snapshot": live_legacy,
                                    "model_status": "ocr_markdown_no_rag_chunks",
                                },
                                {
                                    "snapshot": legacy_orphans[0],
                                    "model_status": {"opaque": True},
                                },
                                {
                                    "snapshot": legacy_orphans[1],
                                    "model_status": 17,
                                },
                                {
                                    "snapshot": legacy_orphans[2],
                                    "model_status": [],
                                },
                                {
                                    "snapshot": legacy_orphans[3],
                                    "model_status": None,
                                },
                            ],
                        },
                        "turn_id": uuid4().hex,
                    },
                    {
                        "id": uuid4().hex,
                        "thread_id": current_thread_id.hex,
                        "role": "human",
                        "content": "Current question",
                        "metadata_json": None,
                        "turn_context_json": {
                            **_legacy_turn_context(live_current, current_orphan),
                            "version": 2,
                            "project_documents_added": [
                                {
                                    "snapshot": live_current,
                                    "model_status": "ocr_markdown_no_rag_chunks",
                                },
                                {
                                    "snapshot": current_orphan,
                                    "model_status": {"opaque": True},
                                },
                            ],
                        },
                        "turn_id": uuid4().hex,
                    },
                ],
            )

        command.upgrade(config, CURRENT_REVISION)

        migrated = MetaData()
        migrated_threads = Table("chat_threads", migrated, autoload_with=engine)
        migrated_messages = Table("chat_messages", migrated, autoload_with=engine)
        with engine.connect() as connection:
            stored_threads = {
                str(row.id): row.metadata_json
                for row in connection.execute(select(migrated_threads))
            }
            stored_turns = {
                str(row.thread_id): row.turn_context_json
                for row in connection.execute(select(migrated_messages))
            }

        expected_by_thread = {
            legacy_thread_id.hex: {
                **live_current,
                "title": "Historical title",
            },
            current_thread_id.hex: live_current,
        }
        for thread_id, expected_snapshot in expected_by_thread.items():
            thread_metadata = stored_threads[thread_id]
            assert thread_metadata["context_baseline"]["projectDocumentSnapshots"] == [
                expected_snapshot
            ]
            assert thread_metadata["project_document_snapshot_ledger"]["snapshots"] == [
                expected_snapshot
            ]
            assert stored_turns[thread_id]["project_documents_added"] == [
                {
                    "snapshot": expected_snapshot,
                    "model_status": "ocr_markdown_no_rag_chunks",
                }
            ]


def test_runtime_fingerprint_migration_rewrites_chat_and_preserves_completed_rag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-remove-runtime-fingerprints.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)

        metadata = MetaData()
        projects = Table("projects", metadata, autoload_with=engine)
        documents = Table("documents", metadata, autoload_with=engine)
        artifacts = Table("document_artifacts", metadata, autoload_with=engine)
        chunks = Table("document_chunks", metadata, autoload_with=engine)
        extraction_parts = Table(
            "document_statement_extraction_parts", metadata, autoload_with=engine
        )
        statements = Table("document_statements", metadata, autoload_with=engine)
        threads = Table("chat_threads", metadata, autoload_with=engine)
        messages = Table("chat_messages", metadata, autoload_with=engine)

        project_id = uuid4()
        partial_id = uuid4()
        completed_id = uuid4()
        progress_id = uuid4()
        orphan_id = uuid4()
        partial_generation = uuid4()
        completed_generation = uuid4()
        progress_generation = uuid4()
        thread_id = uuid4()
        message_id = uuid4()
        partial_snapshot = _legacy_snapshot(partial_id, title="Historical partial")
        orphan_snapshot = _legacy_snapshot(orphan_id, title="Deleted paper")
        baseline = {
            "schemaVersion": 3,
            "projectDocumentSnapshots": [partial_snapshot, orphan_snapshot],
            "initialCurrentPdf": _current_pdf(orphan_id),
        }
        ledger = {
            "schema_version": 1,
            "snapshots": [partial_snapshot, orphan_snapshot],
        }
        turn_context = _legacy_turn_context(partial_snapshot, orphan_snapshot)

        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(id=project_id.hex, name="Migration project")
            )
            connection.execute(
                documents.insert(),
                [
                    {
                        "id": partial_id.hex,
                        "title": "Current partial title",
                        "original_filename": "partial.pdf",
                        "file_size": 4,
                        "checksum_sha256": "a" * 64,
                        "pipeline_generation_id": partial_generation.hex,
                        "status": "indexing_pending",
                        "processing_progress_json": {
                            "phase": "indexing",
                            "completed": 1,
                            "total": 2,
                            "unit": "chunks",
                        },
                        "rag_indexing_state": "active",
                        "rag_indexing_run_token": uuid4().hex,
                        "rag_indexing_source_ocr_markdown_sha256": "2" * 64,
                        "rag_indexing_source_ocr_blocks_sha256": "3" * 64,
                        "rag_indexing_source_pdf_sha256": "4" * 64,
                        "rag_embedding_plan_key": None,
                    },
                    {
                        "id": completed_id.hex,
                        "title": "Completed",
                        "original_filename": "completed.pdf",
                        "file_size": 4,
                        "checksum_sha256": "5" * 64,
                        "pipeline_generation_id": completed_generation.hex,
                        "status": "indexed",
                        "processing_progress_json": None,
                        "rag_indexing_state": "completed",
                        "rag_indexing_run_token": uuid4().hex,
                        "rag_indexing_source_ocr_markdown_sha256": "6" * 64,
                        "rag_indexing_source_ocr_blocks_sha256": "7" * 64,
                        "rag_indexing_source_pdf_sha256": "8" * 64,
                        "rag_embedding_plan_key": "9" * 64,
                    },
                    {
                        "id": progress_id.hex,
                        "title": "Progress only",
                        "original_filename": "progress.pdf",
                        "file_size": 4,
                        "checksum_sha256": "a" * 64,
                        "pipeline_generation_id": progress_generation.hex,
                        "status": "ocr_ready",
                        "processing_progress_json": {
                            "phase": "indexing",
                            "completed": 3,
                            "total": 5,
                            "unit": "chunks",
                            "message": "Embedding batch",
                            "future_field": "preserved",
                        },
                        "rag_indexing_state": None,
                        "rag_indexing_run_token": None,
                        "rag_indexing_source_ocr_markdown_sha256": None,
                        "rag_indexing_source_ocr_blocks_sha256": None,
                        "rag_indexing_source_pdf_sha256": None,
                        "rag_embedding_plan_key": None,
                    },
                ],
            )
            connection.execute(
                artifacts.insert(),
                [
                    {
                        "document_id": partial_id.hex,
                        "source_pdf": b"%PDF",
                        "annotated_pdf": b"annotated",
                        "annotated_pdf_sha256": "b" * 64,
                        "ocr_markdown": "Partial markdown",
                        "ocr_markdown_sha256": "c" * 64,
                        "ocr_blocks_json": [],
                        "ocr_blocks_sha256": "d" * 64,
                        "source_pdf_sha256": "b" * 64,
                        "ocr_revision": 7,
                        "rag_manifest_json": {"stale": True},
                        "annotation_revision": 2,
                    },
                    {
                        "document_id": completed_id.hex,
                        "source_pdf": b"%PDF",
                        "annotated_pdf": None,
                        "annotated_pdf_sha256": None,
                        "ocr_markdown": "Completed markdown",
                        "ocr_markdown_sha256": "f" * 64,
                        "ocr_blocks_json": [],
                        "ocr_blocks_sha256": "1" * 64,
                        "source_pdf_sha256": "2" * 64,
                        "ocr_revision": 4,
                        "rag_manifest_json": {"complete": True},
                        "annotation_revision": 0,
                    },
                ],
            )
            connection.execute(
                chunks.insert(),
                [
                    {
                        "id": uuid4().hex,
                        "document_id": partial_id.hex,
                        "chunk_id": "partial-1",
                        "text": "Partial chunk",
                        "search_text": "Partial chunk",
                        "is_oversized": False,
                        "embedding": [0.1] * 1024,
                    },
                    {
                        "id": uuid4().hex,
                        "document_id": completed_id.hex,
                        "chunk_id": "complete-1",
                        "text": "Complete chunk",
                        "search_text": "Complete chunk",
                        "is_oversized": False,
                        "embedding": [0.2] * 1024,
                    },
                ],
            )
            connection.execute(
                extraction_parts.insert().values(
                    document_id=partial_id.hex,
                    run_key="r" * 64,
                    chunk_id="part-1",
                    source_start=0,
                    source_end=7,
                    source_text_sha256="3" * 64,
                    payload_json={"statements": []},
                )
            )
            connection.execute(
                statements.insert().values(
                    id=uuid4().hex,
                    document_id=partial_id.hex,
                    statement_index=0,
                    statement_type="theorem",
                    system_number="1",
                    statement_text="A theorem.",
                    source_resolved_statements_sha256="4" * 64,
                )
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id.hex,
                    project_id=project_id.hex,
                    title="Historical thread",
                    metadata_json={
                        "context_baseline": baseline,
                        "project_document_snapshot_ledger": ledger,
                        "unrelated": {"keep": True},
                    },
                )
            )
            connection.execute(
                messages.insert().values(
                    id=message_id.hex,
                    thread_id=thread_id.hex,
                    role="human",
                    content="Question",
                    metadata_json=None,
                    turn_context_json=turn_context,
                    turn_id=uuid4().hex,
                )
            )

        command.upgrade(config, CURRENT_REVISION)

        inspector = inspect(engine)
        document_columns = {
            str(column["name"]) for column in inspector.get_columns("documents")
        }
        artifact_columns = {
            str(column["name"])
            for column in inspector.get_columns("document_artifacts")
        }
        extraction_columns = {
            str(column["name"])
            for column in inspector.get_columns("document_statement_extraction_parts")
        }
        statement_columns = {
            str(column["name"])
            for column in inspector.get_columns("document_statements")
        }
        document_indexes = {
            str(index["name"]) for index in inspector.get_indexes("documents")
        }
        assert "checksum_sha256" in document_columns
        assert "rag_embedding_plan_key" in document_columns
        assert {
            "rag_indexing_source_ocr_markdown_sha256",
            "rag_indexing_source_ocr_blocks_sha256",
            "rag_indexing_source_pdf_sha256",
        }.isdisjoint(document_columns)
        assert "ix_documents_checksum_sha256" not in document_indexes
        assert {
            "annotated_pdf_sha256",
            "ocr_markdown_sha256",
            "ocr_blocks_sha256",
            "source_pdf_sha256",
        }.isdisjoint(artifact_columns)
        assert "source_text_sha256" not in extraction_columns
        assert "source_resolved_statements_sha256" not in statement_columns

        upgraded = MetaData()
        final_documents = Table("documents", upgraded, autoload_with=engine)
        final_artifacts = Table("document_artifacts", upgraded, autoload_with=engine)
        final_chunks = Table("document_chunks", upgraded, autoload_with=engine)
        final_parts = Table(
            "document_statement_extraction_parts", upgraded, autoload_with=engine
        )
        final_statements = Table("document_statements", upgraded, autoload_with=engine)
        final_threads = Table("chat_threads", upgraded, autoload_with=engine)
        final_messages = Table("chat_messages", upgraded, autoload_with=engine)
        with engine.connect() as connection:
            document_rows = {
                str(row.id): row for row in connection.execute(select(final_documents))
            }
            artifact_rows = {
                str(row.document_id): row
                for row in connection.execute(select(final_artifacts))
            }
            chunk_rows = list(connection.execute(select(final_chunks)))
            part_count = connection.scalar(
                select(sa.func.count()).select_from(final_parts)
            )
            statement_count = connection.scalar(
                select(sa.func.count()).select_from(final_statements)
            )
            thread_metadata = connection.scalar(
                select(final_threads.c.metadata_json).where(
                    final_threads.c.id == thread_id.hex
                )
            )
            stored_turn = connection.scalar(
                select(final_messages.c.turn_context_json).where(
                    final_messages.c.id == message_id.hex
                )
            )

        partial_row = document_rows[partial_id.hex]
        completed_row = document_rows[completed_id.hex]
        progress_row = document_rows[progress_id.hex]
        assert partial_row.status == "indexing_failed"
        assert partial_row.rag_indexing_state == "interrupted"
        assert partial_row.processing_progress_json is None
        assert artifact_rows[partial_id.hex].rag_manifest_json is None
        assert completed_row.status == "indexed"
        assert completed_row.rag_indexing_state == "completed"
        assert completed_row.rag_embedding_plan_key == "9" * 64
        assert artifact_rows[completed_id.hex].rag_manifest_json == {"complete": True}
        assert [(row.document_id, row.chunk_id) for row in chunk_rows] == [
            (completed_id.hex, "complete-1")
        ]
        assert progress_row.processing_progress_json == {
            "phase": "embedding",
            "completed": 3,
            "total": 5,
            "unit": "chunks",
            "message": "Embedding batch",
            "future_field": "preserved",
        }
        assert part_count == 1
        assert statement_count == 1

        assert thread_metadata["unrelated"] == {"keep": True}
        assert thread_metadata["context_baseline"] == {
            "schemaVersion": 4,
            "projectDocumentSnapshots": [
                {
                    "id": str(partial_id),
                    "title": "Historical partial",
                    "status": "indexing_pending",
                    "pipeline_generation_id": str(partial_generation),
                    "ocr_revision": 7,
                }
            ],
            "initialCurrentPdf": _current_pdf(orphan_id),
        }
        assert thread_metadata["project_document_snapshot_ledger"] == {
            "schema_version": 2,
            "snapshots": thread_metadata["context_baseline"][
                "projectDocumentSnapshots"
            ],
        }
        assert stored_turn["version"] == 2
        assert stored_turn["frozen_model_context"] == (
            "Keep these historical model bytes unchanged."
        )
        assert stored_turn["project_documents_added"] == [
            {
                "snapshot": thread_metadata["context_baseline"][
                    "projectDocumentSnapshots"
                ][0],
                "model_status": "ocr_markdown_no_rag_chunks",
            }
        ]
        assert stored_turn["project_documents_changed"] == []
        assert stored_turn["selections"] == []
        assert stored_turn["mentioned_statements"] is None
        assert stored_turn["emitted_reading_position"] is None
        assert stored_turn["last_announced_reading_position"] is None

        with pytest.raises(RuntimeError, match="forward-only"):
            command.downgrade(config, LEGACY_REVISION)
        with engine.connect() as connection:
            assert connection.scalar(
                text("SELECT version_num FROM alembic_version")
            ) == (CURRENT_REVISION)


def test_runtime_fingerprint_migration_preserves_snapshot_change_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-remove-runtime-fingerprints-snapshot-identity.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        metadata = MetaData()
        projects = Table("projects", metadata, autoload_with=engine)
        documents = Table("documents", metadata, autoload_with=engine)
        artifacts = Table("document_artifacts", metadata, autoload_with=engine)
        threads = Table("chat_threads", metadata, autoload_with=engine)
        messages = Table("chat_messages", metadata, autoload_with=engine)

        project_id = uuid4()
        thread_id = uuid4()
        message_id = uuid4()
        matching_id = uuid4()
        changed_id = uuid4()
        historical_ocr_id = uuid4()
        current_ocr_id = uuid4()
        malformed_id = uuid4()
        orphan_id = uuid4()
        generations = {
            document_id: uuid4()
            for document_id in (
                matching_id,
                changed_id,
                historical_ocr_id,
                current_ocr_id,
                malformed_id,
            )
        }
        matching_snapshot = _legacy_snapshot(
            matching_id,
            title="Matching",
            status="failed",
        )
        matching_snapshot["opaque_snapshot_field"] = {"keep": False}
        changed_snapshot = _legacy_snapshot(
            changed_id,
            title="Changed",
            status="failed",
        )
        historical_ocr_snapshot = _legacy_snapshot(
            historical_ocr_id,
            title="Historical OCR",
            status="failed",
        )
        current_ocr_snapshot = _legacy_snapshot(
            current_ocr_id,
            title="Current OCR",
            status="failed",
            ocr_markdown_sha256=None,
        )
        malformed_snapshot = _legacy_snapshot(
            malformed_id,
            title="Malformed legacy digest",
            status="failed",
            source_pdf_sha256=17,
            ocr_markdown_sha256=29,
        )
        malformed_snapshot.pop("checksum_sha256")
        orphan_snapshot = _legacy_snapshot(
            orphan_id,
            title="Deleted document",
            status="failed",
            ocr_markdown_sha256=23,
        )
        orphan_snapshot.pop("ocr_blocks_sha256")
        snapshots = [
            matching_snapshot,
            changed_snapshot,
            historical_ocr_snapshot,
            current_ocr_snapshot,
            malformed_snapshot,
            orphan_snapshot,
        ]
        baseline = {
            "schemaVersion": 3,
            "projectDocumentSnapshots": snapshots,
            "initialCurrentPdf": None,
            "opaque_baseline_field": {"keep": False},
        }
        ledger = {
            "schema_version": 1,
            "snapshots": snapshots,
            "opaque_ledger_field": {"keep": False},
        }
        turn_context = {
            "version": 1,
            "frozen_model_context": "Historical context.",
            "selections": [],
            "project_documents_added": [
                {
                    "snapshot": snapshot,
                    "model_status": "no_ocr_markdown",
                    "opaque_event_field": {"keep": False},
                }
                for snapshot in snapshots
            ],
            "project_documents_changed": [],
            "mentioned_statements": None,
            "emitted_reading_position": None,
            "last_announced_reading_position": None,
            "opaque_turn_context_field": {"keep": False},
        }

        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(id=project_id.hex, name="Snapshot migration")
            )
            connection.execute(
                documents.insert(),
                [
                    {
                        "id": document_id.hex,
                        "title": title,
                        "original_filename": f"{title}.pdf",
                        "file_size": 4,
                        "checksum_sha256": "a" * 64,
                        "pipeline_generation_id": generations[document_id].hex,
                        "status": "failed",
                    }
                    for document_id, title in (
                        (matching_id, "Matching"),
                        (changed_id, "Changed"),
                        (historical_ocr_id, "Historical OCR"),
                        (current_ocr_id, "Current OCR"),
                        (malformed_id, "Malformed legacy digest"),
                    )
                ],
            )
            connection.execute(
                artifacts.insert(),
                [
                    {
                        "document_id": matching_id.hex,
                        "source_pdf": b"%PDF",
                        "source_pdf_sha256": "b" * 64,
                        "ocr_markdown": "Matching markdown.",
                        "ocr_markdown_sha256": "c" * 64,
                        "ocr_blocks_json": [],
                        "ocr_blocks_sha256": "d" * 64,
                        "ocr_revision": 3,
                    },
                    {
                        "document_id": changed_id.hex,
                        "source_pdf": b"%PDF",
                        "source_pdf_sha256": "e" * 64,
                        "ocr_markdown": "Changed markdown.",
                        "ocr_markdown_sha256": "f" * 64,
                        "ocr_blocks_json": [],
                        "ocr_blocks_sha256": "1" * 64,
                        "ocr_revision": 4,
                    },
                    {
                        "document_id": current_ocr_id.hex,
                        "source_pdf": b"%PDF",
                        "source_pdf_sha256": "b" * 64,
                        "ocr_markdown": "New OCR markdown.",
                        "ocr_markdown_sha256": "c" * 64,
                        "ocr_blocks_json": [],
                        "ocr_blocks_sha256": "d" * 64,
                        "ocr_revision": 2,
                    },
                ],
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id.hex,
                    project_id=project_id.hex,
                    title="Snapshot thread",
                    metadata_json={
                        "context_baseline": baseline,
                        "project_document_snapshot_ledger": ledger,
                    },
                )
            )
            connection.execute(
                messages.insert().values(
                    id=message_id.hex,
                    thread_id=thread_id.hex,
                    role="human",
                    content="Question",
                    metadata_json=None,
                    turn_context_json=turn_context,
                    turn_id=uuid4().hex,
                )
            )

        command.upgrade(config, CURRENT_REVISION)

        migrated = MetaData()
        migrated_threads = Table("chat_threads", migrated, autoload_with=engine)
        migrated_messages = Table("chat_messages", migrated, autoload_with=engine)
        with engine.connect() as connection:
            thread_metadata = connection.scalar(
                select(migrated_threads.c.metadata_json).where(
                    migrated_threads.c.id == thread_id.hex
                )
            )
            stored_turn = connection.scalar(
                select(migrated_messages.c.turn_context_json).where(
                    migrated_messages.c.id == message_id.hex
                )
            )

        migrated_snapshots = document_ledger_from_metadata(
            thread_metadata["project_document_snapshot_ledger"]
        )
        by_id = {snapshot.id: snapshot for snapshot in migrated_snapshots}
        retained_ids = {
            str(matching_id),
            str(changed_id),
            str(historical_ocr_id),
            str(current_ocr_id),
            str(malformed_id),
        }
        assert set(by_id) == retained_ids
        migrated_metadata = [snapshot.to_metadata() for snapshot in migrated_snapshots]
        assert (
            thread_metadata["context_baseline"]["projectDocumentSnapshots"]
            == migrated_metadata
        )
        assert set(thread_metadata["context_baseline"]) == {
            "schemaVersion",
            "projectDocumentSnapshots",
            "initialCurrentPdf",
        }
        assert set(thread_metadata["project_document_snapshot_ledger"]) == {
            "schema_version",
            "snapshots",
        }
        assert set(stored_turn) == {
            "version",
            "frozen_model_context",
            "selections",
            "project_documents_added",
            "project_documents_changed",
            "mentioned_statements",
            "emitted_reading_position",
            "last_announced_reading_position",
        }
        assert all(
            set(event) == {"snapshot", "model_status"}
            for event in stored_turn["project_documents_added"]
        )
        assert all(
            set(snapshot)
            == {
                "id",
                "title",
                "status",
                "pipeline_generation_id",
                "ocr_revision",
            }
            for snapshot in migrated_metadata
        )
        assert [
            event["snapshot"] for event in stored_turn["project_documents_added"]
        ] == migrated_metadata

        matching = by_id[str(matching_id)]
        assert matching.pipeline_generation_id == str(generations[matching_id])
        assert matching.ocr_revision == 3
        matching_current = ProjectDocumentSnapshot(
            id=str(matching_id),
            title="Matching",
            status="failed",
            pipeline_generation_id=str(generations[matching_id]),
            ocr_revision=3,
        )
        assert (
            project_document_context_diff(
                known_snapshots=(matching,), documents=(matching_current,)
            ).changed
            == ()
        )

        changed = by_id[str(changed_id)]
        assert changed.pipeline_generation_id != str(generations[changed_id])
        assert (
            str(UUID(changed.pipeline_generation_id)) == changed.pipeline_generation_id
        )
        assert changed.ocr_revision == 1
        changed_current = ProjectDocumentSnapshot(
            id=str(changed_id),
            title="Changed",
            status="failed",
            pipeline_generation_id=str(generations[changed_id]),
            ocr_revision=4,
        )
        first_diff = project_document_context_diff(
            known_snapshots=(changed,), documents=(changed_current,)
        )
        assert [event.snapshot for event in first_diff.changed] == [changed_current]
        assert (
            project_document_context_diff(
                known_snapshots=(changed_current,), documents=(changed_current,)
            ).changed
            == ()
        )

        assert by_id[str(historical_ocr_id)].has_ocr
        assert by_id[str(historical_ocr_id)].ocr_revision == 1
        assert not by_id[str(current_ocr_id)].has_ocr
        assert by_id[str(current_ocr_id)].ocr_revision == 0
        assert not by_id[str(malformed_id)].has_ocr
        assert by_id[str(malformed_id)].ocr_revision == 0
        assert by_id[str(malformed_id)].pipeline_generation_id != str(
            generations[malformed_id]
        )

        added_current = ProjectDocumentSnapshot(
            id=str(orphan_id),
            title="Re-added document",
            status="uploaded",
            pipeline_generation_id=str(uuid4()),
            ocr_revision=0,
        )
        readded_diff = project_document_context_diff(
            known_snapshots=migrated_snapshots,
            documents=(*migrated_snapshots, added_current),
        )
        assert [event.snapshot for event in readded_diff.added] == [added_current]


def test_runtime_fingerprint_migration_rejects_live_event_status_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-remove-runtime-fingerprints-live-event-status.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        metadata = MetaData()
        projects = Table("projects", metadata, autoload_with=engine)
        documents = Table("documents", metadata, autoload_with=engine)
        threads = Table("chat_threads", metadata, autoload_with=engine)
        messages = Table("chat_messages", metadata, autoload_with=engine)
        project_id = uuid4()
        document_id = uuid4()
        thread_id = uuid4()
        generation_id = uuid4()
        snapshot = _legacy_snapshot(
            document_id,
            title="Historical live document",
            status="failed",
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        )
        progress = {
            "phase": "indexing",
            "completed": 1,
            "total": 2,
            "unit": "chunks",
        }
        thread_metadata = {
            "context_baseline": {
                "schemaVersion": 3,
                "projectDocumentSnapshots": [snapshot],
                "initialCurrentPdf": None,
            }
        }
        turn_context = {
            **_legacy_turn_context(snapshot, snapshot),
            "project_documents_added": [
                {
                    "snapshot": snapshot,
                    "model_status": {"opaque": True},
                }
            ],
        }

        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(id=project_id.hex, name="Atomic event error")
            )
            connection.execute(
                documents.insert().values(
                    id=document_id.hex,
                    title="Current live document",
                    original_filename="current.pdf",
                    file_size=4,
                    checksum_sha256="a" * 64,
                    pipeline_generation_id=generation_id.hex,
                    status="failed",
                    processing_progress_json=progress,
                )
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id.hex,
                    project_id=project_id.hex,
                    title="Invalid live event",
                    metadata_json=thread_metadata,
                )
            )
            connection.execute(
                messages.insert().values(
                    id=uuid4().hex,
                    thread_id=thread_id.hex,
                    role="human",
                    content="Question",
                    metadata_json=None,
                    turn_context_json=turn_context,
                    turn_id=uuid4().hex,
                )
            )

        with pytest.raises(RuntimeError, match="model status is invalid"):
            command.upgrade(config, CURRENT_REVISION)

        with engine.connect() as connection:
            assert connection.scalar(
                text("SELECT version_num FROM alembic_version")
            ) == (LEGACY_REVISION)
            assert (
                connection.scalar(
                    select(threads.c.metadata_json).where(threads.c.id == thread_id.hex)
                )
                == thread_metadata
            )
            assert (
                connection.scalar(
                    select(messages.c.turn_context_json).where(
                        messages.c.thread_id == thread_id.hex
                    )
                )
                == turn_context
            )
            assert (
                connection.scalar(
                    select(documents.c.processing_progress_json).where(
                        documents.c.id == document_id.hex
                    )
                )
                == progress
            )
        assert "ix_documents_checksum_sha256" in {
            str(index["name"]) for index in inspect(engine).get_indexes("documents")
        }


def test_runtime_fingerprint_migration_preflights_chat_before_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-remove-runtime-fingerprints-preflight.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        metadata = MetaData()
        projects = Table("projects", metadata, autoload_with=engine)
        documents = Table("documents", metadata, autoload_with=engine)
        threads = Table("chat_threads", metadata, autoload_with=engine)
        project_id = uuid4()
        document_id = uuid4()
        generation_id = uuid4()
        valid_thread_id = uuid4()
        invalid_thread_id = uuid4()
        progress = {
            "phase": "indexing",
            "completed": 1,
            "total": 2,
            "unit": "chunks",
        }
        valid_metadata = {
            "context_baseline": {
                "schemaVersion": 3,
                "projectDocumentSnapshots": [
                    _legacy_snapshot(document_id, title="Historical")
                ],
                "initialCurrentPdf": _current_pdf(document_id),
            }
        }
        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(id=project_id.hex, name="Migration project")
            )
            connection.execute(
                documents.insert().values(
                    id=document_id.hex,
                    title="Current",
                    original_filename="current.pdf",
                    file_size=4,
                    checksum_sha256="a" * 64,
                    pipeline_generation_id=generation_id.hex,
                    status="ocr_ready",
                    processing_progress_json=progress,
                )
            )
            connection.execute(
                threads.insert(),
                [
                    {
                        "id": valid_thread_id.hex,
                        "project_id": project_id.hex,
                        "title": "Valid",
                        "metadata_json": valid_metadata,
                    },
                    {
                        "id": invalid_thread_id.hex,
                        "project_id": project_id.hex,
                        "title": "Invalid",
                        "metadata_json": {
                            "context_baseline": {
                                "schemaVersion": 3,
                                "projectDocumentSnapshots": "not-an-array",
                                "initialCurrentPdf": _current_pdf(document_id),
                            }
                        },
                    },
                ],
            )

        with pytest.raises(RuntimeError, match=str(invalid_thread_id)):
            command.upgrade(config, CURRENT_REVISION)

        with engine.connect() as connection:
            assert connection.scalar(
                text("SELECT version_num FROM alembic_version")
            ) == (LEGACY_REVISION)
            stored_valid = connection.scalar(
                select(threads.c.metadata_json).where(
                    threads.c.id == valid_thread_id.hex
                )
            )
            stored_progress = connection.scalar(
                select(documents.c.processing_progress_json).where(
                    documents.c.id == document_id.hex
                )
            )
        assert stored_valid == valid_metadata
        assert stored_progress == progress
        assert "ix_documents_checksum_sha256" in {
            str(index["name"]) for index in inspect(engine).get_indexes("documents")
        }
