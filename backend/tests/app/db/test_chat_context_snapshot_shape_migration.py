from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import select, text

from tests.app.db.migration_test_support import migration_database


def _tables() -> tuple[sa.TableClause, sa.TableClause, sa.TableClause]:
    return (
        sa.table(
            "projects",
            sa.column("id", sa.Uuid()),
            sa.column("name", sa.String()),
        ),
        sa.table(
            "chat_threads",
            sa.column("id", sa.Uuid()),
            sa.column("project_id", sa.Uuid()),
            sa.column("title", sa.String()),
            sa.column("metadata_json", sa.JSON()),
        ),
        sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("role", sa.String()),
            sa.column("content", sa.Text()),
            sa.column("metadata_json", sa.JSON()),
            sa.column("is_generated_context", sa.Boolean()),
            sa.column("context_event", sa.String()),
        ),
    )


def _snapshot(document_id: str, title: str) -> dict[str, object]:
    return {
        "id": document_id,
        "title": title,
        "status": "ocr_ready",
        "checksum_sha256": "checksum",
        "source_pdf_sha256": "source",
        "ocr_markdown_sha256": "ocr",
        "ocr_blocks_sha256": "blocks",
    }


def _baseline_v2(
    document_id: str,
    second_document_id: str | None = None,
) -> dict[str, object]:
    project_document_items = [
        {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "ocr_markdown_no_rag_chunks",
            "is_current": True,
        }
    ]
    project_document_snapshots = [_snapshot(document_id, "Paper.pdf")]
    if second_document_id is not None:
        project_document_items.append(
            {
                "id": second_document_id,
                "title": "Appendix.pdf",
                "status": "fully_indexed",
                "is_current": False,
            }
        )
        project_document_snapshots.append(_snapshot(second_document_id, "Appendix.pdf"))

    return {
        "schemaVersion": 2,
        "projectDocuments": {
            "total_count": len(project_document_items),
            "rendered_count": len(project_document_items),
            "truncated": False,
            "items": project_document_items,
        },
        "projectDocumentSnapshots": project_document_snapshots,
        "initialCurrentPdf": {
            "name": "Paper.pdf",
            "document_id": document_id,
            "page": {
                "page_index": 2,
                "markdown_window": {
                    "start_line": 20,
                    "end_line": 30,
                    "confidence": "high",
                },
            },
        },
    }


def _old_project_event(
    document_id: str,
    *,
    title: str,
    status: str,
    is_current: bool,
) -> dict[str, object]:
    return {
        "item": {
            "id": document_id,
            "title": title,
            "status": status,
            "is_current": is_current,
        },
        "snapshot": _snapshot(document_id, title),
    }


def _old_statement(
    document_id: str,
    *,
    statement_index: int,
    name: str,
) -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": statement_index,
        "name": name,
        "reference_names": ["Lemma 1"] if statement_index == 2 else [],
        "used_by_names": ["Corollary 3"] if statement_index == 2 else [],
        "markdown_start_line": 10 if statement_index == 2 else None,
        "markdown_end_line": 12 if statement_index == 2 else None,
        "proof_markdown_start_line": 14 if statement_index == 2 else None,
        "proof_markdown_end_line": 18 if statement_index == 2 else None,
    }


def test_chat_context_snapshot_shape_migration_rewrites_supported_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-context-snapshot-shapes.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0040_drop_document_chunk_run_provenance")
        project_id = uuid4()
        thread_id = uuid4()
        document_id = str(uuid4())
        second_document_id = str(uuid4())
        added_id = uuid4()
        changed_id = uuid4()
        mentioned_id = uuid4()
        unrelated_id = uuid4()
        projects, threads, messages = _tables()
        old_baseline = _baseline_v2(document_id, second_document_id)
        old_added = {
            "project_document_events": [
                _old_project_event(
                    document_id,
                    title="Paper.pdf",
                    status="no_ocr_markdown",
                    is_current=True,
                ),
                _old_project_event(
                    second_document_id,
                    title="Appendix.pdf",
                    status="fully_indexed",
                    is_current=False,
                ),
            ]
        }
        old_changed = {
            "project_document_events": [
                _old_project_event(
                    document_id,
                    title="Paper.pdf",
                    status="fully_indexed",
                    is_current=False,
                )
            ]
        }
        old_mentioned = {
            "mentioned_statements": [
                _old_statement(
                    document_id,
                    statement_index=2,
                    name="Theorem 2",
                ),
                _old_statement(
                    document_id,
                    statement_index=4,
                    name="Lemma 4",
                ),
            ]
        }
        unrelated = {"selections": [{"preserve": "exactly"}]}
        with engine.begin() as connection:
            connection.execute(projects.insert().values(id=project_id, name="Project"))
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Thread",
                    metadata_json={
                        "context_baseline": old_baseline,
                        "retained": {"value": True},
                    },
                )
            )
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": added_id,
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "stored added content",
                        "metadata_json": old_added,
                        "is_generated_context": True,
                        "context_event": "project_document_added",
                    },
                    {
                        "id": changed_id,
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "stored changed content",
                        "metadata_json": old_changed,
                        "is_generated_context": True,
                        "context_event": "project_document_changed",
                    },
                    {
                        "id": mentioned_id,
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "stored mentioned content",
                        "metadata_json": old_mentioned,
                        "is_generated_context": True,
                        "context_event": "mentioned_statements",
                    },
                    {
                        "id": unrelated_id,
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "stored unrelated content",
                        "metadata_json": unrelated,
                        "is_generated_context": True,
                        "context_event": "active_selections",
                    },
                ],
            )

        command.upgrade(config, "0041_chat_context_snapshot_shapes")

        with engine.connect() as connection:
            thread_metadata = connection.scalar(
                select(threads.c.metadata_json).where(threads.c.id == thread_id)
            )
            rows = {
                row.id: (row.metadata_json, row.content)
                for row in connection.execute(
                    select(
                        messages.c.id,
                        messages.c.metadata_json,
                        messages.c.content,
                    ).where(
                        messages.c.id.in_(
                            [added_id, changed_id, mentioned_id, unrelated_id]
                        )
                    )
                )
            }

    assert thread_metadata == {
        "context_baseline": {
            "schemaVersion": 3,
            "projectDocumentSnapshots": old_baseline["projectDocumentSnapshots"],
            "initialCurrentPdf": old_baseline["initialCurrentPdf"],
        },
        "retained": {"value": True},
    }
    assert rows[added_id] == (
        {
            "project_document_events": [
                {
                    "snapshot": _snapshot(document_id, "Paper.pdf"),
                    "model_status": "no_ocr_markdown",
                },
                {
                    "snapshot": _snapshot(second_document_id, "Appendix.pdf"),
                    "model_status": "fully_indexed",
                },
            ]
        },
        "stored added content",
    )
    assert rows[changed_id] == (
        {
            "project_document_events": [
                {
                    "snapshot": _snapshot(document_id, "Paper.pdf"),
                    "model_status": "fully_indexed",
                }
            ]
        },
        "stored changed content",
    )
    assert rows[mentioned_id] == (
        {
            "document_id": document_id,
            "document_title": "Paper.pdf",
            "mentioned_statements": [
                {
                    key: value
                    for key, value in statement.items()
                    if key not in {"document_id", "document_title"}
                }
                for statement in old_mentioned["mentioned_statements"]
            ],
        },
        "stored mentioned content",
    )
    assert rows[unrelated_id] == (unrelated, "stored unrelated content")


def test_chat_context_snapshot_shape_migration_rolls_back_non_liftable_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-context-snapshot-shapes-rollback.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0040_drop_document_chunk_run_provenance")
        project_id = uuid4()
        thread_id = uuid4()
        message_id = uuid4()
        first_document_id = str(uuid4())
        second_document_id = str(uuid4())
        projects, threads, messages = _tables()
        original_thread_metadata = {
            "context_baseline": _baseline_v2(first_document_id),
            "retained": True,
        }
        invalid_metadata = {
            "mentioned_statements": [
                _old_statement(
                    first_document_id,
                    statement_index=1,
                    name="Theorem 1",
                ),
                _old_statement(
                    second_document_id,
                    statement_index=2,
                    name="Theorem 2",
                ),
            ]
        }
        with engine.begin() as connection:
            connection.execute(projects.insert().values(id=project_id, name="Project"))
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Thread",
                    metadata_json=original_thread_metadata,
                )
            )
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="context",
                    content="invalid mixed-document mention",
                    metadata_json=invalid_metadata,
                    is_generated_context=True,
                    context_event="mentioned_statements",
                )
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "0041_chat_context_snapshot_shapes")

        message = str(exc_info.value)
        assert str(message_id) in message
        assert "mentioned_statements" in message
        assert "do not share one document" in message
        with engine.connect() as connection:
            stored_metadata = connection.scalar(
                select(messages.c.metadata_json).where(messages.c.id == message_id)
            )
            stored_thread_metadata = connection.scalar(
                select(threads.c.metadata_json).where(threads.c.id == thread_id)
            )
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored_metadata == invalid_metadata
    assert stored_thread_metadata == original_thread_metadata
    assert revision == "0040_drop_document_chunk_run_provenance"
