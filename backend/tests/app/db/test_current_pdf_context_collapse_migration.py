from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import select, text

from tests.app.db.migration_test_support import (
    load_migration_module,
    migration_database,
)


def _legacy_tables() -> tuple[
    sa.TableClause,
    sa.TableClause,
    sa.TableClause,
]:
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


def test_current_pdf_context_collapse_migration_rewrites_canonical_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "current-pdf-collapse.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0038_index_submitted_selection_chat_anchors")
        project_id = uuid4()
        thread_id = uuid4()
        message_id = uuid4()
        document_id = str(uuid4())
        projects, threads, messages = _legacy_tables()
        old_page = {
            "document_id": document_id,
            "page_index": 1,
            "page_number": 2,
            "markdown_start_line": 11,
            "markdown_end_line": 18,
            "mapping_method": "alignment",
            "confidence": "high",
        }
        with engine.begin() as connection:
            connection.execute(projects.insert().values(id=project_id, name="Project"))
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Thread",
                    metadata_json={
                        "context_baseline": {
                            "schemaVersion": 1,
                            "projectDocuments": {
                                "total_count": 0,
                                "rendered_count": 0,
                                "truncated": False,
                                "items": [],
                            },
                            "projectDocumentSnapshots": [],
                            "initialCurrentPdfName": "Paper.pdf",
                            "initialCurrentPdfDocumentId": document_id,
                            "initialCurrentPdfPage": old_page,
                        },
                        "current_pdf_state": {
                            "name": "Paper.pdf",
                            "document_id": document_id,
                            "page": old_page,
                        },
                        "retained": True,
                    },
                )
            )
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="context",
                    content="Reading position",
                    metadata_json={
                        "reading_position": {
                            "current_pdf_name": "Paper.pdf",
                            "document_id": document_id,
                        },
                        "current_pdf_page": old_page,
                    },
                    is_generated_context=True,
                    context_event="reading_position",
                )
            )

        command.upgrade(config, "0041_chat_context_snapshot_shapes")

        with engine.connect() as connection:
            thread_metadata = connection.scalar(
                select(threads.c.metadata_json).where(threads.c.id == thread_id)
            )
            message_metadata = connection.scalar(
                select(messages.c.metadata_json).where(messages.c.id == message_id)
            )

    current_pdf = {
        "name": "Paper.pdf",
        "document_id": document_id,
        "page": {
            "page_index": 1,
            "markdown_window": {
                "start_line": 11,
                "end_line": 18,
                "confidence": "high",
            },
        },
    }
    assert thread_metadata == {
        "context_baseline": {
            "schemaVersion": 3,
            "projectDocumentSnapshots": [],
            "initialCurrentPdf": current_pdf,
        },
        "retained": True,
    }
    assert message_metadata == {"current_pdf": current_pdf}


def test_current_pdf_context_collapse_migration_rewrites_historical_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "historical-current-pdf-collapse.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0038_index_submitted_selection_chat_anchors")
        project_id = uuid4()
        thread_id = uuid4()
        document_id = str(uuid4())
        projects, threads, _ = _legacy_tables()
        with engine.begin() as connection:
            connection.execute(projects.insert().values(id=project_id, name="Project"))
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Historical thread",
                    metadata_json={
                        "context_baseline": {
                            "projectDocuments": {
                                "total_count": 0,
                                "rendered_count": 0,
                                "truncated": False,
                                "items": [],
                            },
                            "projectDocumentSnapshots": [],
                            "initialCurrentPdfName": "Paper.pdf",
                            "initialCurrentPdfDocumentId": document_id,
                            "initialCurrentPdfPage": {
                                "document_id": document_id,
                                "page_index": 4,
                                "page_number": 5,
                                "markdown_start_line": 21,
                                "markdown_end_line": 30,
                                "mapping_method": "selection_alignment",
                                "confidence": "high",
                            },
                        }
                    },
                )
            )

        command.upgrade(config, "0041_chat_context_snapshot_shapes")

        with engine.connect() as connection:
            thread_metadata = connection.scalar(
                select(threads.c.metadata_json).where(threads.c.id == thread_id)
            )

    assert thread_metadata == {
        "context_baseline": {
            "schemaVersion": 3,
            "projectDocumentSnapshots": [],
            "initialCurrentPdf": {
                "name": "Paper.pdf",
                "document_id": document_id,
                "page": {
                    "page_index": 4,
                    "markdown_window": {
                        "start_line": 21,
                        "end_line": 30,
                        "confidence": "high",
                    },
                },
            },
        }
    }


@pytest.mark.parametrize(
    "optional_mapping",
    [
        {},
        {"markdown_start_line": None},
        {"markdown_end_line": None, "mapping_method": None},
        {
            "markdown_start_line": None,
            "markdown_end_line": None,
            "mapping_method": None,
            "confidence": None,
        },
    ],
)
def test_current_pdf_context_collapse_migration_accepts_null_optional_subsets(
    optional_mapping: dict[str, object],
) -> None:
    migration = load_migration_module("0039_collapse_current_pdf_context.py")
    document_id = str(uuid4())

    assert migration._new_page(
        {
            "document_id": document_id,
            "page_index": 2,
            "page_number": 3,
            **optional_mapping,
        },
        document_id,
    ) == {"page_index": 2, "markdown_window": None}


@pytest.mark.parametrize(
    "partial_mapping",
    [
        {"markdown_start_line": 4},
        {"markdown_end_line": 7},
        {"mapping_method": "alignment"},
        {"confidence": "high"},
        {"markdown_start_line": None, "confidence": "unavailable"},
    ],
)
def test_current_pdf_context_collapse_migration_rejects_non_null_partial_mappings(
    partial_mapping: dict[str, object],
) -> None:
    migration = load_migration_module("0039_collapse_current_pdf_context.py")
    document_id = str(uuid4())

    with pytest.raises(
        RuntimeError,
        match="stored current PDF markdown window is partial or invalid",
    ):
        migration._new_page(
            {
                "document_id": document_id,
                "page_index": 2,
                "page_number": 3,
                **partial_mapping,
            },
            document_id,
        )


def test_current_pdf_context_collapse_migration_rolls_back_object_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "current-pdf-collapse-rollback.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0038_index_submitted_selection_chat_anchors")
        project_id = uuid4()
        thread_id = uuid4()
        message_id = uuid4()
        document_id = str(uuid4())
        projects, threads, messages = _legacy_tables()
        original_thread_metadata = {
            "context_baseline": {
                "schemaVersion": 1,
                "projectDocuments": {
                    "total_count": 0,
                    "rendered_count": 0,
                    "truncated": False,
                    "items": [],
                },
                "projectDocumentSnapshots": [],
                "initialCurrentPdfName": "Paper.pdf",
                "initialCurrentPdfDocumentId": document_id,
                "initialCurrentPdfPage": None,
            },
            "current_pdf_state": {
                "name": "Paper.pdf",
                "document_id": document_id,
                "page": None,
            },
            "retained": True,
        }
        invalid_message_metadata = {
            "reading_position": {},
            "current_pdf_page": None,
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
                    content="Invalid reading position",
                    metadata_json=invalid_message_metadata,
                    is_generated_context=True,
                    context_event="reading_position",
                )
            )

        with pytest.raises(
            RuntimeError,
            match="stored reading position does not have the exact canonical keys",
        ):
            command.upgrade(config, "0039_collapse_current_pdf_context")

        with engine.connect() as connection:
            thread_metadata = connection.scalar(
                select(threads.c.metadata_json).where(threads.c.id == thread_id)
            )
            message_metadata = connection.scalar(
                select(messages.c.metadata_json).where(messages.c.id == message_id)
            )
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert thread_metadata == original_thread_metadata
    assert message_metadata == invalid_message_metadata
    assert revision == "0038_index_submitted_selection_chat_anchors"
