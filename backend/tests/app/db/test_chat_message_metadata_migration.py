from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import select, text

from app.chat.enums import ChatMessageRole
from app.chat.context.assistant_metadata import (
    assistant_metadata_from_storage,
    assistant_metadata_to_storage,
)
from app.chat.public_metadata import project_public_chat_message_metadata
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
        ),
        sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("role", sa.String()),
            sa.column("content", sa.Text()),
            sa.column("metadata_json", sa.JSON()),
            sa.column("is_generated_context", sa.Boolean()),
        ),
    )


def _current_messages_table() -> sa.TableClause:
    return sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("role", sa.String()),
        sa.column("content", sa.Text()),
        sa.column("metadata_json", sa.JSON()),
    )


def _selection() -> dict[str, object]:
    return {
        "document_id": str(uuid4()),
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 4,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
        "text": "Selected theorem",
    }


def _statement_search_output() -> dict[str, object]:
    location = {
        "start_line": 10,
        "end_line": 12,
        "start_offset": None,
        "end_offset": None,
    }
    return {
        "document_id": "doc-1",
        "document_title": "Notes",
        "name": "Theorem 1",
        "statement": "Exact visible statement",
        "proof": "Exact visible proof",
        "markdown_location": location,
        "proof_markdown_location": location,
        "equations": ["x = y"],
        "references": ["Lemma 2"],
        "used_by": ["Corollary 3"],
    }


def _historical_retrieval_output() -> dict[str, object]:
    location = {
        "start_line": 20,
        "end_line": 22,
        "start_offset": None,
        "end_offset": None,
    }
    return {
        "document_id": "doc-1",
        "document_title": "Notes",
        "document_ref": "D1",
        "chunk_id": "chunk-1",
        "source_ref": "chunk-1",
        "citation_id": "doc-1:chunk:chunk-1",
        "score": 0.9,
        "text": "Historical retrieval",
        "markdown_location": location,
        "statements": [
            {
                "name": "Theorem 1",
                "proof": None,
                "statement": "Historical full statement",
                "author_label": "1",
                "system_number": "1",
                "used_by_names": ["Corollary 2"],
                "statement_type": "Theorem",
                "reference_names": ["Lemma 0"],
                "markdown_location": {"start_line": 20, "end_line": 22},
                "proof_markdown_location": location,
            }
        ],
    }


def _insert_project_thread(
    connection: sa.Connection,
    projects: sa.TableClause,
    threads: sa.TableClause,
) -> tuple[object, object]:
    project_id = uuid4()
    thread_id = uuid4()
    connection.execute(projects.insert().values(id=project_id, name="Project"))
    connection.execute(
        threads.insert().values(
            id=thread_id,
            project_id=project_id,
            title="Historical chat",
        )
    )
    return project_id, thread_id


def test_chat_message_metadata_migration_lifts_supported_visible_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-metadata.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0046_statement_location")
        projects, threads, messages = _tables()
        singular_human_id = uuid4()
        plural_human_id = uuid4()
        assistant_id = uuid4()
        current_id = uuid4()
        unrelated_id = uuid4()
        singular_selection = _selection()
        plural_selection = _selection()
        assistant_metadata = {
            "ui_parts": [{"type": "step-start"}],
            "citation_context": {"current_pdf_document_id": str(uuid4())},
            "private_assistant_data": {"retained": True},
        }
        current_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "step-start"}],
        }
        unrelated_metadata = {"private": "unchanged"}
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": singular_human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "singular",
                        "metadata_json": {
                            "selection": singular_selection,
                            "private_human_data": {"retained": True},
                        },
                        "is_generated_context": False,
                    },
                    {
                        "id": plural_human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "plural",
                        "metadata_json": {"selections": [plural_selection]},
                        "is_generated_context": False,
                    },
                    {
                        "id": assistant_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "assistant",
                        "metadata_json": assistant_metadata,
                        "is_generated_context": False,
                    },
                    {
                        "id": current_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "current",
                        "metadata_json": current_metadata,
                        "is_generated_context": False,
                    },
                    {
                        "id": unrelated_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "unrelated",
                        "metadata_json": unrelated_metadata,
                        "is_generated_context": False,
                    },
                ],
            )

        command.upgrade(config, "head")

        with engine.connect() as connection:
            rows = {
                row.id: (row.role, row.metadata_json)
                for row in connection.execute(
                    select(
                        messages.c.id,
                        messages.c.role,
                        messages.c.metadata_json,
                    ).where(
                        messages.c.id.in_(
                            [
                                singular_human_id,
                                plural_human_id,
                                assistant_id,
                                current_id,
                                unrelated_id,
                            ]
                        )
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert rows[singular_human_id][1] == {
        "selections": [singular_selection],
        "message_schema_version": 2,
        "private_human_data": {"retained": True},
    }
    assert rows[plural_human_id][1] == {
        "selections": [plural_selection],
        "message_schema_version": 2,
    }
    assert rows[assistant_id][1] == {
        **assistant_metadata,
        "message_schema_version": 2,
    }
    assert rows[current_id][1] == {**current_metadata, "message_schema_version": 2}
    assert rows[unrelated_id][1] == unrelated_metadata
    assert revision == "0062_generation_owned_ocr_alignment"

    for message_id in (singular_human_id, plural_human_id, assistant_id, current_id):
        role, metadata = rows[message_id]
        projected = project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole(role),
            metadata=metadata,
        )
        assert projected is not None
        projected.model_dump(mode="json", by_alias=True)


def test_revision_0047_rejects_explicit_null_optional_selection_member(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-metadata-null-selection.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0046_statement_location")
        projects, threads, messages = _tables()
        message_id = uuid4()
        metadata = {
            "selections": [{**_selection(), "document_title": None}],
        }
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="human",
                    content="unsupported",
                    metadata_json=metadata,
                    is_generated_context=False,
                )
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

        error = str(exc_info.value)
        assert str(message_id) in error
        assert "role human" in error
        assert "selections.0.document_title" in error
        assert "None" not in error
        assert "null" not in error
        with engine.connect() as connection:
            stored = connection.scalar(
                select(messages.c.metadata_json).where(messages.c.id == message_id)
            )
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored == metadata
    assert revision == "0046_statement_location"


def test_chat_message_metadata_migration_rejects_non_liftable_rows_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-metadata-rollback.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0046_statement_location")
        projects, threads, messages = _tables()
        valid_id = uuid4()
        invalid_id = uuid4()
        valid_metadata = {"citation_context": {"current_pdf_document_id": str(uuid4())}}
        invalid_metadata = {"ui_parts": []}
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": valid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "valid",
                        "metadata_json": valid_metadata,
                        "is_generated_context": False,
                    },
                    {
                        "id": invalid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "invalid",
                        "metadata_json": invalid_metadata,
                        "is_generated_context": False,
                    },
                ],
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

        assert str(invalid_id) in str(exc_info.value)
        assert "UI parts are empty" in str(exc_info.value)
        with engine.connect() as connection:
            stored = {
                row.id: row.metadata_json
                for row in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_([valid_id, invalid_id])
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored == {valid_id: valid_metadata, invalid_id: invalid_metadata}
    assert revision == "0046_statement_location"


def test_v2_cutover_preflights_all_candidates_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-v2-preflight.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        valid_id = uuid4()
        invalid_id = uuid4()
        valid_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "step-start"}],
            "private": {"nested": [1, {"retained": True}]},
        }
        invalid_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "step-start"}],
            "empty_response": 1,
        }
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": valid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "valid",
                        "metadata_json": valid_metadata,
                    },
                    {
                        "id": invalid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "invalid",
                        "metadata_json": invalid_metadata,
                    },
                ],
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

        assert str(invalid_id) in str(exc_info.value)
        with engine.connect() as connection:
            stored = {
                row.id: row.metadata_json
                for row in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_([valid_id, invalid_id])
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored == {valid_id: valid_metadata, invalid_id: invalid_metadata}
    assert revision == "0055_use_english_rag_fts"


def test_v2_cutover_rejects_unsupported_human_selection_atomically_with_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-v2-human-selection-preflight.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        valid_id = uuid4()
        invalid_id = uuid4()
        valid_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "step-start"}],
        }
        invalid_metadata = {
            "message_schema_version": 1,
            "selections": [{**_selection(), "document_title": None}],
        }
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": valid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "valid",
                        "metadata_json": valid_metadata,
                    },
                    {
                        "id": invalid_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "unsupported",
                        "metadata_json": invalid_metadata,
                    },
                ],
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

        error = str(exc_info.value)
        assert str(invalid_id) in error
        assert "role human" in error
        assert "selections.0.document_title" in error
        assert "None" not in error
        assert "null" not in error
        with engine.connect() as connection:
            stored = {
                row.id: row.metadata_json
                for row in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_([valid_id, invalid_id])
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored == {valid_id: valid_metadata, invalid_id: invalid_metadata}
    assert revision == "0055_use_english_rag_fts"


def test_v2_cutover_preserves_historical_statement_resolution_omission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-v2-statement-resolution.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        message_id = uuid4()
        output = _statement_search_output()
        retrieval_output = _historical_retrieval_output()
        metadata = {
            "message_schema_version": 1,
            "ui_parts": [
                {
                    "type": "tool-retrieve_project_context",
                    "toolCallId": "retrieve-legacy",
                    "state": "output-available",
                    "input": {"query": "Theorem 1"},
                    "output": [retrieval_output],
                    "title": "Retrieving context",
                },
                *[
                    {
                        "type": "tool-statement_search",
                        "toolCallId": f"statement-{index}",
                        "state": "output-available",
                        "input": {"query": f"Theorem {index}"},
                        "output": output,
                        "title": "Using statement search",
                    }
                    for index in range(2)
                ],
            ],
            "private_assistant_data": {"retained": True},
        }
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="ai",
                    content="historical",
                    metadata_json=metadata,
                )
            )

        command.upgrade(config, "head")

        with engine.connect() as connection:
            stored = connection.scalar(
                select(messages.c.metadata_json).where(messages.c.id == message_id)
            )

    expected = {**metadata, "message_schema_version": 2}
    assert stored == expected
    hydrated = assistant_metadata_from_storage(stored, message_id=message_id)
    assert assistant_metadata_to_storage(hydrated) == expected
    projected = project_public_chat_message_metadata(
        message_id=message_id,
        role=ChatMessageRole.ai,
        metadata=stored,
    )
    assert projected is not None
    public_dump = projected.model_dump(mode="json", by_alias=True)
    assert public_dump["ui_parts"][0]["output"][0]["statements"] == [
        {
            "name": "Theorem 1",
            "references": ["Lemma 0"],
            "used_by": ["Corollary 2"],
        }
    ]
    assert [part["output"] for part in public_dump["ui_parts"][1:]] == [
        output,
        output,
    ]
    assert "private_assistant_data" not in repr(public_dump)


def test_v2_cutover_normalizes_nested_human_selection_extras(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = {
        **_selection(),
        "selection_extra": "drop",
        "source_offsets": {"start": 1, "end": 4, "offset_extra": "drop"},
        "pages": [
            {
                "page_index": 4,
                "page_extra": "drop",
                "rects": [
                    {
                        "x0": 1,
                        "y0": 2.0,
                        "x1": 3,
                        "y1": 4.0,
                        "rect_extra": "drop",
                    }
                ],
            }
        ],
        "statements": [
            {
                "statement_index": 7,
                "name": "Theorem 7",
                "statement_extra": "drop",
                "labels": [
                    {
                        "kind": "author_label",
                        "type": "theorem",
                        "label": "7",
                        "label_extra": "drop",
                    }
                ],
                "markdown_location": {
                    "start_line": 10,
                    "end_line": 12,
                    "start_offset": None,
                    "end_offset": None,
                    "location_extra": "drop",
                },
            }
        ],
        "selection_expansion": {
            "original_offsets": {"start": 1, "end": 4, "range_extra": "drop"},
            "expanded_offsets": {"start": 0, "end": 9},
            "threshold": 0.5,
            "expanded_statement_indices": [7],
            "expanded_statement_names": ["Theorem 7"],
            "expansion_extra": "drop",
        },
    }
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-v2-selection-normalization.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        message_id = uuid4()
        metadata = {
            "message_schema_version": 1,
            "selections": [selection],
            "private_human_data": {"retained": True},
        }
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="human",
                    content="selection",
                    metadata_json=metadata,
                )
            )

        command.upgrade(config, "head")

        with engine.connect() as connection:
            stored = connection.scalar(
                select(messages.c.metadata_json).where(messages.c.id == message_id)
            )

    assert stored["private_human_data"] == {"retained": True}
    normalized = stored["selections"][0]
    assert normalized == {
        "document_id": selection["document_id"],
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 4,
                "rects": [{"x0": 1, "y0": 2.0, "x1": 3, "y1": 4.0}],
            }
        ],
        "text": "Selected theorem",
        "source_offsets": {"start": 1, "end": 4},
        "statements": [
            {
                "statement_index": 7,
                "name": "Theorem 7",
                "labels": [{"kind": "author_label", "type": "theorem", "label": "7"}],
                "markdown_location": {
                    "start_line": 10,
                    "end_line": 12,
                    "start_offset": None,
                    "end_offset": None,
                },
            }
        ],
        "selection_expansion": {
            "original_offsets": {"start": 1, "end": 4},
            "expanded_offsets": {"start": 0, "end": 9},
            "threshold": 0.5,
            "expanded_statement_indices": [7],
            "expanded_statement_names": ["Theorem 7"],
        },
    }


@pytest.mark.parametrize("part_type", ["text", "reasoning"])
def test_v2_cutover_rejects_version_two_only_assistant_parts_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    part_type: str,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        f"chat-message-v2-reject-{part_type}.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        valid_id = uuid4()
        invalid_id = uuid4()
        valid_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "step-start"}],
        }
        invalid_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": part_type, "text": "private", "state": "done"}],
        }
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": valid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "valid",
                        "metadata_json": valid_metadata,
                    },
                    {
                        "id": invalid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "invalid",
                        "metadata_json": invalid_metadata,
                    },
                ],
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

        error = str(exc_info.value)
        assert str(invalid_id) in error
        assert "role ai" in error
        assert "ui_parts[0].type" in error
        with engine.connect() as connection:
            stored = {
                row.id: row.metadata_json
                for row in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_([valid_id, invalid_id])
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored == {valid_id: valid_metadata, invalid_id: invalid_metadata}
    assert revision == "0055_use_english_rag_fts"


def test_v2_cutover_failure_does_not_expose_private_discriminator_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_type = "private-secret-discriminator"
    metadata = {
        "message_schema_version": 1,
        "ui_parts": [{"type": private_type, "private": "payload-secret"}],
    }
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-v2-private-error.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        message_id = uuid4()
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="ai",
                    content="invalid",
                    metadata_json=metadata,
                )
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

    error = str(exc_info.value)
    assert str(message_id) in error
    assert "role ai" in error
    assert "ui_parts.0" in error
    assert private_type not in error
    assert "payload-secret" not in error


def test_v2_cutover_leaves_non_candidates_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unchanged = {
        uuid4(): (
            "ai",
            None,
        ),
        uuid4(): (
            "ai",
            {
                "message_schema_version": 2,
                "ui_parts": [{"type": "text", "text": "current", "state": "done"}],
            },
        ),
        uuid4(): (
            "system",
            {
                "message_schema_version": 1,
                "ui_parts": [{"type": "text", "text": "non-visible", "state": "done"}],
            },
        ),
        uuid4(): (
            "ai",
            {"private": "unrelated"},
        ),
    }
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-v2-unchanged.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": message_id,
                        "thread_id": thread_id,
                        "role": role,
                        "content": "unchanged",
                        "metadata_json": metadata,
                    }
                    for message_id, (role, metadata) in unchanged.items()
                ],
            )

        command.upgrade(config, "head")

        with engine.connect() as connection:
            stored = {
                row.id: row.metadata_json
                for row in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_(list(unchanged))
                    )
                )
            }

    assert stored == {
        message_id: metadata for message_id, (_, metadata) in unchanged.items()
    }


def test_v2_cutover_rejects_malformed_known_statement_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = _statement_search_output()
    output["equations"] = "not-an-array"
    metadata = {
        "message_schema_version": 1,
        "ui_parts": [
            {
                "type": "tool-statement_search",
                "toolCallId": "statement-malformed",
                "state": "output-available",
                "input": {"query": "Theorem 1"},
                "output": output,
                "title": "Using statement search",
            }
        ],
    }
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-v2-malformed-statement.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        projects, threads, _ = _tables()
        messages = _current_messages_table()
        message_id = uuid4()
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="ai",
                    content="invalid",
                    metadata_json=metadata,
                )
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

        error = str(exc_info.value)
        assert str(message_id) in error
        assert "role ai" in error
        assert "equations" in error
        with engine.connect() as connection:
            stored = connection.scalar(
                select(messages.c.metadata_json).where(messages.c.id == message_id)
            )
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored == metadata
    assert revision == "0055_use_english_rag_fts"
