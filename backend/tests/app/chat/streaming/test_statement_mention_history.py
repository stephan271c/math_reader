from __future__ import annotations

from copy import deepcopy

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.history_metadata_projection as history_projection_module
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from tests.app.factories import AppTestFactory


async def test_legacy_history_resolves_once_per_document_without_sql_repair(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_ids = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "😀 Theorem 4.5"),
            (ChatMessageRole.human, "second question"),
            (ChatMessageRole.ai, "Again, Theorem 4.5"),
            (ChatMessageRole.human, "third question"),
            (ChatMessageRole.ai, "Persisted empty result"),
        ],
    )
    first_assistant_id = message_ids[1]
    second_assistant_id = message_ids[3]
    explicit_empty_id = message_ids[5]

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 4,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "system_number": "5",
                            "statement": "Theorem 4.5.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 4.5.\n",
        )
        repository = ChatRepository(session)
        first = await repository.get_message(thread_id, first_assistant_id)
        second = await repository.get_message(thread_id, second_assistant_id)
        explicit_empty = await repository.get_message(thread_id, explicit_empty_id)
        assert first is not None and second is not None and explicit_empty is not None
        citation_context = {"current_pdf_document_id": str(document_id)}
        first.metadata_json = {
            "message_schema_version": 2,
            "ui_parts": [{"type": "step-start"}],
            "citation_context": citation_context,
        }
        second.metadata_json = {
            "message_schema_version": 2,
            "ui_parts": [
                {
                    "type": "text",
                    "text": "Again, Theorem 4.5",
                    "state": "done",
                }
            ],
            "citation_context": citation_context,
        }
        explicit_empty.metadata_json = {
            "message_schema_version": 2,
            "ui_parts": [
                {
                    "type": "text",
                    "text": "Persisted empty result",
                    "state": "done",
                },
                {
                    "type": "data-statement-mention-annotations",
                    "data": {"occurrences": []},
                },
            ],
            "citation_context": citation_context,
        }
        await session.commit()
        stored_before = {
            message.id: deepcopy(message.metadata_json)
            for message in (first, second, explicit_empty)
        }

    original_load = StatementIndexRepository.list_document_statement_records
    original_build_registry = (
        history_projection_module.statement_name_registry_from_document_records
    )
    loaded_document_ids = []
    registry_build_count = 0

    async def counted_load(self, *, document_id):
        loaded_document_ids.append(document_id)
        return await original_load(self, document_id=document_id)

    def counted_build_registry(records):
        nonlocal registry_build_count
        registry_build_count += 1
        return original_build_registry(records)

    monkeypatch.setattr(
        StatementIndexRepository,
        "list_document_statement_records",
        counted_load,
    )
    monkeypatch.setattr(
        history_projection_module,
        "statement_name_registry_from_document_records",
        counted_build_registry,
    )

    response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")

    assert response.status_code == 200
    assert loaded_document_ids == [document_id]
    assert registry_build_count == 1
    messages = {message["id"]: message for message in response.json()}
    first_parts = messages[str(first_assistant_id)]["metadata_json"]["ui_parts"]
    assert [part["type"] for part in first_parts] == [
        "step-start",
        "text",
        "data-statement-mention-annotations",
    ]
    assert first_parts[1] == {
        "type": "text",
        "text": "😀 Theorem 4.5",
        "state": "done",
    }
    occurrence = first_parts[2]["data"]["occurrences"][0]
    assert {key: value for key, value in occurrence.items() if key != "resolution"} == {
        "text_part_index": 1,
        "start_utf16": 3,
        "end_utf16": 14,
        "overlap_group": None,
        "statement_index": 4,
        "statement_name": "Theorem 4.5",
    }
    assert occurrence["resolution"]["method"] == "exact"

    second_parts = messages[str(second_assistant_id)]["metadata_json"]["ui_parts"]
    assert second_parts[-1]["data"]["occurrences"][0]["text_part_index"] == 0
    explicit_parts = messages[str(explicit_empty_id)]["metadata_json"]["ui_parts"]
    assert explicit_parts[-1] == {
        "type": "data-statement-mention-annotations",
        "data": {"occurrences": []},
    }

    async with session_factory() as session:
        repository = ChatRepository(session)
        stored_after = {}
        for message_id in (
            first_assistant_id,
            second_assistant_id,
            explicit_empty_id,
        ):
            message = await repository.get_message(thread_id, message_id)
            assert message is not None
            stored_after[message_id] = deepcopy(message.metadata_json)
    assert stored_after == stored_before
