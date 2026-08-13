from __future__ import annotations

from langchain_core.messages import SystemMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.mentioned_statements_context import MentionedStatementsContext
from app.chat.context.turn_context_snapshot import TurnContextSnapshot
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.runs.service import ChatRunService
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_run_settings,
    chat_submit_command,
    checkpoint_history_dependency,
    workspace_command_fields,
)


async def test_prepare_new_run_injects_mentioned_statement_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.1",
                            "system_number": "1",
                            "statement": "Theorem 4.1.",
                        },
                        {
                            "index": 1,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "system_number": "2",
                            "statement": "Lemma 4.5.",
                            "proof": "Proof body should not be injected.",
                            "markdown_start_line": 120,
                            "markdown_end_line": 128,
                            "proof_markdown_start_line": 129,
                            "proof_markdown_end_line": 160,
                            "references": [0],
                        },
                    ]
                }
            ),
            ocr_markdown="line 1\nline 2\nline 3\nline 4\n",
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="How does Lemma 4.5 depend on Theorem 4.1?",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                ),
            ),
        )
        await session.commit()

    human_message_id = prepared.human_message_id
    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert f'document_id="{document_id}"' in context_message.content
    assert 'document_title="OCR document"' in context_message.content
    assert "Statements explicitly mentioned by the user:" in context_message.content
    assert "- Lemma 4.5" in context_message.content
    assert "- Theorem 4.1" in context_message.content
    assert context_message.content.index("- Lemma 4.5") < context_message.content.index(
        "- Theorem 4.1"
    )
    assert "markdown_lines: 120-128" in context_message.content
    assert "proof_markdown_lines: 129-160" in context_message.content
    assert "references: Theorem 4.1" in context_message.content
    assert "Proof body should not be injected" not in context_message.content

    async with session_factory() as session:
        turn_context = await session.scalar(
            select(ChatMessage.turn_context_json).where(
                ChatMessage.id == human_message_id
            )
        )
        stored_messages = list(
            (
                await session.scalars(
                    select(ChatMessage).where(ChatMessage.thread_id == thread_id)
                )
            ).all()
        )

    assert [message.role for message in stored_messages] == [ChatMessageRole.human]
    snapshot = TurnContextSnapshot.from_metadata(turn_context).mentioned_statements
    assert isinstance(snapshot, MentionedStatementsContext)
    snapshot_metadata = {
        "document_id": snapshot.document_id,
        "document_title": snapshot.document_title,
        "mentioned_statements": [
            statement.to_metadata() for statement in snapshot.mentioned_statements
        ],
    }
    assert snapshot_metadata == {
        "document_id": str(document_id),
        "document_title": "OCR document",
        "mentioned_statements": [
            {
                "statement_index": 1,
                "name": "Lemma 4.5",
                "reference_names": ["Theorem 4.1"],
                "used_by_names": [],
                "markdown_start_line": 120,
                "markdown_end_line": 128,
                "proof_markdown_start_line": 129,
                "proof_markdown_end_line": 160,
            },
            {
                "statement_index": 0,
                "name": "Theorem 4.1",
                "reference_names": [],
                "used_by_names": ["Lemma 4.5"],
                "markdown_start_line": None,
                "markdown_end_line": None,
                "proof_markdown_start_line": None,
                "proof_markdown_end_line": None,
            },
        ],
    }
    assert all(
        "document_id" not in statement and "document_title" not in statement
        for statement in snapshot_metadata["mentioned_statements"]
    )


async def test_prepare_new_run_injects_mentions_for_document_added_after_baseline(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Start on the first document.",
            ),
        )

    second_document_id = await app_factory.add_project_document(
        project_id,
        title="Post-baseline document",
    )
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=second_document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "system_number": "1",
                            "statement": "Lemma 4.5.",
                            "markdown_start_line": 20,
                            "markdown_end_line": 21,
                        },
                    ]
                }
            ),
            ocr_markdown="OCR text for Post-baseline document",
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Can you locate Lemma 4.5?",
                **workspace_command_fields(
                    open_document_ids=(second_document_id,),
                    active_document_id=second_document_id,
                ),
            ),
        )

    context_contents = [
        message.content
        for message in prepared.agent_input["messages"]
        if isinstance(message, SystemMessage)
    ]
    mentioned_context = next(
        content for content in context_contents if "<mentioned_statements" in content
    )
    assert f'document_id="{second_document_id}"' in mentioned_context
    assert "- Lemma 4.5" in mentioned_context
    assert "markdown_lines: 20-21" in mentioned_context
