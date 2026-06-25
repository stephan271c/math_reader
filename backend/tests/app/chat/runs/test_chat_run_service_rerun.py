from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
from app.chat.context.generated_records import GeneratedContextInvariantError
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatRerunError,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.message_metadata import (
    ChatSelectionMetadataInvalidError,
    ReplaySelectionKind,
    ReplaySelectionState,
    payload_selection_or_message_selection,
)
from app.chat.runs.service import ChatRunService
from app.chat.schemas import ChatRerunRequest, ChatRunRequest
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements


from tests.app.factories import AppTestFactory
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _service_request,
)


@pytest.mark.parametrize(
    "pages",
    [
        [{"page_index": 0, "rects": []}],
        [{"page_index": "0", "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        [{"page_index": 0.0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        [{"page_index": True, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        [{"page_index": 0, "rects": [{"x0": "1", "y0": 2, "x1": 3, "y1": 4}]}],
    ],
)
def test_chat_rerun_request_rejects_explicit_invalid_active_selection(
    pages: list[dict[str, object]],
) -> None:
    with pytest.raises(ValidationError):
        ChatRerunRequest(
            selection={
                "document_id": str(uuid4()),
                "text": "selected text",
                "pages": pages,
            }
        )


def test_rerun_selection_state_contract_makes_selection_intent_explicit() -> None:
    selection = {
        "document_id": "doc-1",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": []}],
    }
    human_message = ChatMessage(
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="question",
        metadata_json={"selection": selection},
    )

    assert (
        payload_selection_or_message_selection(
            selection_state=ReplaySelectionState.omitted(),
            human_message=human_message,
        )
        == selection
    )
    assert (
        payload_selection_or_message_selection(
            selection_state=ReplaySelectionState.explicit_null(),
            human_message=human_message,
        )
        is None
    )
    assert (
        payload_selection_or_message_selection(
            selection_state=ReplaySelectionState.explicit_selection(selection),
            human_message=human_message,
        )
        == selection
    )

    with pytest.raises(ValueError, match="omitted selection state cannot carry"):
        ReplaySelectionState(
            kind=ReplaySelectionKind.OMITTED,
            selection=selection,
        )
    with pytest.raises(ValueError, match="explicit_null selection state cannot carry"):
        ReplaySelectionState(
            kind=ReplaySelectionKind.EXPLICIT_NULL,
            selection=selection,
        )
    with pytest.raises(ValueError, match="requires a selection"):
        ReplaySelectionState(kind=ReplaySelectionKind.EXPLICIT_SELECTION)
    with pytest.raises(ValueError, match="unknown replay selection state"):
        ReplaySelectionState(kind="bogus")  # type: ignore[arg-type]


async def test_prepare_rerun_with_omitted_pdf_fields_uses_persisted_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        prepared_first = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )
    async with session_factory() as session:
        assistant = await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=prepared_first.turn_id,
        )
        assistant_id = UUID(str(assistant.id))
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(document_id)
    assert prepared.context["currentPdfPage"] is None


async def test_prepare_rerun_preserves_original_mentioned_statement_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="Later document",
    )

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        for document_id, line in (
            (first_document_id, 10),
            (second_document_id, 50),
        ):
            await repository.replace_for_document(
                document_id=document_id,
                app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                    {
                        "statements": [
                            {
                                "index": 0,
                                "type": "Lemma",
                                "author_label": "4.5",
                                "statement": "Lemma 4.5.",
                                "markdown_start_line": line,
                                "markdown_end_line": line + 1,
                            },
                        ]
                    }
                ),
                ocr_markdown="line 1\nline 2\nline 3\nline 4\n",
            )
        await session.commit()

    async with session_factory() as session:
        prepared_first = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain Lemma 4.5.",
                currentPdfName="OCR document",
                currentPdfDocumentId=str(first_document_id),
            ),
        )
    async with session_factory() as session:
        repository = ChatRepository(session)
        assistant = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=prepared_first.turn_id,
        )
        assistant_id = UUID(str(assistant.id))
        thread = await repository.get_thread(thread_id)
        assert thread is not None
        metadata = (
            thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
        )
        thread.metadata_json = {
            **metadata,
            "current_pdf_state": {
                "name": "Later document",
                "document_id": str(second_document_id),
                "page": None,
            },
        }
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    mention_drafts = [
        draft
        for draft in prepared.replacement_plan.generated_context_drafts
        if draft.event == "mentioned_statements"
    ]
    assert len(mention_drafts) == 1
    assert f'document_id="{first_document_id}"' in mention_drafts[0].content
    assert f'document_id="{second_document_id}"' not in mention_drafts[0].content
    assert "markdown_lines: 10-11" in mention_drafts[0].content
    assert "markdown_lines: 50-51" not in mention_drafts[0].content
    assert mention_drafts[0].metadata_json["mentioned_statements"][0] == {
        "document_id": str(first_document_id),
        "document_title": "OCR document",
        "statement_index": 0,
        "name": "Lemma 4.5",
        "reference_names": [],
        "used_by_names": [],
        "markdown_start_line": 10,
        "markdown_end_line": 11,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }


async def test_prepare_rerun_preserves_absent_mentioned_statement_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="Later current document",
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
                            "statement": "Lemma 4.5.",
                            "markdown_start_line": 50,
                            "markdown_end_line": 51,
                        },
                    ]
                }
            ),
            ocr_markdown="OCR text for Later current document",
        )
        await session.commit()

    async with session_factory() as session:
        prepared_first = await ChatRunService(
            session, _service_request()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain Lemma 4.5.",
                currentPdfName="OCR document",
                currentPdfDocumentId=str(first_document_id),
            ),
        )
    async with session_factory() as session:
        repository = ChatRepository(session)
        assistant = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=prepared_first.turn_id,
        )
        assistant_id = UUID(str(assistant.id))
        thread = await repository.get_thread(thread_id)
        assert thread is not None
        metadata = (
            thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
        )
        thread.metadata_json = {
            **metadata,
            "current_pdf_state": {
                "name": "Later current document",
                "document_id": str(second_document_id),
                "page": None,
            },
        }
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    assert all(
        draft.event != "mentioned_statements"
        for draft in prepared.replacement_plan.generated_context_drafts
    )
    assert all(
        '<mentioned_statements document_id="' not in message.content
        for message in prepared.agent_input["messages"]
        if isinstance(message, SystemMessage)
    )


async def test_prepare_rerun_rejects_non_latest_assistant_response(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    message_ids = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "second question"),
            (ChatMessageRole.ai, "second answer"),
        ],
    )

    async with session_factory() as session:
        with pytest.raises(InvalidChatRerunError) as exc_info:
            await ChatRunService(
                session, _service_request()
            ).prepare_rerun_for_streaming(
                thread_id=thread_id,
                assistant_message_id=message_ids[1],
                payload=ChatRerunRequest(),
            )

    assert exc_info.value.status_code == 409
    assert "latest assistant" in exc_info.value.detail


async def test_prepare_rerun_plans_assistant_replacement_and_uses_checkpoint_replay(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="cp-rerun-before-human"
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(checkpoint_history),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.human_message_id == human_id
    assert prepared.turn_id is not None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "You are an expert assistant" in prepared.agent_input["messages"][0].content
    assert isinstance(prepared.agent_input["messages"][1], HumanMessage)
    assert prepared.agent_input["messages"][1].content == "question"
    assert prepared.checkpoint_id == "cp-rerun-before-human"
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.expected_tail_message_ids == (assistant_id,)
    assert prepared.replacement_plan.human_message_id == human_id
    assert prepared.replacement_plan.turn_id == prepared.turn_id
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.update_human_message is None
    assert prepared.replacement_plan.generated_context_drafts == ()
    assert checkpoint_history.before_turn_calls == [(thread_id, prepared.turn_id)]

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "question"),
        (assistant_id, ChatMessageRole.ai, "answer"),
    ]


async def test_prepare_rerun_does_not_commit_when_prepared_run_construction_fails(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    _human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory()
    commit_events: list[str] = []

    async def record_commit(self: AsyncSession) -> None:
        del self
        commit_events.append("commit")

    def fail_for_rerun(**kwargs: object) -> None:
        del kwargs
        raise RuntimeError("rerun replacement plan failed")

    monkeypatch.setattr(AsyncSession, "commit", record_commit)
    monkeypatch.setattr(
        chat_run_service_module.ChatReplacementPlan,
        "for_rerun",
        fail_for_rerun,
    )

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="rerun replacement plan failed"):
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_rerun_for_streaming(
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(),
            )

    assert checkpoint_history.before_turn_calls
    assert commit_events == []


async def test_prepare_rerun_replays_projected_project_document_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question with document context"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    document_id = str(uuid4())

    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<project_document_added>doc</project_document_added>",
                metadata_json={
                    "project_document_events": [
                        {
                            "item": {
                                "id": document_id,
                                "title": "Added.pdf",
                                "status": "uploaded",
                                "is_current": False,
                            },
                            "snapshot": {
                                "id": document_id,
                                "title": "Added.pdf",
                                "status": "uploaded",
                                "checksum_sha256": None,
                                "source_pdf_sha256": None,
                                "ocr_markdown_sha256": "ocr",
                                "ocr_blocks_sha256": "blocks",
                            },
                        }
                    ],
                },
                is_generated_context=True,
                context_event="project_document_added",
                context_human_message_id=human_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "project_document_added"
    )
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<project_document_added>" in prepared.agent_input["messages"][0].content
    assert document_id in prepared.agent_input["messages"][0].content
    assert (
        'status="ocr_markdown_no_rag_chunks"'
        in prepared.agent_input["messages"][0].content
    )


async def test_prepare_rerun_replays_aggregated_project_document_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question with document context"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    document_ids = [str(uuid4()), str(uuid4())]

    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<project_document_added>docs</project_document_added>",
                metadata_json={
                    "project_document_events": [
                        {
                            "item": {
                                "id": document_ids[0],
                                "title": "First.pdf",
                                "status": "uploaded",
                                "is_current": False,
                            },
                            "snapshot": {
                                "id": document_ids[0],
                                "title": "First.pdf",
                                "status": "uploaded",
                                "checksum_sha256": None,
                                "source_pdf_sha256": None,
                                "ocr_markdown_sha256": "first-ocr",
                                "ocr_blocks_sha256": "first-blocks",
                            },
                        },
                        {
                            "item": {
                                "id": document_ids[1],
                                "title": "Second.pdf",
                                "status": "uploaded",
                                "is_current": False,
                            },
                            "snapshot": {
                                "id": document_ids[1],
                                "title": "Second.pdf",
                                "status": "uploaded",
                                "checksum_sha256": None,
                                "source_pdf_sha256": None,
                                "ocr_markdown_sha256": "second-ocr",
                                "ocr_blocks_sha256": "second-blocks",
                            },
                        },
                    ],
                },
                is_generated_context=True,
                context_event="project_document_added",
                context_human_message_id=human_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    draft = prepared.replacement_plan.generated_context_drafts[0]
    assert draft.event == "project_document_added"
    assert [
        event["item"]["id"] for event in draft.metadata_json["project_document_events"]
    ] == document_ids
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert context_message.content.count("<project_document_added>") == 1
    assert all(document_id in context_message.content for document_id in document_ids)


async def test_prepare_rerun_rejects_missing_checkpoint_history(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_rerun_for_streaming(
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(),
            )

    assert exc_info.value.status_code == 409
    assert "checkpoint history" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "question"),
        (assistant_id, ChatMessageRole.ai, "answer"),
    ]


async def test_prepare_rerun_rejects_legacy_message_without_turn_id(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    _, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "legacy question"),
            (ChatMessageRole.ai, "legacy answer"),
        ],
        with_turn_ids=False,
    )
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        with pytest.raises(ChatTurnReplayUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_rerun_for_streaming(
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(),
            )

    assert exc_info.value.status_code == 409
    assert "before turn tracking" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls == []


async def test_prepare_rerun_selection_context_preserves_omitted_and_clears_explicit_none(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    selection = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    expected_selection = {
        "document_id": selection["document_id"],
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
    }

    _, preserved_thread_id = await app_factory.create_thread()
    preserved_human_id, preserved_assistant_id = await app_factory.seed_messages(
        preserved_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    preserved_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        preserved = await ChatRunService(
            session,
            _service_request(preserved_history),
        ).prepare_rerun_for_streaming(
            thread_id=preserved_thread_id,
            assistant_message_id=preserved_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert preserved.context["selection"] == expected_selection
    assert preserved.replacement_plan is not None
    assert len(preserved.replacement_plan.generated_context_drafts) == 1
    assert (
        preserved.replacement_plan.generated_context_drafts[0].event
        == "active_selection"
    )
    assert len(preserved.agent_input["messages"]) == 2
    assert isinstance(preserved.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" in preserved.agent_input["messages"][0].content

    _, cleared_thread_id = await app_factory.create_thread()
    cleared_human_id, cleared_assistant_id = await app_factory.seed_messages(
        cleared_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    cleared_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        cleared = await ChatRunService(
            session,
            _service_request(cleared_history),
        ).prepare_rerun_for_streaming(
            thread_id=cleared_thread_id,
            assistant_message_id=cleared_assistant_id,
            payload=ChatRerunRequest(selection=None),
        )

    assert cleared.context["selection"] is None
    assert cleared.replacement_plan is not None
    assert cleared.replacement_plan.generated_context_drafts == ()
    assert len(cleared.agent_input["messages"]) == 2
    assert isinstance(cleared.agent_input["messages"][0], SystemMessage)
    assert isinstance(cleared.agent_input["messages"][1], HumanMessage)

    malformed_metadata = {
        "selection": {
            **selection,
            "selection_expansion": {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [False],
            },
        }
    }

    _, malformed_cleared_thread_id = await app_factory.create_thread()
    (
        _malformed_cleared_human_id,
        malformed_cleared_assistant_id,
    ) = await app_factory.seed_messages(
        malformed_cleared_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: malformed_metadata},
    )
    malformed_cleared_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        malformed_cleared = await ChatRunService(
            session,
            _service_request(malformed_cleared_history),
        ).prepare_rerun_for_streaming(
            thread_id=malformed_cleared_thread_id,
            assistant_message_id=malformed_cleared_assistant_id,
            payload=ChatRerunRequest(selection=None),
        )

    assert malformed_cleared.context["selection"] is None
    assert malformed_cleared.replacement_plan is not None
    assert malformed_cleared.replacement_plan.generated_context_drafts == ()
    assert isinstance(malformed_cleared.agent_input["messages"][0], SystemMessage)
    assert (
        "<active_selection>" not in malformed_cleared.agent_input["messages"][0].content
    )

    _, malformed_omitted_thread_id = await app_factory.create_thread()
    (
        _malformed_omitted_human_id,
        malformed_omitted_assistant_id,
    ) = await app_factory.seed_messages(
        malformed_omitted_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: malformed_metadata},
    )
    malformed_omitted_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        with pytest.raises(ChatSelectionMetadataInvalidError):
            await ChatRunService(
                session,
                _service_request(malformed_omitted_history),
            ).prepare_rerun_for_streaming(
                thread_id=malformed_omitted_thread_id,
                assistant_message_id=malformed_omitted_assistant_id,
                payload=ChatRerunRequest(),
            )

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(
            malformed_omitted_thread_id
        )
    assert messages[0].metadata_json == malformed_metadata
    assert [(message.role, message.content) for message in messages] == [
        (ChatMessageRole.human, "question"),
        (ChatMessageRole.ai, "answer"),
    ]


async def test_prepare_rerun_rejects_malformed_persisted_reading_position_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<reading_position>bad</reading_position>",
                metadata_json={
                    "reading_position": {
                        "current_pdf_name": "paper.pdf",
                        "document_id": "doc-1",
                    },
                    "current_pdf_page": {"document_id": "doc-1", "page_index": True},
                },
                is_generated_context=True,
                context_event="reading_position",
                context_human_message_id=human_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            GeneratedContextInvariantError,
            match="metadata is malformed",
        ):
            await ChatRunService(
                session,
                _service_request(_FakeCheckpointHistory()),
            ).prepare_rerun_for_streaming(
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(),
            )


async def test_prepare_rerun_omitted_selection_replays_legacy_empty_rects(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    legacy_selection = {
        "document_id": str(uuid4()),
        "text": "legacy selected text",
        "pages": [{"page_index": 0, "rects": []}],
    }
    _, thread_id = await app_factory.create_thread()
    _human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selection": legacy_selection}},
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.context["selection"] == legacy_selection
    assert prepared.replacement_plan is not None
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "active_selection"
    )
