from __future__ import annotations

import logging
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.agent.runtime_config import PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatSelectionContextInvalidError,
    ChatWorkspaceStateInvalidError,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.coordinator import SubmitRunCommand, ThreadRunCoordinator
from app.chat.runs.regeneration import IneligibleRegeneration
from app.chat.runs.replacement import apply_replacement_plan
from app.chat.runs.service import (
    CanonicalRunBase,
    CanonicalRunBaseKind,
    ChatRunService,
    PreparedChatRun,
)
from app.chat.schemas import (
    ChatRegenerateRequest,
    ChatRunRequest,
)
from app.documents.models import DocumentChatAnchor
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_edit_request,
    chat_run_request,
    checkpoint_history_dependency,
    empty_workspace_state_payload,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _fail_list_messages,
)
from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.chat_selection_helpers import admitted_chat_selection


def _valid_chat_selection() -> dict[str, object]:
    return {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }


def _selection_for(document_id: UUID, *, text_value: str) -> dict[str, object]:
    return {
        "document_id": str(document_id),
        "text": text_value,
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }


def test_prepared_chat_run_detaches_all_mutable_prompt_input() -> None:
    message = HumanMessage(content="Original", id="human-1")
    context = _pdf_chat_context(project_id=str(uuid4()))
    snapshot = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "text": "Selected",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
        }
    )
    context["selections"] = [snapshot]
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": [message]},
        context=context,
        canonical_base=CanonicalRunBase.initial(),
    )

    message.content = "Mutated"
    context["selections"].clear()
    context["contextBaseline"]["initialCurrentPdf"]["name"] = "Mutated source"
    first_input = prepared.agent_input
    first_context = prepared.context
    first_input["messages"][0].content = "Consumer mutation"
    first_context["selections"].clear()
    first_context["contextBaseline"]["initialCurrentPdf"]["name"] = "Mutated consumer"

    assert prepared.agent_input["messages"][0].content == "Original"
    second_context = prepared.context
    assert second_context["selections"][0] is snapshot
    assert second_context["selections"][0].text == "Selected"
    assert second_context["selections"] is not first_context["selections"]
    assert second_context["contextBaseline"]["initialCurrentPdf"]["name"] is None


async def test_runtime_api_key_is_process_local_not_conversation_data(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    secret = "sentinel-runtime-api-key"

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(message="Question", agentApiKey=secret),
        )
        await session.commit()

    assert prepared.context["agentRuntimeOverride"].api_key == secret
    assert secret not in repr(prepared)
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)
    assert thread is not None
    assert secret not in repr(thread.metadata_json)
    assert all(secret not in message.content for message in messages)
    assert all(secret not in repr(message.metadata_json) for message in messages)


@pytest.mark.parametrize("checkpoint_ref", ["checkpoint", UUID(int=1), object()])
def test_canonical_run_base_rejects_noncanonical_checkpoint_reference(
    checkpoint_ref: object,
) -> None:
    with pytest.raises(ValueError, match="checkpoint reference"):
        CanonicalRunBase(  # type: ignore[arg-type]
            kind=CanonicalRunBaseKind.CHECKPOINT,
            checkpoint_ref=checkpoint_ref,
        )


def test_canonical_run_base_rejects_clean_root_as_canonical_reference() -> None:
    with pytest.raises(ValueError, match="checkpoint reference"):
        CanonicalRunBase.checkpoint(
            CanonicalCheckpointRef(
                checkpoint_id=PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
                turn_id=uuid4(),
                producer_assistant_run_id=uuid4(),
            )
        )


@pytest.mark.parametrize(
    "selection_patch",
    [
        {"pages": []},
        {"pages": [{"page_index": 0, "rects": []}]},
        {"pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 1, "y1": 4}]}]},
        {
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": float("nan"), "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": True, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": "0",
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": 0.0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": True,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": "1", "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {"text": " \n\t "},
        {"source_offsets": {"start": "1", "end": 4}},
        {"source_offsets": {"start": 4, "end": 1}},
        {"sentence_indices": ["1"]},
        {"sentence_indices": [-1]},
    ],
)
def test_chat_run_request_rejects_invalid_selection_collection_member(
    selection_patch: dict[str, object],
) -> None:
    selection = _valid_chat_selection() | selection_patch

    with pytest.raises(ValidationError):
        chat_run_request(message="question", selections=[selection])


@pytest.mark.parametrize(
    "selection_expansion",
    [
        {
            "original_offsets": {"start": None, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": -1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": True, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": None, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": -8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": False},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 9, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [False],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [-1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
            "unexpected": "field",
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": float("inf"),
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": float("nan"),
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": True,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": "0.5",
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
            "expanded_statement_names": None,
        },
    ],
)
def test_chat_run_request_rejects_invalid_selection_expansion(
    selection_expansion: dict[str, object],
) -> None:
    selection = _valid_chat_selection() | {
        "selection_expansion": selection_expansion,
    }

    with pytest.raises(ValidationError):
        chat_run_request(message="question", selections=[selection])


def test_chat_run_request_preserves_resolved_selection_fields() -> None:
    selection = _valid_chat_selection() | {
        "source_offsets": {"start": 1, "end": 14},
        "sentence_indices": [0, 2],
        "selection_expansion": {
            "original_offsets": {"start": 1, "end": 14},
            "expanded_offsets": {"start": 1, "end": 22},
            "threshold": 0.5,
            "expanded_statement_indices": [1, 2],
            "expanded_statement_names": ["Theorem 1"],
        },
    }

    request = chat_run_request(message="question", selections=[selection])
    snapshot = admitted_chat_selection(request.selections[0])

    assert snapshot.source_offsets is not None
    assert snapshot.source_offsets.to_metadata() == {
        "start": 1,
        "end": 14,
    }
    assert snapshot.sentence_indices == (0, 2)
    assert snapshot.selection_expansion is not None
    assert snapshot.selection_expansion.to_metadata() == {
        "original_offsets": {"start": 1, "end": 14},
        "expanded_offsets": {"start": 1, "end": 22},
        "threshold": 0.5,
        "expanded_statement_indices": [1, 2],
        "expanded_statement_names": ["Theorem 1"],
    }


async def test_null_only_offsets_persist_as_null_and_survive_edit_regeneration(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    null_offsets = {"start": None, "end": None}
    selection = _selection_for(document_id, text_value="offset-free selection") | {
        "source_offsets": null_offsets
    }
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        admitted = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="original question", selections=[selection]
            ),
        )
        await session.commit()

    async with session_factory() as session:
        message = await session.get(ChatMessage, admitted.human_message_id)
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == admitted.human_message_id
            )
        )

    assert message is not None
    assert message.metadata_json is not None
    assert message.metadata_json["selections"][0]["source_offsets"] == null_offsets
    assert anchor is not None
    assert anchor.source_offsets_json is None

    async with session_factory() as session:
        edited = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=admitted.human_message_id,
            payload=chat_edit_request(
                message="edited question",
                selections=[selection],
            ),
        )
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=edited.replacement_plan,
        )
        await session.commit()

    async with session_factory() as session:
        edited_message = await session.get(ChatMessage, admitted.human_message_id)
        edited_anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == admitted.human_message_id
            )
        )
        regenerated = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=admitted.human_message_id,
            payload=ChatRegenerateRequest(),
        )

    assert edited_message is not None
    assert edited_message.metadata_json is not None
    assert (
        edited_message.metadata_json["selections"][0]["source_offsets"] == null_offsets
    )
    assert edited_anchor is not None
    assert edited_anchor.source_offsets_json is None
    regenerated_offsets = regenerated.context["selections"][0].source_offsets
    assert regenerated_offsets is not None
    assert regenerated_offsets.to_metadata() == null_offsets


async def test_later_new_run_uses_latest_canonical_assistant_base(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="canonical-assistant-checkpoint"
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(message="follow-up"),
        )

    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CHECKPOINT
    assert (
        prepared.canonical_base.checkpoint_ref == checkpoint_history.resolved_head_ref
    )


async def test_prepare_new_run_creates_human_message_and_prepared_run(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    enriched_selection = {
        **selection,
        "document_title": "Scoped document",
    }

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain the proof",
                message_id=message_id,
                workspaceState={
                    "openDocumentIds": [document_id],
                    "activeDocumentId": document_id,
                    "pageByDocumentId": {document_id: 4},
                },
                selections=[selection],
            ),
        )
        await session.commit()

    assert prepared.thread_id == thread_id
    assert prepared.canonical_base == CanonicalRunBase.initial()
    assert prepared.turn_id is not None
    assert prepared.context["project_id"] == str(project_id)
    assert [
        selection.to_metadata() for selection in prepared.context["selections"]
    ] == [enriched_selection]
    assert prepared.context["currentPdf"] == {
        "name": "Scoped document",
        "document_id": str(document_id),
        "page": {"page_index": 3, "markdown_window": None},
    }
    assert prepared.replacement_plan is None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "You are an expert assistant" in prepared.agent_input["messages"][0].content
    assert (
        '<active_selections count="1">' in prepared.agent_input["messages"][0].content
    )
    agent_message = prepared.agent_input["messages"][1]
    assert isinstance(agent_message, HumanMessage)
    assert agent_message.id == str(message_id)
    assert agent_message.content == "Explain the proof"

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread(thread_id)
        messages = await repository.list_messages(thread_id)
        workspace_state = (
            await repository.read_thread_workspace_state(thread)
            if thread is not None
            else None
        )
        submitted_anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == message_id
            )
        )

    assert thread is not None
    assert thread.title == "New chat"
    assert thread.metadata_json is not None
    assert workspace_state is not None
    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 4}
    baseline = thread.metadata_json["context_baseline"]
    assert baseline["schemaVersion"] == 3
    assert baseline["initialCurrentPdf"] == prepared.context["currentPdf"]
    assert "projectDocuments" not in baseline
    assert "projectDocumentIds" not in baseline
    assert baseline["projectDocumentSnapshots"][0]["id"] == str(document_id)
    assert baseline["projectDocumentSnapshots"][0]["title"] == "Scoped document"
    assert baseline["projectDocumentSnapshots"][0]["status"] == "uploaded"
    assert "has_ocr" not in baseline["projectDocumentSnapshots"][0]
    assert [(message.role, message.content) for message in messages] == [
        (
            ChatMessageRole.context,
            f'<active_selections count="1">\n  <selection index="0">\n'
            f"    Document id: {document_id}\n"
            "    Document title: Scoped document\n"
            "    Pages: 1\n"
            "    Text:\n"
            "      selected text\n"
            "  </selection>\n"
            "</active_selections>",
        ),
        (ChatMessageRole.human, "Explain the proof"),
    ]
    assert [(message.id, message.role) for message in messages] == [
        (messages[0].id, ChatMessageRole.context),
        (message_id, ChatMessageRole.human),
    ]
    assert messages[0].metadata_json == {"selections": [enriched_selection]}
    assert messages[0].is_generated_context is True
    assert messages[0].context_event == "active_selections"
    assert UUID(str(messages[0].context_human_message_id)) == message_id
    assert messages[1].metadata_json == {"selections": [enriched_selection]}
    assert messages[1].turn_id == prepared.turn_id
    assert submitted_anchor is not None
    assert submitted_anchor.document_id == document_id
    assert submitted_anchor.selection_index == 0
    assert submitted_anchor.selected_text == "selected text"


async def test_prepare_new_run_for_streaming_leaves_session_open(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(message="Keep session usable"),
        )
        assert await session.scalar(text("select 1")) == 1


async def test_prepare_new_run_preserves_full_cross_document_and_repeated_order(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_a_id = await app_factory.create_project_with_document(
        title="Document A"
    )
    document_b_id = await app_factory.add_project_document(
        project_id,
        title="Document B",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    document_ids = [
        document_b_id if selection_index % 3 == 1 else document_a_id
        for selection_index in range(32)
    ]
    selections = [
        _selection_for(document_id, text_value=f"selection {selection_index:02d}")
        for selection_index, document_id in enumerate(document_ids)
    ]
    expected_texts = [
        f"selection {selection_index:02d}" for selection_index in range(32)
    ]

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(message="Compare", selections=selections),
        )
        await session.commit()

    assert [item.text for item in prepared.context["selections"]] == expected_texts
    assert [item.document_title for item in prepared.context["selections"]] == [
        "Document B" if document_id == document_b_id else "Document A"
        for document_id in document_ids
    ]
    prompt = prepared.agent_input["messages"][0].content
    assert '<active_selections count="32">' in prompt
    assert prompt.index("selection 00") < prompt.index("selection 31")

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(DocumentChatAnchor.message_id == prepared.human_message_id)
                    .order_by(DocumentChatAnchor.selection_index.asc())
                )
            ).all()
        )

    context_messages = [
        message for message in messages if message.role == ChatMessageRole.context
    ]
    human_messages = [
        message for message in messages if message.role == ChatMessageRole.human
    ]
    assert [message.context_event for message in context_messages] == [
        "active_selections"
    ]
    assert context_messages[0].metadata_json == {
        "selections": [
            selection.to_metadata() for selection in prepared.context["selections"]
        ]
    }
    assert human_messages[0].metadata_json == {
        "selections": [
            selection.to_metadata() for selection in prepared.context["selections"]
        ]
    }
    assert [anchor.selection_index for anchor in anchors] == list(range(32))
    assert [anchor.document_id for anchor in anchors] == document_ids
    assert [anchor.selected_text for anchor in anchors] == expected_texts


async def test_document_added_after_baseline_is_admitted_with_current_backend_title(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, initial_document_id = await app_factory.create_project_with_document(
        title="Initial document"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        initial = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="Create the baseline",
                workspaceState={
                    "openDocumentIds": [initial_document_id],
                    "activeDocumentId": initial_document_id,
                    "pageByDocumentId": {},
                },
            ),
        )
        await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Baseline answer",
            turn_id=initial.turn_id,
        )
        await session.commit()

    later_document_id = await app_factory.add_project_document(
        project_id,
        title="  Later\nDocument  ",
        with_ocr=False,
    )
    later_selection = _selection_for(
        later_document_id,
        text_value="later selected text",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="Use the later document",
                selections=[later_selection],
            ),
        )
        await session.commit()

    admitted = prepared.context["selections"][0]
    assert admitted.document_title == "Later Document"
    assert admitted.to_metadata() == {
        **later_selection,
        "document_title": "Later Document",
    }

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        human = await ChatRepository(session).get_message(
            thread_id=thread_id,
            message_id=prepared.human_message_id,
        )
        messages = await ChatRepository(session).list_messages(thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == prepared.human_message_id
                    )
                )
            ).all()
        )

    assert thread is not None
    baseline_ids = {
        snapshot["id"]
        for snapshot in thread.metadata_json["context_baseline"][
            "projectDocumentSnapshots"
        ]
    }
    assert baseline_ids == {str(initial_document_id)}
    assert human is not None
    assert human.metadata_json == {"selections": [admitted.to_metadata()]}
    active_context = next(
        message
        for message in messages
        if message.context_human_message_id == prepared.human_message_id
        and message.context_event == "active_selections"
    )
    assert active_context.metadata_json == {"selections": [admitted.to_metadata()]}
    assert "Document title: Later Document" in active_context.content
    assert [(anchor.document_id, anchor.selected_text) for anchor in anchors] == [
        (later_document_id, "later selected text")
    ]


async def test_foreign_later_selection_rejects_complete_run_without_side_effects(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, foreign_document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selections = [
        {
            **_selection_for(document_id, text_value="valid first"),
            "debug_metrics": {"selected_line_count": 1},
        },
        {
            **_selection_for(foreign_document_id, text_value="foreign second"),
            "debug_metrics": {"selected_line_count": 2},
        },
    ]

    with caplog.at_level(logging.INFO, logger=chat_run_service_module.__name__):
        async with session_factory() as session:
            with pytest.raises(ChatSelectionContextInvalidError):
                await ChatRunService(
                    session, checkpoint_history_dependency()
                ).prepare_new_run_for_streaming(
                    thread_id=thread_id,
                    payload=chat_run_request(
                        message="Reject all",
                        message_id=message_id,
                        selections=selections,
                    ),
                )

    assert not any(
        record.message == "selection_debug_metrics" for record in caplog.records
    )
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == message_id
                    )
                )
            ).all()
        )
    assert messages == []
    assert anchors == []


async def test_failed_admission_commit_rolls_back_human_context_and_thread_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {"retained": {"unchanged": True}}
        await session.commit()

    coordinator = ThreadRunCoordinator(session_factory)

    async def fail_before_commit(active, prepared, session) -> None:
        del active, prepared
        staged_thread = await ChatRepository(session).get_thread_basic(thread_id)
        staged_messages = await ChatRepository(session).list_messages(thread_id)
        staged_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == message_id
                    )
                )
            ).all()
        )
        assert staged_thread is not None
        assert staged_thread.metadata_json is not None
        assert staged_thread.metadata_json["retained"] == {"unchanged": True}
        assert "current_pdf_state" not in staged_thread.metadata_json
        assert staged_thread.metadata_json["thread_workspace_state"] == {
            "schema_version": 1,
            "open_document_ids": [str(document_id)],
            "active_document_id": str(document_id),
            "page_by_document_id": {str(document_id): 2},
        }
        assert "context_baseline" in staged_thread.metadata_json
        assert any(message.role == ChatMessageRole.human for message in staged_messages)
        assert any(
            message.role == ChatMessageRole.context for message in staged_messages
        )
        assert len(staged_anchors) == 1
        assert staged_anchors[0].selection_index == 0
        raise RuntimeError("forced failure immediately before admission commit")

    monkeypatch.setattr(coordinator, "_commit_admission", fail_before_commit)

    async def prepare(session: AsyncSession):
        return await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Retry me after the failure",
                message_id=message_id,
                workspaceState={
                    "openDocumentIds": [document_id],
                    "activeDocumentId": document_id,
                    "pageByDocumentId": {document_id: 2},
                },
                selections=[
                    {
                        "document_id": str(document_id),
                        "text": "selected text",
                        "pages": [
                            {
                                "page_index": 0,
                                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                            }
                        ],
                    }
                ],
            ),
        )

    async def execute(*args: object) -> None:
        del args
        raise AssertionError("A rejected admission must not execute the model.")

    async def ineligible() -> IneligibleRegeneration:
        return IneligibleRegeneration()

    try:
        with pytest.raises(
            RuntimeError,
            match="forced failure immediately before admission commit",
        ):
            await coordinator.admit(
                thread_id=thread_id,
                command=SubmitRunCommand(human_message_id=message_id),
                prepare=prepare,
                execute=execute,  # type: ignore[arg-type]
                eligibility_loader=ineligible,
            )

        await coordinator.ensure_threads_inactive((thread_id,))
    finally:
        await coordinator.shutdown()

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
        thread = await ChatRepository(session).get_thread(thread_id)
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == message_id
            )
        )

    assert messages == []
    assert anchor is None
    assert thread is not None
    assert thread.metadata_json == {"retained": {"unchanged": True}}


async def test_invalid_run_workspace_admits_neither_workspace_nor_human_turn(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, foreign_document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 1},
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(ChatWorkspaceStateInvalidError):
            await ChatRunService(
                session, checkpoint_history_dependency()
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_run_request(
                    message="Do not admit",
                    workspaceState={
                        "openDocumentIds": [foreign_document_id],
                        "activeDocumentId": foreign_document_id,
                        "pageByDocumentId": {foreign_document_id: 3},
                    },
                ),
            )

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace_state = await repository.read_thread_workspace_state(thread)
        messages = await repository.list_messages(thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 1}
    assert messages == []


async def test_prepare_new_run_logs_and_strips_selection_debug_metrics(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        "debug_metrics": {
            "resolution_method": "alignment",
            "final_resolution_method": "alignment_statement_expanded",
            "text_match_score": 0.95,
            "raw_text_length": 13,
            "selected_page_indices": [0],
            "partial_line_expanded": True,
            "unknown_field": "ignored",
            "fell_back_to_raw": "false",
            "resolved_text_length": -1,
            "partial_line_expansion_count": True,
            "expanded_statement_indices": list(range(101)),
        },
    }
    expected_selection = {
        "document_id": str(document_id),
        "document_title": "Scoped document",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    second_selection = {
        **selection,
        "text": "second selected text",
        "debug_metrics": {"selected_line_count": 3},
    }
    expected_second_selection = {
        **expected_selection,
        "text": "second selected text",
    }
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)

    try:
        with caplog.at_level(logging.INFO, logger=chat_run_service_module.__name__):
            async with session_factory() as session:
                prepared = await ChatRunService(
                    session, checkpoint_history_dependency()
                ).prepare_new_run_for_streaming(
                    thread_id=thread_id,
                    payload=ChatRunRequest(
                        message="Explain the proof",
                        message_id=message_id,
                        workspaceState=empty_workspace_state_payload(),
                        selections=[selection, second_selection],
                    ),
                )
                await session.commit()
    finally:
        app_logger.removeHandler(caplog.handler)

    assert [snapshot.to_metadata() for snapshot in prepared.context["selections"]] == [
        expected_selection,
        expected_second_selection,
    ]
    assert "debug_metrics" not in prepared.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)

    assert messages[0].metadata_json is not None
    assert messages[0].metadata_json["selections"] == [
        expected_selection,
        expected_second_selection,
    ]
    assert messages[1].metadata_json == {
        "selections": [expected_selection, expected_second_selection]
    }

    records = [
        record
        for record in caplog.records
        if record.message == "selection_debug_metrics"
    ]
    assert len(records) == 2
    logged = records[0].selection_debug_metrics
    assert logged["thread_id"] == str(thread_id)
    assert logged["human_message_id"] == str(message_id)
    assert logged["selection_count"] == 2
    assert logged["selection_index"] == 0
    assert logged["document_id"] == str(document_id)
    assert logged["metrics"] == {
        "resolution_method": "alignment",
        "final_resolution_method": "alignment_statement_expanded",
        "text_match_score": 0.95,
        "raw_text_length": 13,
        "selected_page_indices": [0],
        "partial_line_expanded": True,
    }
    assert records[1].selection_debug_metrics == {
        "thread_id": str(thread_id),
        "human_message_id": str(message_id),
        "selection_count": 2,
        "selection_index": 1,
        "document_id": str(document_id),
        "metrics": {"selected_line_count": 3},
    }


async def test_prepare_new_run_does_not_load_full_message_list(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="Explain without full load",
            ),
        )

    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    human_message = prepared.agent_input["messages"][1]
    assert isinstance(human_message, HumanMessage)
    assert human_message.id is not None
    assert human_message.content == "Explain without full load"
