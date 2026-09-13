"""Fork complete application graph state without retaining source execution history."""

from copy import deepcopy
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.checkpoints import CanonicalCheckpointError
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


@pytest.fixture(autouse=True)
def _allow_local_graph_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    async def allow_tools(tools, **kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        allow_tools,
    )


async def test_fork_remaps_state_once_without_mutating_the_source() -> None:
    source_id, target_id, turn_id = uuid4(), uuid4(), uuid4()
    human_id, assistant_id = uuid4(), uuid4()
    copied_human_id, copied_assistant_id = uuid4(), uuid4()
    checkpointer = create_memory_checkpointer()
    model = ScriptedToolChatModel(
        responses=[AIMessage(content="Answer", id=str(assistant_id))]
    )
    agent = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)
    history = PdfChatCheckpointHistory(agent=agent, checkpointer=checkpointer)
    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(
                    content=(
                        '<chat_annotations count="1">\n'
                        f'<chat_annotation index="1" source_message_id="{assistant_id}" '
                        'source_role="assistant" body_index="0">\n'
                        f"<selected_text>{assistant_id}</selected_text>\n"
                        f"<user_comment>{assistant_id}</user_comment>\n"
                        "</chat_annotation>\n</chat_annotations>"
                    ),
                    id="annotation-context",
                ),
                HumanMessage(content="Question", id=str(human_id)),
            ],
        },
        pdf_chat_agent_config(
            str(source_id), turn_id=str(turn_id), assistant_run_id=str(assistant_id)
        ),
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )
    source_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_id, turn_id=turn_id, assistant_run_id=assistant_id
    )
    source_before = deepcopy(
        (await history.state_for_checkpoint(thread_id=source_id, ref=source_ref)).values
    )
    copied_ref = await PdfChatCheckpointForker(
        agent=agent, checkpoint_history=history
    ).fork_thread_at_assistant_turn(
        source_thread_id=source_id,
        target_thread_id=target_id,
        canonical_ref=source_ref,
        message_id_map={human_id: copied_human_id, assistant_id: copied_assistant_id},
    )

    assert copied_ref.checkpoint_id != source_ref.checkpoint_id
    assert copied_ref.turn_id == turn_id
    assert copied_ref.producer_assistant_run_id == copied_assistant_id
    copied_state = await history.state_for_checkpoint(
        thread_id=target_id, ref=copied_ref
    )
    assert copied_state.next == ()
    assert copied_state.tasks == ()
    copied_messages = copied_state.values["messages"]
    assert [(type(message), message.id) for message in copied_messages] == [
        (SystemMessage, "annotation-context"),
        (HumanMessage, str(copied_human_id)),
        (AIMessage, str(copied_assistant_id)),
    ]
    assert f'source_message_id="{copied_assistant_id}"' in copied_messages[0].content
    assert (
        f"<selected_text>{assistant_id}</selected_text>" in copied_messages[0].content
    )
    assert f"<user_comment>{assistant_id}</user_comment>" in copied_messages[0].content
    assert (
        await history.state_for_checkpoint(thread_id=source_id, ref=source_ref)
    ).values == source_before
    source_checkpoint_ids = {
        state.config["configurable"]["checkpoint_id"]
        async for state in agent.aget_state_history(
            pdf_chat_agent_config(str(source_id))
        )
    }
    copied_states = [
        state
        async for state in agent.aget_state_history(
            pdf_chat_agent_config(str(target_id))
        )
    ]
    assert copied_states
    assert all(
        state.config["configurable"]["checkpoint_id"] not in source_checkpoint_ids
        for state in copied_states
    )
    assert all(
        state.parent_config is None
        or state.parent_config["configurable"]["thread_id"]
        == state.config["configurable"]["thread_id"]
        for state in copied_states
    )


async def test_earlier_fork_and_fork_of_seed_keep_files_and_tools_after_source_deletion() -> (
    None
):
    source_id, target_id, nested_id = uuid4(), uuid4(), uuid4()
    human_id, assistant_id, turn_id = uuid4(), uuid4(), uuid4()
    copied_human_id, copied_assistant_id = uuid4(), uuid4()
    checkpointer = create_memory_checkpointer()
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                id="tool-request",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {
                            "file_path": "/scratch/work.md",
                            "content": "Original evidence",
                        },
                        "id": "save-file",
                    }
                ],
            ),
            AIMessage(content="Saved", id=str(assistant_id)),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "edit_file",
                        "args": {
                            "file_path": "/scratch/work.md",
                            "old_string": "Original evidence",
                            "new_string": "Later source change",
                        },
                        "id": "change-file",
                    }
                ],
            ),
            AIMessage(content="Changed", id=str(uuid4())),
        ]
    )
    agent = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)
    history = PdfChatCheckpointHistory(agent=agent, checkpointer=checkpointer)
    forker = PdfChatCheckpointForker(agent=agent, checkpoint_history=history)
    project_id = str(uuid4())
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Save evidence", id=str(human_id))]},
        pdf_chat_agent_config(
            str(source_id), turn_id=str(turn_id), assistant_run_id=str(assistant_id)
        ),
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    selected_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_id, turn_id=turn_id, assistant_run_id=assistant_id
    )
    selected = await history.state_for_checkpoint(thread_id=source_id, ref=selected_ref)
    assert (
        selected.values["files"]["/scratch/work.md"]["content"] == "Original evidence"
    )
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Change the source")]},
        selected.config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    latest = await agent.aget_state(pdf_chat_agent_config(str(source_id)))
    assert (
        latest.values["files"]["/scratch/work.md"]["content"] == "Later source change"
    )
    calls_before_fork = model.i
    copied_ref = await forker.fork_thread_at_assistant_turn(
        source_thread_id=source_id,
        target_thread_id=target_id,
        canonical_ref=selected_ref,
        message_id_map={human_id: copied_human_id, assistant_id: copied_assistant_id},
    )
    nested_ref = await forker.fork_thread_at_assistant_turn(
        source_thread_id=target_id,
        target_thread_id=nested_id,
        canonical_ref=copied_ref,
        message_id_map={copied_human_id: uuid4(), copied_assistant_id: uuid4()},
    )
    assert model.i == calls_before_fork
    await history.delete_thread(source_id)
    await history.delete_thread(target_id)
    assert await checkpointer.aget_tuple(pdf_chat_agent_config(str(source_id))) is None
    assert await checkpointer.aget_tuple(pdf_chat_agent_config(str(target_id))) is None

    reopened_agent = create_test_pdf_chat_agent(
        model=ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"file_path": "/scratch/work.md"},
                            "id": "reopen",
                        }
                    ],
                ),
                AIMessage(content="Recovered evidence"),
            ]
        ),
        checkpointer=checkpointer,
    )
    reopened = await reopened_agent.aget_state(
        pdf_chat_agent_config(str(nested_id), checkpoint_id=nested_ref.checkpoint_id)
    )
    assert reopened.next == ()
    assert reopened.values["files"] == selected.values["files"]
    assert "Change the source" not in [
        message.content for message in reopened.values["messages"]
    ]
    tool_response = next(
        message
        for message in reopened.values["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "save-file"
    )
    assert tool_response.id == next(
        message.id
        for message in selected.values["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "save-file"
    )
    result = await reopened_agent.ainvoke(
        {"messages": [HumanMessage(content="Reopen the saved evidence")]},
        reopened.config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    reopened_tool = next(
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "reopen"
    )
    assert "Original evidence" in reopened_tool.content
    assert "Later source change" not in reopened_tool.content


async def test_fork_rejects_missing_selected_state_before_creating_target() -> None:
    from app.chat.checkpoints import CanonicalCheckpointRef

    checkpointer = create_memory_checkpointer()
    agent = create_test_pdf_chat_agent(
        model=ScriptedToolChatModel(responses=[AIMessage(content="unused")]),
        checkpointer=checkpointer,
    )
    history = PdfChatCheckpointHistory(agent=agent, checkpointer=checkpointer)
    assistant_id, target_id = uuid4(), uuid4()
    with pytest.raises(CanonicalCheckpointError):
        await PdfChatCheckpointForker(
            agent=agent, checkpoint_history=history
        ).fork_thread_at_assistant_turn(
            source_thread_id=uuid4(),
            target_thread_id=target_id,
            canonical_ref=CanonicalCheckpointRef(
                checkpoint_id="missing",
                turn_id=uuid4(),
                producer_assistant_run_id=assistant_id,
            ),
            message_id_map={assistant_id: uuid4()},
        )
    assert await checkpointer.aget_tuple(pdf_chat_agent_config(str(target_id))) is None
