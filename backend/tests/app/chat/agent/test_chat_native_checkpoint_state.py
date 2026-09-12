"""Exercise application checkpoint reads against LangGraph's actual storage modes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, NotRequired, Required, cast
from uuid import uuid4

import pytest
from deepagents.backends.protocol import FileData
from deepagents.graph import DeepAgentState
from deepagents.middleware.filesystem import FilesystemState
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.checkpoints import CanonicalCheckpointError, CanonicalCheckpointRef
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
    CheckpointContextState,
)
from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfPage
from app.llm_registry.provenance import (
    MODEL_EXECUTION_REF_METADATA_KEY,
    environment_model_execution_ref,
)

if TYPE_CHECKING:
    from app.chat.agent.pdf_chat import PdfChatAgent


class _DeltaState(FilesystemState, DeepAgentState):
    """The framework's default message and filesystem delta channels."""


def _merge_legacy_files(
    current: dict[str, FileData], updates: dict[str, FileData | None]
) -> dict[str, FileData]:
    return {
        path: data for path, data in (current | updates).items() if data is not None
    }


class _FullValueState(_DeltaState):
    """The old persisted schema, independent of the production activation date."""

    messages: Required[Annotated[list[AnyMessage], add_messages]]
    files: NotRequired[Annotated[dict[str, FileData], _merge_legacy_files]]


_EXECUTION_REF = environment_model_execution_ref(provider="openai", model="gpt-4o-mini")


def _file(content: str) -> FileData:
    return {"content": content, "encoding": "utf-8"}


def _latest_human(state: _DeltaState) -> HumanMessage:
    return next(
        message
        for message in reversed(state["messages"])
        if isinstance(message, HumanMessage)
    )


def _request_tool(state: _DeltaState) -> dict[str, object]:
    human = _latest_human(state)
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "save_note", "args": {}, "id": f"save-{human.id}"}
                ],
                response_metadata={
                    MODEL_EXECUTION_REF_METADATA_KEY: _EXECUTION_REF.model_dump(
                        mode="json"
                    )
                },
            )
        ]
    }


def _save_note(state: _DeltaState) -> dict[str, object]:
    human = _latest_human(state)
    assert isinstance(human.content, str)
    return {
        "messages": [ToolMessage(content="Saved", tool_call_id=f"save-{human.id}")],
        "files": {
            "/notes.txt": _file(human.content),
            f"/{human.id}.txt": _file(human.content),
        },
    }


def _answer(state: _DeltaState) -> dict[str, object]:
    return {
        "messages": [
            AIMessage(
                content=f"Answer: {state['files']['/notes.txt']['content']}",
                response_metadata={
                    MODEL_EXECUTION_REF_METADATA_KEY: _EXECUTION_REF.model_dump(
                        mode="json"
                    )
                },
            )
        ]
    }


def _graph(checkpointer: InMemorySaver, *, full_values: bool = False):
    schema = _FullValueState if full_values else _DeltaState
    graph = StateGraph(schema)
    graph.add_node("request_tool", _request_tool, input_schema=schema)
    graph.add_node("save_note", _save_note, input_schema=schema)
    graph.add_node("answer", _answer, input_schema=schema)
    graph.add_edge(START, "request_tool")
    graph.add_edge("request_tool", "save_note")
    graph.add_edge("save_note", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=checkpointer)


def _facts(page_index: int) -> CheckpointContextFacts:
    return CheckpointContextFacts(
        initial_current_pdf=CurrentPdfContext(document_id="document"),
        initial_document_snapshots=(),
        latest_document_snapshots=(),
        latest_reading_position=CurrentPdfContext(
            document_id="document",
            page=CurrentPdfPage(page_index=page_index, markdown_window=None),
        ),
    )


async def test_exact_delta_checkpoint_reconstructs_state_and_continues_accepted_branch():
    checkpointer = InMemorySaver()
    graph = _graph(checkpointer)
    history = PdfChatCheckpointHistory(
        agent=cast("PdfChatAgent", graph), checkpointer=checkpointer
    )
    thread_id, turn_id, run_id, human_id = (uuid4() for _ in range(4))
    config = pdf_chat_agent_config(
        str(thread_id), turn_id=str(uuid4()), assistant_run_id=str(uuid4())
    )
    # Seed the thread, then cross its 50-update cadence before selecting a delta.
    # Stable message ids keep the fixture small while exercising real reducers.
    for index in range(51):
        config = await graph.aupdate_state(
            config,
            {
                "messages": [
                    HumanMessage(content="Seed", id="seed-human"),
                    AIMessage(content="Seed answer", id="seed-answer"),
                ],
                "files": {"/retained.txt": _file(f"Seed {index}")},
            },
            as_node="answer",
        )
    snapshot = await checkpointer.aget_tuple(config)
    assert snapshot is not None
    assert {"messages", "files"} <= snapshot.checkpoint["channel_values"].keys()

    accepted_config = pdf_chat_agent_config(
        str(thread_id),
        checkpoint_id=config["configurable"]["checkpoint_id"],
        turn_id=str(turn_id),
        assistant_run_id=str(run_id),
    )
    await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Accepted question",
                    id=str(human_id),
                    response_metadata={
                        CHECKPOINT_CONTEXT_FACTS_KEY: _facts(2).to_metadata()
                    },
                )
            ]
        },
        accepted_config,
    )
    accepted = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id, turn_id=turn_id, assistant_run_id=run_id
    )
    selected_config = pdf_chat_agent_config(
        str(thread_id), checkpoint_id=accepted.checkpoint_id
    )
    raw_selected = await checkpointer.aget_tuple(selected_config)
    assert raw_selected is not None
    # Inspection establishes that passing requires native delta reconstruction.
    assert "messages" not in raw_selected.checkpoint["channel_values"]
    assert "files" not in raw_selected.checkpoint["channel_values"]

    abandoned_human_id = uuid4()
    await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Abandoned question",
                    id=str(abandoned_human_id),
                    response_metadata={
                        CHECKPOINT_CONTEXT_FACTS_KEY: _facts(9).to_metadata()
                    },
                )
            ]
        },
        pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=accepted.checkpoint_id,
            turn_id=str(uuid4()),
            assistant_run_id=str(uuid4()),
        ),
    )
    latest = await graph.aget_state(pdf_chat_agent_config(str(thread_id)))
    assert latest.values["files"]["/notes.txt"] == _file("Abandoned question")

    selected = await history.state_for_checkpoint(thread_id=thread_id, ref=accepted)
    assert selected.config["configurable"]["checkpoint_id"] == accepted.checkpoint_id
    assert selected.values["files"] == {
        "/retained.txt": _file("Seed 50"),
        "/notes.txt": _file("Accepted question"),
        f"/{human_id}.txt": _file("Accepted question"),
    }
    messages = await history.messages_for_checkpoint(thread_id=thread_id, ref=accepted)
    assert [message.content for message in messages] == [
        "Seed",
        "Seed answer",
        "Accepted question",
        "",
        "Saved",
        "Answer: Accepted question",
    ]
    context = await history.context_facts_for_checkpoint(
        thread_id=thread_id, ref=accepted
    )
    assert context.state is CheckpointContextState.PRESENT
    assert context.facts == _facts(2)
    assert await history.model_execution_refs_for_checkpoint(
        thread_id=thread_id, ref=accepted, human_message_id=human_id
    ) == (_EXECUTION_REF, _EXECUTION_REF)

    continuation_id = uuid4()
    continued = await graph.ainvoke(
        {"messages": [HumanMessage(content="Continue", id=str(continuation_id))]},
        pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=accepted.checkpoint_id,
            turn_id=str(uuid4()),
            assistant_run_id=str(uuid4()),
        ),
    )
    assert [
        message.content
        for message in continued["messages"]
        if isinstance(message, HumanMessage)
    ] == ["Seed", "Accepted question", "Continue"]
    assert continued["files"]["/notes.txt"] == _file("Continue")
    assert continued["files"][f"/{human_id}.txt"] == _file("Accepted question")
    assert f"/{abandoned_human_id}.txt" not in continued["files"]


async def test_native_delta_reader_reopens_full_value_checkpoint():
    checkpointer = InMemorySaver()
    legacy_graph = _graph(checkpointer, full_values=True)
    thread_id, turn_id, run_id = (uuid4() for _ in range(3))
    config = pdf_chat_agent_config(
        str(thread_id), turn_id=str(turn_id), assistant_run_id=str(run_id)
    )
    expected = await legacy_graph.ainvoke(
        {"messages": [HumanMessage(content="Legacy question", id=str(uuid4()))]}, config
    )
    stored = await legacy_graph.aget_state(config)
    raw = await checkpointer.aget_tuple(stored.config)
    assert raw is not None
    assert isinstance(raw.checkpoint["channel_values"]["messages"], list)
    assert isinstance(raw.checkpoint["channel_values"]["files"], dict)

    graph = _graph(checkpointer)
    history = PdfChatCheckpointHistory(
        agent=cast("PdfChatAgent", graph), checkpointer=checkpointer
    )
    ref = CanonicalCheckpointRef(
        checkpoint_id=stored.config["configurable"]["checkpoint_id"],
        turn_id=turn_id,
        producer_assistant_run_id=run_id,
    )
    restored = await history.state_for_checkpoint(thread_id=thread_id, ref=ref)
    assert restored.values["messages"] == expected["messages"]
    assert restored.values["files"] == expected["files"]
    continued = await graph.ainvoke(
        {"messages": [HumanMessage(content="Next question", id=str(uuid4()))]},
        pdf_chat_agent_config(str(thread_id), checkpoint_id=ref.checkpoint_id),
    )
    assert [
        message.content
        for message in continued["messages"]
        if isinstance(message, HumanMessage)
    ] == ["Legacy question", "Next question"]


@pytest.mark.parametrize("selection", ["missing", "wrong-thread"])
async def test_missing_native_checkpoint_is_a_localized_error(selection: str):
    checkpointer = InMemorySaver()
    graph = _graph(checkpointer)
    history = PdfChatCheckpointHistory(
        agent=cast("PdfChatAgent", graph), checkpointer=checkpointer
    )
    thread_id, turn_id, run_id = (uuid4() for _ in range(3))
    config = pdf_chat_agent_config(
        str(thread_id), turn_id=str(turn_id), assistant_run_id=str(run_id)
    )
    await graph.ainvoke(
        {"messages": [HumanMessage(content="Saved question", id=str(uuid4()))]}, config
    )
    ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id, turn_id=turn_id, assistant_run_id=run_id
    )
    if selection == "missing":
        invalid_ref = ref.model_copy(update={"checkpoint_id": str(uuid4())})
        invalid_thread_id = thread_id
    else:
        invalid_ref = ref
        invalid_thread_id = uuid4()
    with pytest.raises(CanonicalCheckpointError, match="Missing checkpoint"):
        await history.state_for_checkpoint(thread_id=invalid_thread_id, ref=invalid_ref)
    messages = await history.messages_for_checkpoint(thread_id=thread_id, ref=ref)
    assert messages[-1].content == "Answer: Saved question"


async def test_completed_discovery_skips_newer_nonterminal_and_tool_call_states():
    checkpointer = InMemorySaver()
    graph = _graph(checkpointer)
    history = PdfChatCheckpointHistory(
        agent=cast("PdfChatAgent", graph), checkpointer=checkpointer
    )
    thread_id, turn_id, run_id = (uuid4() for _ in range(3))
    config = pdf_chat_agent_config(
        str(thread_id), turn_id=str(turn_id), assistant_run_id=str(run_id)
    )
    await graph.ainvoke(
        {"messages": [HumanMessage(content="Completed question", id=str(uuid4()))]},
        config,
    )
    completed = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id, turn_id=turn_id, assistant_run_id=run_id
    )
    completed_config = pdf_chat_agent_config(
        str(thread_id),
        checkpoint_id=completed.checkpoint_id,
        turn_id=str(turn_id),
        assistant_run_id=str(run_id),
    )
    pending_config = await graph.aupdate_state(
        completed_config,
        {"messages": [AIMessage(content="Not completed despite plain assistant text")]},
        as_node="request_tool",
    )
    pending = await graph.aget_state(pending_config)
    assert pending.next == ("save_note",)
    tool_config = await graph.aupdate_state(
        pending_config,
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "save_note", "args": {}, "id": "unfinished"}],
                )
            ]
        },
        as_node="answer",
    )
    tool_state = await graph.aget_state(tool_config)
    assert not tool_state.next
    assert tool_state.values["messages"][-1].tool_calls

    assert (
        await history.canonical_ref_for_completed_assistant(
            thread_id=thread_id, turn_id=turn_id, assistant_run_id=run_id
        )
        == completed
    )
