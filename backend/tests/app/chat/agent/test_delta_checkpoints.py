"""Native delta storage, persistent reopening, and old full-value compatibility."""

from __future__ import annotations

from typing import Annotated, NotRequired, Required
from uuid import uuid4

from deepagents.backends.protocol import FileData
from deepagents.graph import DeepAgentState
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.message import add_messages
from psycopg.conninfo import make_conninfo
import pytest

import app.chat.agent.pdf_chat as pdf_chat
from app.chat.agent.compaction import (
    is_compaction_memory,
    effective_compaction_messages,
)
from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
from app.chat.agent.runtime_config import (
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    pdf_chat_agent_config,
    pdf_chat_turn_input_config,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.model_context import ResolvedModelContext
from app.llm_registry.task_routing import ResolvedLlmRoute
from tests.app.chat_agent_helpers import (
    EchoChatModel,
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


def _merge_former_files(current, updates):
    files = dict(current)
    for path, content in updates.items():
        if content is None:
            files.pop(path, None)
        else:
            files[path] = content
    return files


class _FormerFullValueState(DeepAgentState):
    """Fixture for the message/file aggregate schema shipped before deltas."""

    messages: Required[Annotated[list[AnyMessage], add_messages]]
    files: NotRequired[Annotated[dict[str, FileData], _merge_former_files]]


@pytest.fixture
def authorized_file_tools(monkeypatch):
    async def allow_tools(tools, **kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        allow_tools,
    )


def _legacy_agent(monkeypatch, *, model, checkpointer):
    create_deep_agent = pdf_chat.create_deep_agent

    def assemble_old_schema(**kwargs):
        kwargs["state_schema"] = _FormerFullValueState
        return create_deep_agent(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pdf_chat, "create_deep_agent", assemble_old_schema)
        return create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)


def _call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def _postgres_conninfo(postgres_database) -> str:
    return make_conninfo(
        postgres_database.url.set(drivername="postgresql").render_as_string(
            hide_password=False
        ),
        options=f"-c search_path={postgres_database.schema},public",
    )


async def test_application_reconstructs_intermediate_delta_state_and_continues(
    authorized_file_tools,
):
    saver = InMemorySaver()
    agent = create_test_pdf_chat_agent(
        model=ScriptedToolChatModel(
            responses=[
                _call(
                    "write_file",
                    {"file_path": "/scratch/work.md", "content": "original evidence"},
                    "write",
                ),
                AIMessage(content="Saved.", id="saved"),
                _call(
                    "edit_file",
                    {
                        "file_path": "/scratch/work.md",
                        "old_string": "original",
                        "new_string": "updated",
                    },
                    "edit",
                ),
                AIMessage(content="Updated.", id="updated"),
            ]
        ),
        checkpointer=saver,
    )
    config = {"configurable": {"thread_id": str(uuid4())}}
    project_id = str(uuid4())
    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Save the evidence.", id="first")]},
        config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    selected = await agent.aget_state(config)
    raw = await saver.aget_tuple(selected.config)
    assert raw is not None
    # Ensure these assertions actually require ancestor-write reconstruction.
    assert "messages" not in raw.checkpoint["channel_values"]
    assert "files" not in raw.checkpoint["channel_values"]
    assert selected.values["messages"] == first["messages"]
    assert selected.values["files"] == first["files"]
    assert first["files"]["/scratch/work.md"]["content"] == "original evidence"

    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Update the evidence.", id="second")]},
        selected.config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    assert second["messages"][: len(first["messages"])] == first["messages"]
    assert second["messages"][-1].id == "updated"
    assert second["files"]["/scratch/work.md"]["content"] == "updated evidence"
    assert (await agent.aget_state(selected.config)).values == selected.values
    history = {
        state.config["configurable"]["checkpoint_id"]: state.values
        async for state in agent.aget_state_history(config)
    }
    assert history[selected.config["configurable"]["checkpoint_id"]] == selected.values


async def test_repeated_seeded_turns_reach_native_periodic_snapshots(
    authorized_file_tools,
):
    saver = InMemorySaver()
    agent = create_test_pdf_chat_agent(model=EchoChatModel(), checkpointer=saver)
    thread_id, project_id = str(uuid4()), str(uuid4())
    thread_config = pdf_chat_agent_config(thread_id)
    selected_config = pdf_chat_agent_config(
        thread_id, checkpoint_id=PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
    )
    for index in range(30):
        seeded = await agent.aseed_turn_input(
            {"messages": [HumanMessage(content=f"Question {index}", id=f"h{index}")]},
            selected_config,
        )
        result = await agent.ainvoke(
            None,
            seeded,
            context=_pdf_chat_model_call_context(project_id=project_id),
        )
        selected_config = (await agent.aget_state(thread_config)).config
        if index == 0:
            intermediate = await agent.aget_state(selected_config)
            raw = await saver.aget_tuple(selected_config)
            assert raw is not None
            assert "messages" not in raw.checkpoint["channel_values"]

    assert [m.content for m in result["messages"] if isinstance(m, HumanMessage)] == [
        f"Question {index}" for index in range(30)
    ]
    assert len(result["messages"]) == 60
    # Check an actual late framework snapshot, without configuring its cadence
    # or depending on counter metadata. Copying checkpoints before each seed
    # would reset the counters and prevent this snapshot from ever appearing.
    snapshots = []
    async for raw in saver.alist(thread_config):
        if "messages" in raw.checkpoint["channel_values"]:
            state = await agent.aget_state(raw.config)
            if not state.next and len(state.values["messages"]) > len(
                intermediate.values["messages"]
            ):
                snapshots.append(state)
    assert snapshots
    assert (await agent.aget_state(intermediate.config)).values == intermediate.values
    assert (await agent.aget_state(selected_config)).values["messages"] == result[
        "messages"
    ]
    continued = await agent.ainvoke(
        {"messages": [HumanMessage(content="Continue from the periodic snapshot.")]},
        snapshots[0].config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    assert (
        continued["messages"][: len(snapshots[0].values["messages"])]
        == snapshots[0].values["messages"]
    )
    assert (
        continued["messages"][-1].content
        == "Echo: Continue from the periodic snapshot."
    )


@pytest.mark.parametrize("clean_root", [False, True])
async def test_sibling_turn_inputs_keep_independent_delta_state(
    authorized_file_tools,
    clean_root,
):
    await _exercise_sibling_turn_inputs(InMemorySaver(), clean_root=clean_root)


@pytest.mark.postgres
@pytest.mark.parametrize("clean_root", [False, True])
async def test_sibling_turn_inputs_survive_postgres_reopen(
    postgres_database,
    authorized_file_tools,
    clean_root,
):
    conninfo = _postgres_conninfo(postgres_database)
    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        await saver.setup()
        states = await _exercise_sibling_turn_inputs(saver, clean_root=clean_root)
    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        reopened = create_test_pdf_chat_agent(model=EchoChatModel(), checkpointer=saver)
        for selected in states:
            assert (
                await reopened.aget_state(selected.config)
            ).values == selected.values


async def _exercise_sibling_turn_inputs(saver, *, clean_root=False):
    agent = create_test_pdf_chat_agent(model=EchoChatModel(), checkpointer=saver)
    thread_id = str(uuid4())
    config = pdf_chat_agent_config(
        thread_id,
        checkpoint_id=PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID if clean_root else None,
    )
    project_id = str(uuid4())
    if not clean_root:
        await agent.ainvoke(
            {"messages": [HumanMessage(content="Accepted question.", id="accepted")]},
            config,
            context=_pdf_chat_model_call_context(project_id=project_id),
        )
    accepted = await agent.aget_state(config)
    accepted_messages = [] if clean_root else accepted.values["messages"]
    first = HumanMessage(content="First replacement.", id="first-replacement")
    second = HumanMessage(content="Second replacement.", id="second-replacement")
    inputs = [
        pdf_chat_turn_input_config(
            thread_id,
            checkpoint_id=accepted.config["configurable"]["checkpoint_id"],
            turn_id=str(uuid4()),
            human_message_id=message.id,
        )
        for message in (first, second)
    ]
    configs = []
    for message, requested in zip((first, second), inputs, strict=True):
        configs.append(await agent.aseed_turn_input({"messages": [message]}, requested))
    first_config, second_config = configs
    selected_states = [accepted]
    for selected, expected, requested in zip(
        (first_config, second_config), (first, second), inputs, strict=True
    ):
        state = await agent.aget_state(selected)
        assert state.values["messages"] == [*accepted_messages, expected]
        for key, value in requested["metadata"].items():
            assert state.metadata[key] == value
        selected_states.append(state)
    result = await agent.ainvoke(
        None,
        second_config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    assert result["messages"][:-1] == [*accepted_messages, second]
    assert result["messages"][-1].content == "Echo: Second replacement."
    assert (await agent.aget_state(accepted.config)).values == accepted.values
    return selected_states


@pytest.mark.postgres
async def test_compacted_delta_messages_and_files_survive_postgres_reopen(
    postgres_database,
    authorized_file_tools,
):
    conninfo = _postgres_conninfo(postgres_database)
    config = {"configurable": {"thread_id": str(uuid4())}}
    project_id = str(uuid4())
    model = ScriptedToolChatModel(
        responses=[
            _call(
                "write_file",
                {"file_path": "/scratch/work.md", "content": "durable evidence"},
                "write",
            ),
            AIMessage(content="Earlier detailed analysis. " * 4_000, id="long-answer"),
            AIMessage(content="Earlier analysis saved durable evidence."),
            _call("read_file", {"file_path": "/scratch/work.md"}, "read"),
            AIMessage(content="Evidence retained.", id="compacted-answer"),
        ]
    )
    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        await saver.setup()
        agent = create_test_pdf_chat_agent(model=model, checkpointer=saver)
        await agent.ainvoke(
            {"messages": [HumanMessage(content="Prepare the evidence.", id="first")]},
            config,
            context=_pdf_chat_model_call_context(project_id=project_id),
        )
        before = await agent.aget_state(config)
        context = _pdf_chat_model_call_context(project_id=project_id)
        context["agentRuntimeOverride"] = AgentRuntimeOverride(
            resolved_route=ResolvedLlmRoute(
                provider_slug="test",
                adapter_family="openai",
                remote_model_id="checkpoint-test",
                base_url="https://example.test/v1",
                api_key_secret=ApiKeySecret("test-key"),
                model_context=ResolvedModelContext(200_000, 20_000, "override"),
            )
        )
        await agent.ainvoke(
            {"messages": [HumanMessage(content="Read the evidence.", id="second")]},
            before.config,
            context=context,
        )
        compacted = await agent.aget_state(config)
        assert context["contextAccumulator"].last_compaction is not None
        event = compacted.values[SUMMARIZATION_EVENT_KEY]
        effective = effective_compaction_messages(compacted.values["messages"], event)
        assert sum(is_compaction_memory(m) for m in effective) == 1
        assert all(m.id != "long-answer" for m in effective)
        assert any(m.id == "long-answer" for m in compacted.values["messages"])
        assert compacted.values["files"][event["file_path"]]["content"]
        for path, content in before.values["files"].items():
            assert compacted.values["files"][path] == content
        raw = await saver.aget_tuple(compacted.config)
        assert raw is not None
        assert "messages" not in raw.checkpoint["channel_values"]
        assert "files" not in raw.checkpoint["channel_values"]

    # A fresh graph and connection have no process-local state from compaction.
    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        reopened = create_test_pdf_chat_agent(
            model=ScriptedToolChatModel(
                responses=[
                    _call("read_file", {"file_path": "/scratch/work.md"}, "reopen"),
                    AIMessage(content="Continued after restart.", id="continued"),
                ]
            ),
            checkpointer=saver,
        )
        for selected in (before, compacted):
            assert (
                await reopened.aget_state(selected.config)
            ).values == selected.values
        result = await reopened.ainvoke(
            {"messages": [HumanMessage(content="Check it after restart.")]},
            compacted.config,
            context=_pdf_chat_model_call_context(project_id=project_id),
        )
        assert (
            result["messages"][: len(compacted.values["messages"])]
            == compacted.values["messages"]
        )
        read = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "reopen"
        )
        assert "durable evidence" in read.content
        assert result["messages"][-1].id == "continued"


@pytest.mark.postgres
async def test_full_value_conversation_reopens_with_native_delta_schema(
    postgres_database,
    authorized_file_tools,
    monkeypatch,
):
    conninfo = _postgres_conninfo(postgres_database)
    config = {"configurable": {"thread_id": str(uuid4())}}
    project_id = str(uuid4())
    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        await saver.setup()
        old_agent = _legacy_agent(
            monkeypatch,
            checkpointer=saver,
            model=ScriptedToolChatModel(
                responses=[
                    _call(
                        "write_file",
                        {"file_path": "/scratch/legacy.md", "content": "old evidence"},
                        "write",
                    ),
                    AIMessage(content="Old answer.", id="old-answer"),
                ]
            ),
        )
        await old_agent.ainvoke(
            {"messages": [HumanMessage(content="Save the old evidence.", id="first")]},
            config,
            context=_pdf_chat_model_call_context(project_id=project_id),
        )
        old = await old_agent.aget_state(config)
        raw = await saver.aget_tuple(old.config)
        assert raw is not None
        for channel in ("messages", "files"):
            assert raw.checkpoint["channel_values"][channel] == old.values[channel]

    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        agent = create_test_pdf_chat_agent(
            checkpointer=saver,
            model=ScriptedToolChatModel(
                responses=[
                    _call("read_file", {"file_path": "/scratch/legacy.md"}, "legacy"),
                    AIMessage(content="Continued old conversation.", id="new-answer"),
                ]
            ),
        )
        assert (await agent.aget_state(old.config)).values == old.values
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content="Read the old evidence.", id="second")]},
            old.config,
            context=_pdf_chat_model_call_context(project_id=project_id),
        )
        assert (
            result["messages"][: len(old.values["messages"])] == old.values["messages"]
        )
        read = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "legacy"
        )
        assert "old evidence" in read.content
        assert result["messages"][-1].id == "new-answer"
        assert (await agent.aget_state(old.config)).values == old.values
        continued = await agent.aget_state(config)
        raw = await saver.aget_tuple(continued.config)
        assert raw is not None
        assert "messages" not in raw.checkpoint["channel_values"]


async def test_incremental_delta_serialized_payload_is_materially_smaller(
    monkeypatch, record_property
):
    sizes = {}
    final_values = []
    for schema in ("full_value", "delta"):
        saver = InMemorySaver()
        model = ScriptedToolChatModel(responses=[AIMessage(content="Unused")])
        agent = (
            _legacy_agent(monkeypatch, model=model, checkpointer=saver)
            if schema == "full_value"
            else create_test_pdf_chat_agent(model=model, checkpointer=saver)
        )
        config = {"configurable": {"thread_id": str(uuid4())}}
        # Cross the framework's default periodic snapshot boundary. Each update
        # adds two messages and one file, without resetting channels or cadence.
        for index in range(64):
            config = await agent.aupdate_state(
                config,
                {
                    "messages": [
                        HumanMessage(
                            content=f"Question {index}: " + "x" * 1024, id=f"h{index}"
                        ),
                        AIMessage(
                            content=f"Answer {index}: " + "y" * 1024, id=f"a{index}"
                        ),
                    ],
                    "files": {
                        f"/scratch/{index}.md": {
                            "content": "z" * 2048,
                            "encoding": "utf-8",
                        }
                    },
                },
                as_node="model",
            )
        final_values.append((await agent.aget_state(config)).values)
        # Count the bytes actually serialized by the framework saver, including
        # checkpoints/metadata, channel blobs, and pending writes. No estimates
        # from Python object size or timing-sensitive performance assertions.
        sizes[schema] = {
            "checkpoints": sum(
                len(checkpoint[1]) + len(metadata[1])
                for namespaces in saver.storage.values()
                for checkpoints in namespaces.values()
                for checkpoint, metadata, _ in checkpoints.values()
            ),
            "blobs": sum(len(blob[1]) for blob in saver.blobs.values()),
            "writes": sum(
                len(value[1])
                for writes in saver.writes.values()
                for _, _, value, _ in writes.values()
            ),
        }
    assert final_values[0] == final_values[1]
    record_property("serialized_checkpoint_bytes", sizes)
    print(f"Serialized checkpoint payload bytes: {sizes}")
    assert sum(sizes["delta"].values()) < sum(sizes["full_value"].values()) * 0.3
