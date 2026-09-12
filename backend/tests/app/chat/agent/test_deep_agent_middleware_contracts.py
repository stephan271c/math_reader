"""Production graph regressions for reused parent and delegated middleware."""

import asyncio
import json
from uuid import uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.pdf_chat import FixedPdfChatModelResolver, _compile_pdf_chat_agent
from app.chat.agent.tool_call_safety import REPEATED_TOOL_CALL_STOP_MESSAGE
from app.chat.streaming.tool_parts import tool_data_chunks, tool_output_result
from app.core.config import get_settings
from app.db.session import get_session_factory
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
)


@pytest.fixture(autouse=True)
def allow_tools(monkeypatch):
    async def authorized(tools, **kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorized,
    )


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _agent(model, tools, middleware=()):
    return _compile_pdf_chat_agent(
        model_resolver=FixedPdfChatModelResolver(model),
        checkpointer=create_memory_checkpointer(),
        session_factory=get_session_factory(),
        settings=get_settings(),
        tools=tools,
        middleware=middleware,
    )


async def _invoke(agent):
    return await agent.ainvoke(
        {"messages": [HumanMessage(content="parent")]},
        {"configurable": {"thread_id": str(uuid4())}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )


@pytest.mark.parametrize("delegated", [False, True], ids=["parent", "child"])
async def test_large_structured_search_retains_content_and_citations(delegated):
    sources, entries = [], []
    for source in ("stacks", "wikipedia"):
        results = []
        for index in range(5):
            reference = f"{source}:result-{index}"
            source_ref = f"ext-{source}-{index}"
            text = (f"Exact {source} evidence {index}. " * 500)[:9_000]
            results.append(
                {
                    "source": source,
                    "reference": reference,
                    "title": reference,
                    "text": text,
                    "source_ref": source_ref,
                }
            )
            entries.append(
                {
                    "source": source,
                    "article_id": reference,
                    "upstream_source_key": reference,
                    "title": reference,
                    "canonical_url": f"https://example.org/{reference}",
                    "section_label_or_tag": None,
                    "exact_model_visible_text": text,
                    "canonical_text": text,
                    "display_markdown": text,
                    "result_kind": "search",
                    "source_ref": source_ref,
                    "start_offset": 0,
                    "end_offset": len(text),
                    "canonical_source_length": len(text),
                }
            )
        sources.append({"source": source, "status": "success", "results": results})
    content = json.dumps({"sources": sources})
    assert len(content) > 80_000

    @tool(response_format="content_and_artifact")
    def search_external_sources(query: str, sources: list[str]) -> tuple[str, dict]:
        """Search supported sources for exact evidence."""
        return content, {"entries": entries}

    observed = []

    class ObserveSearch(AgentMiddleware):
        async def aafter_model(self, state, runtime):
            observed.extend(
                message
                for message in state["messages"]
                if isinstance(message, ToolMessage)
                and message.name == "search_external_sources"
            )

    responses = [
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search_external_sources",
                    {"query": "descent", "sources": ["stacks", "wikipedia"]},
                    "large-search",
                )
            ],
        ),
        AIMessage(content="Evidence inspected."),
    ]
    if delegated:
        responses.insert(
            0,
            AIMessage(
                content="",
                tool_calls=[
                    _call(
                        "task",
                        {"description": "child", "subagent_type": "general-purpose"},
                        "delegate",
                    )
                ],
            ),
        )
        responses.append(AIMessage(content="Done."))
    await _invoke(
        _agent(
            ScriptedToolChatModel(responses=responses),
            [search_external_sources],
            [ObserveSearch()],
        )
    )

    (message,) = observed
    projected = tool_output_result(message)
    (chunk,) = tool_data_chunks(message.tool_call_id, projected)
    assert message.content == content
    assert message.artifact == {"entries": entries}
    assert [entry.exact_model_visible_text for entry in chunk.data.entries] == [
        entry["exact_model_visible_text"] for entry in entries
    ]
    assert [entry.source_ref for entry in chunk.data.entries] == [
        entry["source_ref"] for entry in entries
    ]


class DelegatingModel(BaseChatModel):
    """Control child model boundaries without provider requests or timing races."""

    scenario: str
    barrier: asyncio.Barrier
    repeated_twice: asyncio.Event
    sibling_finished: asyncio.Event

    @property
    def _llm_type(self):
        return "controlled-delegation"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, **kwargs):
        raise AssertionError("Graph must use the asynchronous model")

    async def _agenerate(self, messages, **kwargs):
        description = next(
            message.content for message in messages if isinstance(message, HumanMessage)
        )
        outputs = [message for message in messages if isinstance(message, ToolMessage)]
        if description == "parent":
            children = (
                ("one", "two", "three")
                if self.scenario == "single"
                else ("repeater", "finisher")
            )
            response = (
                AIMessage(content="Parent finished.")
                if outputs
                else AIMessage(
                    content="",
                    tool_calls=[
                        _call(
                            "task",
                            {"description": child, "subagent_type": "general-purpose"},
                            child,
                        )
                        for child in children
                    ],
                )
            )
        elif self.scenario == "single":
            if not outputs:
                await self.barrier.wait()
            response = (
                AIMessage(content=f"{description}: evidence inspected.")
                if outputs
                else AIMessage(
                    content="",
                    tool_calls=[_call("evidence", {}, f"read-{description}")],
                )
            )
        elif description == "finisher":
            await self.repeated_twice.wait()
            response = AIMessage(content="Sibling finished.")
        else:
            if len(outputs) == 2:
                self.repeated_twice.set()
                await self.sibling_finished.wait()
            response = AIMessage(
                content="",
                tool_calls=[_call("evidence", {}, f"repeat-{len(outputs)}")],
            )
        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.mark.parametrize("scenario", ["single", "repetition"])
async def test_delegated_tool_windows_belong_to_each_invocation(scenario):
    calls = []

    @tool
    def evidence() -> str:
        """Read a fixed piece of evidence."""
        calls.append("read")
        return "Exact evidence."

    model = DelegatingModel(
        scenario=scenario,
        barrier=asyncio.Barrier(3),
        repeated_twice=asyncio.Event(),
        sibling_finished=asyncio.Event(),
    )

    class ObserveCompletion(AgentMiddleware):
        async def aafter_agent(self, state, runtime):
            if state["messages"][-1].content == "Sibling finished.":
                model.sibling_finished.set()

    result = await _invoke(_agent(model, [evidence], [ObserveCompletion()]))
    delegated = {
        message.tool_call_id: message.content
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == "task"
    }
    if scenario == "single":
        assert delegated == {
            name: f"{name}: evidence inspected." for name in ("one", "two", "three")
        }
        assert len(calls) == 3
    else:
        assert delegated["repeater"] == REPEATED_TOOL_CALL_STOP_MESSAGE
        assert delegated["finisher"] == "Sibling finished."
        assert len(calls) == 2


@pytest.mark.parametrize("delegated", [False, True], ids=["parent", "child"])
async def test_single_turn_tool_history_compacts_and_preserves_citations(delegated):
    from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
    from tests.app.chat.agent.test_delegated_context_accounting import _context
    from app.chat.agent.compaction import effective_compaction_messages

    payload = "Exact research evidence. " * 30_000
    tool_executions = []

    @tool(response_format="content_and_artifact")
    def large_research_result(query: str) -> tuple[str, dict]:
        """Return synthetic research evidence."""
        tool_executions.append(query)
        return payload, {"citation": "source-17"}

    snapshots = []

    class ObserveCompaction(AgentMiddleware):
        async def aafter_model(self, state, runtime):
            if state.get(SUMMARIZATION_EVENT_KEY) is not None:
                snapshots.append(dict(state))

    responses = [
        AIMessage(
            "",
            tool_calls=[
                _call("large_research_result", {"query": "evidence"}, "research")
            ],
        ),
        AIMessage("Research summary preserving source-17."),
        AIMessage("Evidence inspected."),
    ]
    if delegated:
        responses.insert(
            0,
            AIMessage(
                "",
                tool_calls=[
                    _call(
                        "task",
                        {
                            "description": "Research this topic",
                            "subagent_type": "general-purpose",
                        },
                        "delegate",
                    )
                ],
            ),
        )
        responses.append(AIMessage("Done."))
    model = ScriptedToolChatModel(responses=responses)
    agent = _agent(model, [large_research_result], [ObserveCompaction()])
    result = await agent.ainvoke(
        {"messages": [HumanMessage("Research this topic")]},
        {"configurable": {"thread_id": str(uuid4())}},
        context=_context(model, threshold=30_000),
    )
    assert result["messages"][-1].text == (
        "Done." if delegated else "Evidence inspected."
    )
    assert tool_executions == ["evidence"]
    assert snapshots
    state = snapshots[-1]
    event = state[SUMMARIZATION_EVENT_KEY]
    original = next(
        m
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "research"
    )
    assert original.content == payload
    assert original.artifact == {"citation": "source-17"}
    assert payload in state["files"][event["file_path"]]["content"]
    effective = effective_compaction_messages(state["messages"], event)
    assert not any(
        isinstance(m, ToolMessage) and m.content == payload for m in effective
    )
    assert any("source-17" in m.text for m in effective)
