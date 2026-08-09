from __future__ import annotations

from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

import app.chat.agent.tool_call_safety as safety_module
from app.chat.agent.tool_call_safety import (
    INVALID_TOOL_NAME,
    REPEATED_TOOL_CALL_STOP_MESSAGE,
    PatchToolCallsMiddleware,
    RepeatedToolCallMiddleware,
    ToolCallNameRepairMiddleware,
    build_tool_call_safety_middleware,
    build_tool_call_safety_tools,
)


REGISTERED_TOOLS = {
    "list_project_documents",
    "retrieve_project_context",
    "statement_search",
    "read_file",
    INVALID_TOOL_NAME,
}


def test_tool_call_name_repair_leaves_valid_tool_name_unchanged() -> None:
    middleware = ToolCallNameRepairMiddleware(registered_tool_names=REGISTERED_TOOLS)
    message = _ai_tool_call("read_file", {"offset": 2}, "call-read")

    result = middleware.after_model({"messages": [message]}, runtime=None)

    assert result is None


def test_tool_call_name_repair_repairs_uppercase_name() -> None:
    middleware = ToolCallNameRepairMiddleware(registered_tool_names=REGISTERED_TOOLS)
    message = _ai_tool_call("READ_FILE", {"offset": 2}, "call-read")

    result = middleware.after_model({"messages": [message]}, runtime=None)

    repaired = _single_repaired_message(result)
    assert repaired.tool_calls[0]["name"] == "read_file"
    assert repaired.tool_calls[0]["args"] == {"offset": 2}
    assert repaired.tool_calls[0]["id"] == "call-read"


def test_tool_call_name_repair_repairs_normalized_name() -> None:
    middleware = ToolCallNameRepairMiddleware(registered_tool_names=REGISTERED_TOOLS)
    message = _ai_tool_call(
        "retrieve-project-context",
        {"query": "theorem"},
        "call-retrieve",
    )

    result = middleware.after_model({"messages": [message]}, runtime=None)

    repaired = _single_repaired_message(result)
    assert repaired.tool_calls[0]["name"] == "retrieve_project_context"
    assert repaired.tool_calls[0]["args"] == {"query": "theorem"}
    assert repaired.tool_calls[0]["id"] == "call-retrieve"


def test_tool_call_name_repair_routes_unknown_tool_to_invalid_tool() -> None:
    middleware = ToolCallNameRepairMiddleware(registered_tool_names=REGISTERED_TOOLS)
    message = _ai_tool_call("bad_tool", {"x": 1}, "call-bad")

    result = middleware.after_model({"messages": [message]}, runtime=None)

    repaired = _single_repaired_message(result)
    assert repaired.tool_calls[0]["name"] == INVALID_TOOL_NAME
    assert repaired.tool_calls[0]["id"] == "call-bad"
    assert repaired.tool_calls[0]["args"]["tool"] == "bad_tool"
    assert "bad_tool" in repaired.tool_calls[0]["args"]["error"]
    assert "read_file" in repaired.tool_calls[0]["args"]["error"]


def test_tool_call_name_repair_ignores_non_ai_latest_message() -> None:
    middleware = ToolCallNameRepairMiddleware(registered_tool_names=REGISTERED_TOOLS)

    result = middleware.after_model(
        {"messages": [HumanMessage(content="hello")]},
        runtime=None,
    )

    assert result is None


def test_invalid_tool_returns_corrective_message() -> None:
    invalid_tool = build_tool_call_safety_tools(
        available_tool_names={
            "custom_lookup",
            "read_file",
            INVALID_TOOL_NAME,
        }
    )[0]

    assert isinstance(invalid_tool, BaseTool)
    result = invalid_tool.invoke({"tool": "bad_tool", "error": "nope"})

    assert "bad_tool" in result
    assert "nope" in result
    assert "custom_lookup" in result
    assert "read_file" in result
    assert INVALID_TOOL_NAME not in result


def test_repeated_tool_call_requires_active_langgraph_config(monkeypatch) -> None:
    config_error = RuntimeError("outside configured run")

    def missing_config() -> Any:
        raise config_error

    monkeypatch.setattr(safety_module, "get_config", missing_config)

    with pytest.raises(
        RuntimeError,
        match="requires an active LangGraph run config",
    ) as exc_info:
        _record_repeated_call(RepeatedToolCallMiddleware(), _repeated_call())

    assert exc_info.value.__cause__ is config_error


def test_repeated_tool_call_does_not_hide_unexpected_config_errors(
    monkeypatch,
) -> None:
    config_error = ValueError("invalid context variable")

    def invalid_config() -> Any:
        raise config_error

    monkeypatch.setattr(safety_module, "get_config", invalid_config)

    with pytest.raises(ValueError) as exc_info:
        _record_repeated_call(RepeatedToolCallMiddleware(), _repeated_call())

    assert exc_info.value is config_error


@pytest.mark.parametrize("config", [None, []], ids=["none", "list"])
def test_repeated_tool_call_requires_config_mapping(
    monkeypatch,
    config: object,
) -> None:
    monkeypatch.setattr(safety_module, "get_config", lambda: config)

    with pytest.raises(RuntimeError, match="run config must be a mapping"):
        _record_repeated_call(RepeatedToolCallMiddleware(), _repeated_call())


@pytest.mark.parametrize(
    "config",
    [{}, {"configurable": []}],
    ids=["missing", "non-mapping"],
)
def test_repeated_tool_call_requires_configurable_mapping(
    monkeypatch,
    config: object,
) -> None:
    monkeypatch.setattr(safety_module, "get_config", lambda: config)

    with pytest.raises(RuntimeError, match="requires configurable mapping"):
        _record_repeated_call(RepeatedToolCallMiddleware(), _repeated_call())


@pytest.mark.parametrize(
    "configurable",
    [{}, {"thread_id": "   "}, {"thread_id": 42}],
    ids=["missing", "blank", "non-string"],
)
def test_repeated_tool_call_requires_nonblank_string_thread_id(
    monkeypatch,
    configurable: object,
) -> None:
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": configurable},
    )

    with pytest.raises(RuntimeError, match="requires a nonblank thread_id"):
        _record_repeated_call(RepeatedToolCallMiddleware(), _repeated_call())


def test_repeated_tool_call_triggers_after_three_identical_calls(monkeypatch) -> None:
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": {"thread_id": "thread-a"}},
    )
    middleware = RepeatedToolCallMiddleware(threshold=3)
    message = _ai_tool_call("read_file", {"offset": 1, "limit": 10}, "call-read")

    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    result = middleware.after_model({"messages": [message]}, runtime=None)

    stopped = _single_repaired_message(result)
    assert result["jump_to"] == "end"
    assert stopped.content == REPEATED_TOOL_CALL_STOP_MESSAGE
    assert stopped.tool_calls == []


def test_repeated_tool_call_allows_different_args(monkeypatch) -> None:
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": {"thread_id": "thread-a"}},
    )
    middleware = RepeatedToolCallMiddleware(threshold=3)

    messages = [
        _ai_tool_call("read_file", {"offset": 1}, "call-1"),
        _ai_tool_call("read_file", {"offset": 2}, "call-2"),
        _ai_tool_call("read_file", {"offset": 1}, "call-3"),
    ]

    for message in messages:
        assert middleware.after_model({"messages": [message]}, runtime=None) is None


def test_repeated_tool_call_allows_different_tools(monkeypatch) -> None:
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": {"thread_id": "thread-a"}},
    )
    middleware = RepeatedToolCallMiddleware(threshold=3)

    messages = [
        _ai_tool_call("read_file", {"offset": 1}, "call-1"),
        _ai_tool_call("retrieve_project_context", {"offset": 1}, "call-2"),
        _ai_tool_call("read_file", {"offset": 1}, "call-3"),
    ]

    for message in messages:
        assert middleware.after_model({"messages": [message]}, runtime=None) is None


def test_repeated_tool_call_canonicalizes_argument_key_order(monkeypatch) -> None:
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": {"thread_id": "thread-a"}},
    )
    middleware = RepeatedToolCallMiddleware(threshold=3)

    calls = [
        _ai_tool_call("read_file", {"offset": 1, "limit": 5}, "call-1"),
        _ai_tool_call("read_file", {"limit": 5, "offset": 1}, "call-2"),
        _ai_tool_call("read_file", {"offset": 1, "limit": 5}, "call-3"),
    ]

    assert middleware.after_model({"messages": [calls[0]]}, runtime=None) is None
    assert middleware.after_model({"messages": [calls[1]]}, runtime=None) is None
    result = middleware.after_model({"messages": [calls[2]]}, runtime=None)

    assert result["jump_to"] == "end"


def test_repeated_tool_call_state_is_thread_isolated(monkeypatch) -> None:
    current_thread = "thread-a"
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": {"thread_id": current_thread}},
    )
    middleware = RepeatedToolCallMiddleware(threshold=3)
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")

    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None

    current_thread = "thread-b"
    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None

    current_thread = "thread-a"
    result = middleware.after_model({"messages": [message]}, runtime=None)

    assert result["jump_to"] == "end"


def test_repeated_tool_call_before_agent_clears_stale_thread_window(
    monkeypatch,
) -> None:
    current_thread = "thread-a"
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": {"thread_id": current_thread}},
    )
    middleware = RepeatedToolCallMiddleware(threshold=3)
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")

    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None

    current_thread = "thread-b"
    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None

    current_thread = "thread-a"
    assert middleware.before_agent({"messages": []}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None

    current_thread = "thread-b"
    result = middleware.after_model({"messages": [message]}, runtime=None)
    assert result is not None
    assert result["jump_to"] == "end"


def test_repeated_tool_call_after_agent_cleans_thread_window(monkeypatch) -> None:
    monkeypatch.setattr(
        safety_module,
        "get_config",
        lambda: {"configurable": {"thread_id": "thread-a"}},
    )
    middleware = RepeatedToolCallMiddleware(threshold=3)
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")

    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_agent({"messages": []}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    result = middleware.after_model({"messages": [message]}, runtime=None)
    assert result is not None
    assert result["jump_to"] == "end"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_call_run_limit": 0},
        {"model_call_run_limit": -1},
        {"tool_call_run_limit": 0},
        {"tool_call_run_limit": -1},
    ],
)
def test_build_tool_call_safety_middleware_rejects_invalid_limits(
    kwargs: dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="must be at least 1"):
        build_tool_call_safety_middleware(
            registered_tool_names=REGISTERED_TOOLS,
            **kwargs,
        )


def test_patch_tool_calls_adds_tool_message_for_dangling_call() -> None:
    middleware = PatchToolCallsMiddleware()
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")

    result = middleware.before_agent({"messages": [message]}, runtime=None)

    assert result is not None
    patched_messages = result["messages"].value
    assert patched_messages[0] is message
    assert len(patched_messages) == 2
    patched_tool_message = patched_messages[1]
    assert isinstance(patched_tool_message, ToolMessage)
    assert patched_tool_message.name == "read_file"
    assert patched_tool_message.tool_call_id == "call-read"
    assert "cancelled" in str(patched_tool_message.content)


def test_patch_tool_calls_does_not_duplicate_existing_tool_message() -> None:
    middleware = PatchToolCallsMiddleware()
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")
    tool_message = ToolMessage(
        content="done",
        name="read_file",
        tool_call_id="call-read",
    )

    result = middleware.before_agent(
        {"messages": [message, tool_message]},
        runtime=None,
    )

    assert result is None


def test_patch_tool_calls_keeps_duplicate_ids_positional() -> None:
    middleware = PatchToolCallsMiddleware()
    first_call = _ai_tool_call("read_file", {"offset": 1}, "duplicate-id")
    first_result = ToolMessage(
        content="first call done",
        name="read_file",
        tool_call_id="duplicate-id",
    )
    repeated_call = _ai_tool_call("read_file", {"offset": 2}, "duplicate-id")

    result = middleware.before_agent(
        {"messages": [first_call, first_result, repeated_call]},
        runtime=None,
    )

    assert result is not None
    patched_messages = result["messages"].value
    assert patched_messages[:3] == [first_call, first_result, repeated_call]
    assert len(patched_messages) == 4
    synthetic_result = patched_messages[-1]
    assert isinstance(synthetic_result, ToolMessage)
    assert synthetic_result.tool_call_id == "duplicate-id"
    assert "cancelled" in str(synthetic_result.content)


def test_patch_tool_calls_preserves_call_and_message_insertion_order() -> None:
    middleware = PatchToolCallsMiddleware()
    ai_message = AIMessage(
        content="",
        tool_calls=[
            _tool_call("first", "call-first"),
            _tool_call("completed", "call-completed"),
            _tool_call("third", "call-third"),
        ],
    )
    completed_result = ToolMessage(
        content="done",
        name="completed",
        tool_call_id="call-completed",
    )

    result = middleware.before_agent(
        {"messages": [ai_message, completed_result]},
        runtime=None,
    )

    assert result is not None
    patched_messages = result["messages"].value
    assert patched_messages[0] is ai_message
    assert [message.tool_call_id for message in patched_messages[1:3]] == [
        "call-first",
        "call-third",
    ]
    assert patched_messages[3] is completed_result


def test_patch_tool_calls_skips_malformed_calls() -> None:
    middleware = PatchToolCallsMiddleware()
    message = AIMessage(content="")
    message.tool_calls = cast(
        Any,
        [
            {"name": "missing-id", "args": {}, "id": None},
            {"name": None, "args": {}, "id": "missing-name"},
            _tool_call("valid", "valid-id"),
        ],
    )

    result = middleware.before_agent({"messages": [message]}, runtime=None)

    assert result is not None
    patched_messages = result["messages"].value
    assert len(patched_messages) == 2
    synthetic_result = patched_messages[1]
    assert isinstance(synthetic_result, ToolMessage)
    assert synthetic_result.name == "valid"
    assert synthetic_result.tool_call_id == "valid-id"


async def test_patch_tool_calls_async_matches_sync_repair() -> None:
    middleware = PatchToolCallsMiddleware()
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")

    sync_result = middleware.before_agent({"messages": [message]}, runtime=None)
    async_result = await middleware.abefore_agent(
        {"messages": [message]},
        runtime=None,
    )

    assert sync_result == async_result


def test_patch_tool_calls_builds_one_lookup_for_large_tool_rich_history(
    monkeypatch,
) -> None:
    middleware = PatchToolCallsMiddleware()
    messages = []
    for index in range(500):
        messages.extend(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        _tool_call("completed", f"completed-{index}"),
                        _tool_call("interrupted", f"interrupted-{index}"),
                    ],
                ),
                ToolMessage(
                    content="done",
                    name="completed",
                    tool_call_id=f"completed-{index}",
                ),
            ]
        )

    lookup_calls = 0
    original_lookup = safety_module._last_tool_message_positions

    def count_lookup(history: list[object]) -> dict[str, int]:
        nonlocal lookup_calls
        lookup_calls += 1
        return original_lookup(history)

    monkeypatch.setattr(safety_module, "_last_tool_message_positions", count_lookup)

    result = middleware.before_agent({"messages": messages}, runtime=None)

    assert result is not None
    patched_messages = result["messages"].value
    assert lookup_calls == 1
    assert len(patched_messages) == 1_500
    synthetic_results = [
        message
        for message in patched_messages
        if isinstance(message, ToolMessage)
        and message.tool_call_id.startswith("interrupted-")
    ]
    assert [message.tool_call_id for message in synthetic_results] == [
        f"interrupted-{index}" for index in range(500)
    ]


def test_patch_tool_calls_ignores_empty_or_toolless_history() -> None:
    middleware = PatchToolCallsMiddleware()

    assert middleware.before_agent({"messages": []}, runtime=None) is None
    assert (
        middleware.before_agent(
            {"messages": [AIMessage(content="No tools.")]},
            runtime=None,
        )
        is None
    )


def _ai_tool_call(name: str, args: dict[str, object], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def _repeated_call() -> AIMessage:
    return _ai_tool_call("read_file", {"offset": 1}, "call-read")


def _record_repeated_call(
    middleware: RepeatedToolCallMiddleware,
    message: AIMessage,
) -> dict[str, object] | None:
    return middleware.after_model({"messages": [message]}, runtime=None)


def _tool_call(name: str, call_id: str) -> dict[str, object]:
    return {
        "name": name,
        "args": {},
        "id": call_id,
        "type": "tool_call",
    }


def _single_repaired_message(result: dict[str, object] | None) -> AIMessage:
    assert result is not None
    messages = result["messages"]
    assert isinstance(messages, list)
    assert len(messages) == 1
    message = messages[0]
    assert isinstance(message, AIMessage)
    return message
