from __future__ import annotations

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


def test_repeated_tool_call_triggers_after_three_identical_calls(monkeypatch) -> None:
    monkeypatch.setattr(safety_module, "_thread_id", lambda: "thread-a")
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
    monkeypatch.setattr(safety_module, "_thread_id", lambda: "thread-a")
    middleware = RepeatedToolCallMiddleware(threshold=3)

    messages = [
        _ai_tool_call("read_file", {"offset": 1}, "call-1"),
        _ai_tool_call("read_file", {"offset": 2}, "call-2"),
        _ai_tool_call("read_file", {"offset": 1}, "call-3"),
    ]

    for message in messages:
        assert middleware.after_model({"messages": [message]}, runtime=None) is None


def test_repeated_tool_call_allows_different_tools(monkeypatch) -> None:
    monkeypatch.setattr(safety_module, "_thread_id", lambda: "thread-a")
    middleware = RepeatedToolCallMiddleware(threshold=3)

    messages = [
        _ai_tool_call("read_file", {"offset": 1}, "call-1"),
        _ai_tool_call("retrieve_project_context", {"offset": 1}, "call-2"),
        _ai_tool_call("read_file", {"offset": 1}, "call-3"),
    ]

    for message in messages:
        assert middleware.after_model({"messages": [message]}, runtime=None) is None


def test_repeated_tool_call_canonicalizes_argument_key_order(monkeypatch) -> None:
    monkeypatch.setattr(safety_module, "_thread_id", lambda: "thread-a")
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
    monkeypatch.setattr(safety_module, "_thread_id", lambda: current_thread)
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
    monkeypatch.setattr(safety_module, "_thread_id", lambda: "thread-a")
    middleware = RepeatedToolCallMiddleware(threshold=3)
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")

    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert "thread-a" in middleware._windows

    result = middleware.before_agent({"messages": []}, runtime=None)

    assert result is None
    assert "thread-a" not in middleware._windows


def test_repeated_tool_call_after_agent_cleans_thread_window(monkeypatch) -> None:
    monkeypatch.setattr(safety_module, "_thread_id", lambda: "thread-a")
    middleware = RepeatedToolCallMiddleware(threshold=3)
    message = _ai_tool_call("read_file", {"offset": 1}, "call-read")

    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert middleware.after_model({"messages": [message]}, runtime=None) is None
    assert "thread-a" in middleware._windows

    result = middleware.after_agent({"messages": []}, runtime=None)

    assert result is None
    assert "thread-a" not in middleware._windows


def test_build_tool_call_safety_middleware_includes_default_stack() -> None:
    middleware = build_tool_call_safety_middleware(
        registered_tool_names=REGISTERED_TOOLS
    )

    names = [item.__class__.__name__ for item in middleware]
    assert names == [
        "HideSafetyToolsMiddleware",
        "ModelCallLimitMiddleware",
        "ToolCallLimitMiddleware",
        "PatchToolCallsMiddleware",
        "RepeatedToolCallMiddleware",
        "ToolCallNameRepairMiddleware",
    ]


def test_build_tool_call_safety_middleware_can_disable_model_limit() -> None:
    middleware = build_tool_call_safety_middleware(
        registered_tool_names=REGISTERED_TOOLS,
        model_call_run_limit=None,
    )

    names = [item.__class__.__name__ for item in middleware]
    assert "ModelCallLimitMiddleware" not in names
    assert "ToolCallLimitMiddleware" in names


def test_build_tool_call_safety_middleware_can_disable_tool_limit() -> None:
    middleware = build_tool_call_safety_middleware(
        registered_tool_names=REGISTERED_TOOLS,
        tool_call_run_limit=None,
    )

    names = [item.__class__.__name__ for item in middleware]
    assert "ModelCallLimitMiddleware" in names
    assert "ToolCallLimitMiddleware" not in names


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
    with pytest.raises(ValueError, match="must be at least 1, or None to disable"):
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


def _single_repaired_message(result: dict[str, object] | None) -> AIMessage:
    assert result is not None
    messages = result["messages"]
    assert isinstance(messages, list)
    assert len(messages) == 1
    message = messages[0]
    assert isinstance(message, AIMessage)
    return message
