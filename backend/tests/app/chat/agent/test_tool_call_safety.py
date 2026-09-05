from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain.tools.tool_node import ToolCallRequest

import app.chat.agent.tool_call_safety as safety_module
from app.chat.agent.tool.errors import ModelToolUnavailableError
from app.chat.agent.tool_call_safety import (
    REPEATED_TOOL_CALL_STOP_MESSAGE,
    PatchToolCallsMiddleware,
    RecoverableToolErrorMiddleware,
    RepeatedToolCallMiddleware,
    build_tool_call_safety_middleware,
    canonicalize_pdf_chat_tool_calls,
)


def test_recoverable_guidance_preserves_exact_filename_whitespace() -> None:
    request = _tool_call_request(
        "retrieve_project_context", {"query": "descent", "scope": "project"}
    )
    guidance = (
        'Use read_source with {"source": "project", '
        '"reference": "Notes  on descent.pdf"}.'
    )

    def unavailable(_request):
        raise ModelToolUnavailableError(guidance)

    result = RecoverableToolErrorMiddleware().wrap_tool_call(request, unavailable)
    assert result.status == "error"
    assert result.content == guidance


@pytest.mark.parametrize(
    "tool_name, invalid_args, sentinel",
    [
        (
            "retrieve_project_context",
            {"query": "descent", "scope": "project", "private": "extra-secret"},
            "extra-secret",
        ),
        (
            "retrieve_project_context",
            {"query": {"private": "wrong-type-secret"}, "scope": "project"},
            "wrong-type-secret",
        ),
        (
            "read_source",
            {"source": "arxiv", "reference": {"private": "malformed-ref-secret"}},
            "malformed-ref-secret",
        ),
    ],
)
def test_recoverable_validation_logs_only_input_free_structure(
    caplog: pytest.LogCaptureFixture,
    tool_name: str,
    invalid_args: dict[str, object],
    sentinel: str,
) -> None:
    request = _tool_call_request(tool_name, invalid_args)

    with caplog.at_level("INFO", logger=safety_module.__name__):
        result = RecoverableToolErrorMiddleware().wrap_tool_call(
            request,
            lambda _request: pytest.fail("invalid arguments reached the tool"),
        )

    assert result.status == "error"
    expected_guidance = (
        "Invalid read_source arguments"
        if tool_name == "read_source"
        else f"Invalid arguments for {tool_name}"
    )
    assert expected_guidance in str(result.content)
    assert sentinel not in caplog.text
    assert repr(invalid_args) not in caplog.text
    assert "validation errors" in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_recoverable_exception_log_omits_private_chained_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    private_cause = RuntimeError(
        "credential-secret /private/path https://provider.example/private-body"
    )

    def unavailable(_request: ToolCallRequest) -> ToolMessage:
        raise ModelToolUnavailableError(
            "Use another available source."
        ) from private_cause

    with caplog.at_level("INFO", logger=safety_module.__name__):
        result = RecoverableToolErrorMiddleware().wrap_tool_call(
            _tool_call_request(
                "read_source",
                {"source": "project", "reference": "paper.pdf"},
            ),
            unavailable,
        )

    assert result.status == "error"
    assert result.content == "Use another available source."
    assert "ModelToolUnavailableError" in caplog.text
    assert "credential-secret" not in caplog.text
    assert "/private/path" not in caplog.text
    assert "provider.example" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_unexpected_tool_exception_still_propagates() -> None:
    defect = RuntimeError("implementation defect")

    def fail(_request: ToolCallRequest) -> ToolMessage:
        raise defect

    with pytest.raises(RuntimeError) as exc_info:
        RecoverableToolErrorMiddleware().wrap_tool_call(
            _tool_call_request(
                "read_source",
                {"source": "project", "reference": "paper.pdf"},
            ),
            fail,
        )

    assert exc_info.value is defect


def test_valid_tool_calls_retain_only_canonical_effective_arguments() -> None:
    message = AIMessage(
        content=[
            {
                "type": "function_call",
                "id": "provider-item",
                "call_id": "call-project",
                "name": "retrieve_project_context",
                "arguments": (
                    '{"query":"descent","scope":"project",'
                    '"document_id":"ignored-document"}'
                ),
            }
        ],
        additional_kwargs={
            "tool_calls": [
                {
                    "id": "call-project",
                    "type": "function",
                    "function": {
                        "name": "retrieve_project_context",
                        "arguments": (
                            '{"query":"descent","scope":"project",'
                            '"document_id":"ignored-document"}'
                        ),
                    },
                }
            ]
        },
        tool_calls=[
            {
                "name": "retrieve_project_context",
                "args": {
                    "query": "descent",
                    "scope": "project",
                    "document_id": "ignored-document",
                },
                "id": "call-project",
                "type": "tool_call",
            },
            {
                "name": "read_source",
                "args": {
                    "source": "project",
                    "reference": "paper.pdf",
                    "offset": 1,
                    "limit": 200,
                },
                "id": "call-read",
                "type": "tool_call",
            },
        ],
    )

    canonical = canonicalize_pdf_chat_tool_calls(message)

    assert canonical is not message
    assert canonical.tool_calls[0]["args"] == {
        "query": "descent",
        "scope": "project",
    }
    assert canonical.tool_calls[1]["args"] == {
        "source": "project",
        "reference": "paper.pdf",
    }
    assert canonical.content[0]["arguments"] == '{"query":"descent","scope":"project"}'
    assert canonical.additional_kwargs["tool_calls"][0]["function"]["arguments"] == (
        '{"query":"descent","scope":"project"}'
    )
    assert message.tool_calls[0]["args"]["document_id"] == "ignored-document"


def test_invalid_and_unknown_tool_calls_remain_available_for_recovery() -> None:
    calls = [
        {
            "name": "retrieve_project_context",
            "args": {"query": "descent", "scope": "project", "limit": 3},
            "id": "call-invalid",
            "type": "tool_call",
        },
        {
            "name": "missing_tool",
            "args": {"private": "original"},
            "id": "call-unknown",
            "type": "tool_call",
        },
    ]
    message = AIMessage(content="", tool_calls=calls)  # type: ignore[arg-type]

    canonical = canonicalize_pdf_chat_tool_calls(message)

    assert canonical is message
    assert canonical.tool_calls == calls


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
    message = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1, "limit": 10},
        "call-read",
    )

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
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "offset": 1},
            "call-1",
        ),
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "offset": 2},
            "call-2",
        ),
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "offset": 1},
            "call-3",
        ),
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
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "offset": 1},
            "call-1",
        ),
        _ai_tool_call("retrieve_project_context", {"offset": 1}, "call-2"),
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "offset": 1},
            "call-3",
        ),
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
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "offset": 1, "limit": 5},
            "call-1",
        ),
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "limit": 5, "offset": 1},
            "call-2",
        ),
        _ai_tool_call(
            "read_source",
            {"source": "project", "reference": "paper.pdf", "offset": 1, "limit": 5},
            "call-3",
        ),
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
    message = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "call-read",
    )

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
    message = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "call-read",
    )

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
    message = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "call-read",
    )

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
        {"tool_call_run_limit": 0},
    ],
)
def test_build_tool_call_safety_middleware_rejects_invalid_limits(
    kwargs: dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="must be at least 1"):
        build_tool_call_safety_middleware(
            **kwargs,
        )


def test_patch_tool_calls_adds_tool_message_for_dangling_call() -> None:
    middleware = PatchToolCallsMiddleware()
    message = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "call-read",
    )

    result = middleware.before_agent({"messages": [message]}, runtime=None)

    assert result is not None
    patched_messages = result["messages"].value
    assert patched_messages[0] is message
    assert len(patched_messages) == 2
    patched_tool_message = patched_messages[1]
    assert isinstance(patched_tool_message, ToolMessage)
    assert patched_tool_message.name == "read_source"
    assert patched_tool_message.tool_call_id == "call-read"
    assert "cancelled" in str(patched_tool_message.content)


def test_patch_tool_calls_does_not_duplicate_existing_tool_message() -> None:
    middleware = PatchToolCallsMiddleware()
    message = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "call-read",
    )
    tool_message = ToolMessage(
        content="done",
        name="read_source",
        tool_call_id="call-read",
    )

    result = middleware.before_agent(
        {"messages": [message, tool_message]},
        runtime=None,
    )

    assert result is None


def test_patch_tool_calls_keeps_duplicate_ids_positional() -> None:
    middleware = PatchToolCallsMiddleware()
    first_call = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "duplicate-id",
    )
    first_result = ToolMessage(
        content="first call done",
        name="read_source",
        tool_call_id="duplicate-id",
    )
    repeated_call = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 2},
        "duplicate-id",
    )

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
    message = _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "call-read",
    )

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


def _tool_call_request(
    name: str,
    args: dict[str, object],
    *,
    authorized_names: tuple[str, ...] = (),
) -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={
            "name": name,
            "args": args,
            "id": f"call-{name}",
            "type": "tool_call",
        },
        tool=cast(Any, object()),
        state={},
        runtime=cast(
            Any,
            SimpleNamespace(
                context={"authorizedModelToolNames": authorized_names},
            ),
        ),
    )


def _repeated_call() -> AIMessage:
    return _ai_tool_call(
        "read_source",
        {"source": "project", "reference": "paper.pdf", "offset": 1},
        "call-read",
    )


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
