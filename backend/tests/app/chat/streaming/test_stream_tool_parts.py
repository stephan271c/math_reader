from __future__ import annotations

import pytest
from langchain_core.messages import ToolMessage

from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    ToolOutputResult,
    ToolStepLedger,
    tool_output_result,
    tool_step_title,
)


def test_tool_step_ledger_tracks_each_tool_lifecycle_once() -> None:
    ledger = ToolStepLedger()

    assert ledger.owns_tool_call("call-list") is False
    started = ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
    )
    duplicate = ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
    )
    completed = ledger.complete_tool_call(
        "call-list",
        ToolOutputResult(
            status="success",
            output=[],
            tool_name="list_project_documents",
        ),
    )
    repeated_completion = ledger.complete_tool_call(
        "call-list",
        ToolOutputResult(
            status="success",
            output=[],
            tool_name="list_project_documents",
        ),
    )

    assert completed is True
    assert started is True
    assert duplicate is False
    assert repeated_completion is False
    assert ledger.owns_tool_call("call-list") is True
    assert ledger.is_completed("call-list") is True


def test_tool_step_ledger_missing_tool_call_id_raises() -> None:
    ledger = ToolStepLedger()

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "missing-call",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="read_file",
            ),
        )


def test_tool_step_ledger_rejects_output_for_different_registered_tool() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
    )

    with pytest.raises(ChatStreamArtifactContractError) as exc_info:
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="read_file",
            ),
        )

    error = str(exc_info.value)
    assert "call-list" in error
    assert "list_project_documents" in error
    assert "read_file" in error


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            ToolMessage(content="[]", tool_call_id="call-list"),
            id="missing",
        ),
        pytest.param(
            ToolMessage(content="[]", name="", tool_call_id="call-list"),
            id="empty",
        ),
    ],
)
def test_tool_output_result_rejects_missing_or_empty_tool_message_name(
    message: ToolMessage,
) -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool message for 'call-list' tool name must be a non-empty string",
    ):
        tool_output_result(message)


@pytest.mark.parametrize(
    ("tool_name", "expected_title"),
    [
        ("read_file", "Reading PDF markdown"),
        ("invalid_tool", "Tool error"),
    ],
)
def test_tool_step_title_describes_known_tools(
    tool_name: str,
    expected_title: str,
) -> None:
    assert tool_step_title(tool_name) == expected_title
