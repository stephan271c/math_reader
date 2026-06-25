from __future__ import annotations

import pytest
from langchain_core.messages import ToolMessage

from app.chat.context.message_metadata_types import PersistedUiPart
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    ToolOutputResult,
    ToolStepLedger,
    tool_output_result,
)


def _ledger_with_corrupt_state(
    *,
    parts: list[PersistedUiPart],
    part_indexes_by_call_id: dict[str, int],
    completed_call_ids: set[str] | None = None,
) -> ToolStepLedger:
    ledger = ToolStepLedger()
    ledger._parts.extend(parts)
    ledger._part_indexes_by_call_id.update(part_indexes_by_call_id)
    for tool_call_id in part_indexes_by_call_id:
        ledger._steps[tool_call_id] = object()
    if completed_call_ids is not None:
        ledger._completed_call_ids.update(completed_call_ids)
    return ledger


def test_tool_step_ledger_adds_tool_input_part() -> None:
    ledger = ToolStepLedger()

    started = ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={"limit": 5},
        title="Listing documents",
    )

    assert started is True
    assert ledger.persisted_parts() == [
        {"type": "step-start"},
        {
            "type": "tool-list_project_documents",
            "toolCallId": "call-list",
            "state": "input-available",
            "input": {"limit": 5},
            "title": "Listing documents",
        },
    ]


def test_tool_step_ledger_parts_are_detached_snapshots() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={"filters": {"limit": 5}},
        title="Listing documents",
    )

    parts_snapshot = ledger.parts
    persisted_snapshot = ledger.persisted_parts()

    parts_snapshot[1]["toolCallId"] = "mutated"
    parts_snapshot[1]["input"]["filters"]["limit"] = 99
    persisted_snapshot.append({"type": "step-start"})
    persisted_snapshot[1]["state"] = "output-error"

    assert ledger.persisted_parts() == [
        {"type": "step-start"},
        {
            "type": "tool-list_project_documents",
            "toolCallId": "call-list",
            "state": "input-available",
            "input": {"filters": {"limit": 5}},
            "title": "Listing documents",
        },
    ]


def test_tool_step_ledger_copies_tool_input_when_persisting() -> None:
    ledger = ToolStepLedger()
    tool_input = {"filters": {"limit": 5}}

    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input=tool_input,
        title="Listing documents",
    )
    tool_input["filters"]["limit"] = 99

    assert ledger.persisted_parts()[1]["input"] == {"filters": {"limit": 5}}


def test_tool_step_ledger_applies_successful_tool_output() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )

    completed = ledger.complete_tool_call(
        "call-list",
        ToolOutputResult(
            status="success",
            output=[],
            tool_name="list_project_documents",
        ),
    )

    assert completed is True
    assert ledger.persisted_parts()[1] == {
        "type": "tool-list_project_documents",
        "toolCallId": "call-list",
        "state": "output-available",
        "input": {},
        "title": "Listing documents",
        "output": [],
    }


def test_tool_step_ledger_copies_success_output_when_persisting() -> None:
    ledger = ToolStepLedger()
    output = [{"document_id": "doc-1", "scores": {"rank": 1}}]
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )

    ledger.complete_tool_call(
        "call-list",
        ToolOutputResult(
            status="success",
            output=output,
            tool_name="list_project_documents",
        ),
    )
    output[0]["scores"]["rank"] = 99

    assert ledger.persisted_parts()[1]["output"] == [
        {"document_id": "doc-1", "scores": {"rank": 1}}
    ]


def test_tool_step_ledger_applies_error_tool_output() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-read",
        tool_name="read_file",
        tool_input={"document_id": "doc-1"},
        title="Reading PDF markdown",
    )

    ledger.complete_tool_call(
        "call-read",
        ToolOutputResult(
            status="error",
            output="Document OCR unavailable",
            tool_name="read_file",
            error_text="Document OCR unavailable",
        ),
    )

    assert ledger.persisted_parts()[1] == {
        "type": "tool-read_file",
        "toolCallId": "call-read",
        "state": "output-error",
        "input": {"document_id": "doc-1"},
        "title": "Reading PDF markdown",
        "errorText": "Document OCR unavailable",
    }


def test_tool_step_ledger_missing_tool_call_id_raises() -> None:
    ledger = ToolStepLedger()

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "missing-call",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_out_of_range_tool_index_raises() -> None:
    ledger = _ledger_with_corrupt_state(
        parts=[{"type": "step-start"}],
        part_indexes_by_call_id={"call-list": 99},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_non_tool_part_index_raises() -> None:
    ledger = _ledger_with_corrupt_state(
        parts=[{"type": "step-start"}],
        part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_wrong_type_with_matching_tool_call_id_raises() -> None:
    ledger = _ledger_with_corrupt_state(
        parts=[
            {
                "type": "data-rag-sources",
                "id": "call-list",
                "toolCallId": "call-list",
                "data": {},
            }
        ],
        part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="call-list.*data-rag-sources",
    ):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_wrong_tool_part_type_with_matching_tool_call_id_raises() -> (
    None
):
    persisted_part = {
        "type": "tool-read_file",
        "toolCallId": "call-list",
        "state": "output-available",
        "input": {"document_id": "doc-1"},
        "title": "Reading PDF markdown",
        "output": "old output",
    }
    ledger = _ledger_with_corrupt_state(
        parts=[persisted_part.copy()],
        part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(ChatStreamArtifactContractError) as exc_info:
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )

    error = str(exc_info.value)
    assert "call-list" in error
    assert "tool-list_project_documents" in error
    assert "tool-read_file" in error
    assert ledger.persisted_parts()[0] == persisted_part


def test_tool_step_ledger_stream_tool_chunk_with_matching_tool_call_id_raises() -> None:
    ledger = _ledger_with_corrupt_state(
        parts=[
            {
                "type": "tool-input-available",
                "toolCallId": "call-list",
                "toolName": "list_project_documents",
                "input": {},
                "title": "Listing documents",
            }
        ],
        part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="call-list.*tool-input-available",
    ):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_mismatched_tool_call_id_raises() -> None:
    ledger = _ledger_with_corrupt_state(
        parts=[
            {
                "type": "tool-list_project_documents",
                "toolCallId": "other-call",
                "state": "input-available",
                "input": {},
                "title": "Listing documents",
            }
        ],
        part_indexes_by_call_id={"call-list": 0},
    )

    with pytest.raises(ChatStreamArtifactContractError):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(
                status="success",
                output=[],
                tool_name="list_project_documents",
            ),
        )


def test_tool_step_ledger_empty_tool_output_name_raises() -> None:
    ledger = ToolStepLedger()
    ledger.start_tool_call(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )

    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool output for 'call-list' tool name must be a non-empty string",
    ):
        ledger.complete_tool_call(
            "call-list",
            ToolOutputResult(status="success", output=[], tool_name=""),
        )


def test_tool_output_result_rejects_missing_tool_message_name() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool message for 'call-list' tool name must be a non-empty string",
    ):
        tool_output_result(ToolMessage(content="[]", tool_call_id="call-list"))


def test_tool_output_result_rejects_empty_tool_message_name() -> None:
    with pytest.raises(
        ChatStreamArtifactContractError,
        match="Tool message for 'call-list' tool name must be a non-empty string",
    ):
        tool_output_result(ToolMessage(content="[]", name="", tool_call_id="call-list"))
