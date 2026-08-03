from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Literal
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.agent.input_types import PdfTurnAgentInput
from tests.app.chat_streaming_helpers import (
    _create_chat_thread,
    _message_stream_part,
)


_READ_FILE_OUTPUT = {
    "document_id": "doc-1",
    "title": "Notes",
    "content_type": "ocr_markdown",
    "line_numbering": "1-indexed",
    "offset": 1,
    "limit": 10,
    "total_lines": 10,
    "start_line": 1,
    "end_line": 10,
    "has_more": False,
    "next_offset": None,
    "truncated_by": None,
    "text": "00001 | Notes",
}


class _CompletedCheckpointHistory:
    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        del thread_id
        return CanonicalCheckpointRef(
            checkpoint_id=f"completed:{assistant_run_id}",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_run_id,
        )


class _ToolAgent:
    def __init__(self, status: Literal["success", "error"]) -> None:
        self.status = status

    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, config, context, stream_mode, version
        yield {
            "type": "updates",
            "data": {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "read_file",
                                    "args": {"document_id": "doc-1"},
                                    "id": "call-read",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                }
            },
        }
        yield {
            "type": "updates",
            "data": {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=(
                                json.dumps(_READ_FILE_OUTPUT)
                                if self.status == "success"
                                else "Document OCR unavailable"
                            ),
                            name="read_file",
                            tool_call_id="call-read",
                            status=self.status,
                            artifact={"sources": []},
                        )
                    ]
                }
            },
        }
        yield _message_stream_part("Done.")


@pytest.mark.parametrize(
    ("status", "expected_completion"),
    [
        (
            "success",
            {"state": "output-available"},
        ),
        (
            "error",
            {
                "state": "output-error",
                "errorText": "Unable to complete this tool call.",
            },
        ),
    ],
)
async def test_retained_run_persists_completed_tool_state(
    client,
    app,
    status: Literal["success", "error"],
    expected_completion: dict,
) -> None:
    app.state.pdf_chat_agent = _ToolAgent(status)
    app.state.pdf_chat_checkpoint_history = _CompletedCheckpointHistory()
    project = (
        await client.post("/api/v1/projects", json={"name": f"Tool {status}"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    streamed = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "command": "submit",
            "text": "Use the PDF tool",
            "selections": [],
            "workspaceState": {
                "openDocumentIds": [],
                "activeDocumentId": None,
                "pageByDocumentId": {},
            },
        },
    )

    assert streamed.status_code == 200
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()["messages"]
    assert messages[0]["text"] == "Use the PDF tool"
    assert messages[1]["parts"][-1] == {
        "type": "text",
        "text": "Done.",
        "state": "done",
    }
    expected_ui_parts = [
        {"type": "step-start"},
        {
            "type": "tool-read_file",
            "toolCallId": "call-read",
            "input": {"summary": "Starting at line 1, up to 200 lines"},
            "title": "Reading PDF markdown",
            **expected_completion,
        },
    ]
    if status == "success":
        expected_ui_parts.extend(
            [
                {
                    "type": "data-read-file-result",
                    "id": "call-read",
                    "data": {
                        "document_title": "Notes",
                        "show_document_label": False,
                        "requested_offset": 1,
                        "requested_limit": 10,
                        "start_line": 1,
                        "end_line": 10,
                        "total_lines": 10,
                        "preview": "00001 | Notes",
                    },
                },
                {
                    "type": "data-rag-sources",
                    "id": "call-read",
                    "data": {"sources": []},
                },
            ]
        )
    expected_ui_parts.append({"type": "text", "text": "Done.", "state": "done"})
    assert messages[-1]["parts"] == expected_ui_parts
    assert "Document OCR unavailable" not in repr(messages[-1])
    assert all("output" not in part for part in messages[-1]["parts"])
