from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Literal
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.assistant_metadata import assistant_metadata_from_storage
from app.chat.context.turn_context_snapshot import TurnContextSnapshot
from app.llm_registry.provenance import (
    ModelExecutionRef,
    annotate_model_response_message,
    model_execution_refs_from_checkpoint_messages,
)
from tests.app.chat_message_test_support import list_persisted_chat_messages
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
    def __init__(self) -> None:
        self.messages: list[object] | None = None
        self.model_ref_reads: list[tuple[UUID, CanonicalCheckpointRef, UUID]] = []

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

    async def model_execution_refs_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
        human_message_id: UUID,
    ) -> tuple[ModelExecutionRef, ...]:
        self.model_ref_reads.append((thread_id, ref, human_message_id))
        assert self.messages is not None
        return model_execution_refs_from_checkpoint_messages(
            self.messages,
            after_human_message_id=human_message_id,
        )


class _ToolAgent:
    def __init__(
        self,
        status: Literal["success", "error"],
        checkpoint_history: _CompletedCheckpointHistory,
    ) -> None:
        self.status = status
        self.checkpoint_history = checkpoint_history

    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del config, stream_mode, version
        execution_ref = context["agentRuntimeOverride"].execution_ref
        assert isinstance(execution_ref, ModelExecutionRef)
        tool_call = annotate_model_response_message(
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
            ),
            execution_ref,
        )
        assert isinstance(tool_call, AIMessage)
        yield {
            "type": "updates",
            "data": {"agent": {"messages": [tool_call]}},
        }
        tool_result = ToolMessage(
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
        yield {
            "type": "updates",
            "data": {"tools": {"messages": [tool_result]}},
        }
        final_message = annotate_model_response_message(
            AIMessage(content="Done."),
            execution_ref,
        )
        self.checkpoint_history.messages = [
            *agent_input["messages"],
            tool_call,
            tool_result,
            final_message,
        ]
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
    session_factory: async_sessionmaker[AsyncSession],
    status: Literal["success", "error"],
    expected_completion: dict,
) -> None:
    checkpoint_history = _CompletedCheckpointHistory()
    app.state.pdf_chat_agent = _ToolAgent(status, checkpoint_history)
    app.state.pdf_chat_checkpoint_history = checkpoint_history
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

    async with session_factory() as session:
        persisted = await list_persisted_chat_messages(
            session,
            UUID(thread["id"]),
            include_turn_context=True,
        )
        persisted_human, persisted_assistant = persisted
        assert persisted_human.turn_context_json is not None
        assert persisted_assistant.metadata_json is not None
        admitted = TurnContextSnapshot.from_metadata(
            persisted_human.turn_context_json
        ).requested_model_route
        assistant_metadata = assistant_metadata_from_storage(
            persisted_assistant.metadata_json,
            message_id=persisted_assistant.id,
        )

    assert admitted is not None
    assert assistant_metadata.canonical_checkpoint is not None
    assert assistant_metadata.model_route is not None
    assert checkpoint_history.messages is not None
    checkpoint_refs = model_execution_refs_from_checkpoint_messages(
        checkpoint_history.messages,
        after_human_message_id=persisted_human.id,
    )
    assert checkpoint_refs == (admitted, admitted)
    assert assistant_metadata.model_route.requested == admitted
    assert assistant_metadata.model_route.actual == (admitted,)
    assert checkpoint_history.model_ref_reads == [
        (
            UUID(thread["id"]),
            assistant_metadata.canonical_checkpoint,
            persisted_human.id,
        )
    ]
