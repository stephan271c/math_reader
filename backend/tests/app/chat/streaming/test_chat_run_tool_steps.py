from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Literal
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.tool.read_file import DOCUMENT_TEXT_UNAVAILABLE_MESSAGE
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.assistant_metadata import assistant_metadata_from_storage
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


_READ_SOURCE_OUTPUT = {
    "source": "project",
    "title": "Notes",
    "next_offset": None,
    "text": "Notes",
}
_READ_SOURCE_ARTIFACT = {
    "kind": "project",
    "documentId": "doc-1",
    "title": "Notes",
    "requestedOffset": 1,
    "effectiveLimit": 200,
    "totalLines": 1,
    "startLine": 1,
    "endLine": 1,
    "truncatedBy": None,
    "source": None,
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
        self.seeded_inputs: dict[str, PdfTurnAgentInput] = {}

    async def aseed_turn_input(
        self,
        agent_input: PdfTurnAgentInput,
        config: dict,
    ) -> dict:
        checkpoint_id = str(uuid4())
        self.seeded_inputs[checkpoint_id] = agent_input
        stored = {**config, "configurable": dict(config["configurable"])}
        stored["configurable"]["checkpoint_id"] = checkpoint_id
        return stored

    async def astream(
        self,
        agent_input: PdfTurnAgentInput | None,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del stream_mode, version
        if agent_input is None:
            agent_input = self.seeded_inputs[config["configurable"]["checkpoint_id"]]
        execution_ref = context["agentRuntimeOverride"].execution_ref
        assert isinstance(execution_ref, ModelExecutionRef)
        tool_call = annotate_model_response_message(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_source",
                        "args": {"source": "project", "reference": "notes.pdf"},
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
                json.dumps(_READ_SOURCE_OUTPUT)
                if self.status == "success"
                else DOCUMENT_TEXT_UNAVAILABLE_MESSAGE
            ),
            name="read_source",
            tool_call_id="call-read",
            status=self.status,
            artifact=_READ_SOURCE_ARTIFACT if self.status == "success" else None,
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
                "errorText": DOCUMENT_TEXT_UNAVAILABLE_MESSAGE,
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
    assert messages[0]["parts"] == [
        {
            "id": f"part-{messages[0]['id']}-0",
            "type": "text",
            "text": "Use the PDF tool",
            "state": "done",
        }
    ]
    assert messages[1]["parts"][-1] == {
        "id": f"part-{messages[1]['id']}-{2 if status == 'success' else 1}",
        "type": "text",
        "text": "Done.",
        "state": "done",
    }
    expected_ui_parts = [
        {
            "id": f"part-{messages[1]['id']}-0",
            "type": "tool-read_source",
            "toolCallId": "call-read",
            "input": {
                "summary": "notes.pdf (project), starting at line 1, up to 200 lines"
            },
            "title": "Reading source",
            **expected_completion,
        },
    ]
    if status == "success":
        expected_ui_parts.extend(
            [
                {
                    "type": "data-read-file-result",
                    "id": f"part-{messages[1]['id']}-1",
                    "data": {
                        "toolCallId": "call-read",
                        "document_title": "Notes",
                        "show_document_label": False,
                        "requested_offset": 1,
                        "effective_limit": 200,
                        "start_line": 1,
                        "end_line": 1,
                        "total_lines": 1,
                        "preview": "Notes",
                        "source": None,
                    },
                },
            ]
        )
    expected_ui_parts.append(
        {
            "id": f"part-{messages[1]['id']}-{len(expected_ui_parts)}",
            "type": "text",
            "text": "Done.",
            "state": "done",
        }
    )
    assert messages[-1]["parts"] == expected_ui_parts
    if status == "error":
        assert (
            messages[-1]["parts"][0]["errorText"] == DOCUMENT_TEXT_UNAVAILABLE_MESSAGE
        )
    assert all("output" not in part for part in messages[-1]["parts"])

    async with session_factory() as session:
        persisted = await list_persisted_chat_messages(
            session,
            UUID(thread["id"]),
            include_turn_context=True,
        )
        persisted_human, persisted_assistant = persisted
        assert persisted_human.metadata_json is None
        assert persisted_assistant.metadata_json is not None
        assistant_metadata = assistant_metadata_from_storage(
            persisted_assistant.metadata_json,
            message_id=persisted_assistant.id,
        )

    assert assistant_metadata.checkpoint_id is not None
    assert checkpoint_history.messages is not None
    checkpoint_refs = model_execution_refs_from_checkpoint_messages(
        checkpoint_history.messages,
        after_human_message_id=persisted_human.id,
    )
    assert len(checkpoint_refs) == 2
    assert checkpoint_refs[0] == checkpoint_refs[1]
    assert checkpoint_history.model_ref_reads == []
