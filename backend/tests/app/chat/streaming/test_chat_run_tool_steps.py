from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Literal
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.runs.regeneration import IneligibleRegeneration
from tests.app.chat_streaming_helpers import (
    _create_chat_thread,
    _message_stream_part,
)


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
                                "[]"
                                if self.status == "success"
                                else "Document OCR unavailable"
                            ),
                            name="read_file",
                            tool_call_id="call-read",
                            status=self.status,
                        )
                    ]
                }
            },
        }
        yield _message_stream_part("Done.")


async def _wait_for_run(app, thread_id: str) -> None:
    async def ineligible():
        return IneligibleRegeneration()

    subscription = await app.state.thread_run_coordinator.subscribe(
        UUID(thread_id), ineligible
    )
    events = subscription.events()
    event = await anext(events)
    if event.activity != "idle":
        while event.type != "thread.run.idle":
            event = await asyncio.wait_for(anext(events), timeout=1)
    await events.aclose()


@pytest.mark.parametrize(
    ("status", "expected_completion"),
    [
        ("success", {"state": "output-available", "output": []}),
        (
            "error",
            {
                "state": "output-error",
                "errorText": "Document OCR unavailable",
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

    admission = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json={"message": "Use the PDF tool", "message_id": str(uuid4())},
    )

    assert admission.status_code == 202
    await _wait_for_run(app, thread["id"])
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Use the PDF tool",
        "Done.",
    ]
    assert messages[-1]["metadata_json"]["ui_parts"] == [
        {"type": "step-start"},
        {
            "type": "tool-read_file",
            "toolCallId": "call-read",
            "input": {"document_id": "doc-1"},
            "title": "Reading PDF markdown",
            **expected_completion,
        },
    ]
