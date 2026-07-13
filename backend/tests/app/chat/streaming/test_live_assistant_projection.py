from __future__ import annotations

from uuid import uuid4

from app.chat.streaming.projection import LiveAssistantProjection
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    FinishStepChunk,
    RagSourcesData,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningStartChunk,
    StartChunk,
    StartStepChunk,
    TextDeltaChunk,
    TextEndChunk,
    TextStartChunk,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
)


def test_projection_preserves_typed_live_parts_and_stable_capture() -> None:
    assistant_id = uuid4()
    tool_input = {"query": {"text": "q"}}
    projection = LiveAssistantProjection()

    projection.apply(
        StartChunk(
            messageId=str(assistant_id),
            messageMetadata={"backend_message_id": str(assistant_id)},
        )
    )
    projection.apply(TextStartChunk(id="text-1"))
    projection.apply(TextDeltaChunk(id="text-1", delta="First"))
    projection.apply(TextEndChunk(id="text-1"))
    projection.apply(ReasoningStartChunk(id="reasoning-1"))
    projection.apply(ReasoningDeltaChunk(id="reasoning-1", delta="Private"))
    projection.apply(ReasoningEndChunk(id="reasoning-1"))
    projection.apply(StartStepChunk())
    projection.apply(
        ToolInputAvailableChunk(
            toolCallId="call-1",
            toolName="search",
            input=tool_input,
            title="Searching",
        )
    )
    projection.apply(
        ToolOutputAvailableChunk(
            toolCallId="call-1",
            output={"hits": [1]},
        )
    )
    projection.apply(
        DataRagSourcesChunk(
            id="call-1",
            data=RagSourcesData(toolCallId="call-1", sources=[]),
        )
    )
    projection.apply(TextStartChunk(id="text-2"))
    projection.apply(TextDeltaChunk(id="text-2", delta="Second"))

    captured = projection.capture()
    captured_read = captured.read()
    assert captured_read is not None
    assert captured_read.id == assistant_id
    assert captured_read.metadata == {"backend_message_id": str(assistant_id)}
    assert [part.type for part in captured_read.parts] == [
        "text",
        "reasoning",
        "step-start",
        "tool-search",
        "data-rag-sources",
        "text",
    ]
    assert captured_read.parts[0].text == "First"
    assert captured_read.parts[0].state == "done"
    assert captured_read.parts[1].text == "Private"
    assert captured_read.parts[3].state == "output-available"
    assert captured_read.parts[3].output == {"hits": [1]}
    assert captured_read.parts[5].text == "Second"
    assert captured_read.parts[5].state == "streaming"

    tool_input["query"]["text"] = "mutated"
    projection.apply(TextDeltaChunk(id="text-2", delta=" answer"))
    projection.apply(TextEndChunk(id="text-2"))
    projection.apply(ToolOutputErrorChunk(toolCallId="call-1", errorText="late"))

    assert captured.read() == captured_read
    latest = projection.capture().read()
    assert latest is not None
    assert latest.parts[3].input == {"query": {"text": "q"}}
    assert latest.parts[3].state == "output-error"
    assert latest.parts[5].text == "Second answer"
    assert projection.revision > captured.revision


def test_projection_retains_normalized_parts_not_delta_history() -> None:
    projection = LiveAssistantProjection()
    assistant_id = uuid4()
    projection.apply(StartChunk(messageId=str(assistant_id)))
    projection.apply(TextStartChunk(id="text-1"))

    for _ in range(2_000):
        projection.apply(TextDeltaChunk(id="text-1", delta="x"))

    first = projection.capture()
    second = projection.capture()
    assert len(first.parts) == 1
    assert first.parts is second.parts
    assert first.read().parts[0].text == "x" * 2_000
    assert not hasattr(projection, "_head")


def test_commit_projection_keeps_only_canonical_text_and_semantic_parts() -> None:
    assistant_id = uuid4()
    projection = LiveAssistantProjection()
    projection.apply(StartChunk(messageId=str(assistant_id)))
    projection.apply(TextStartChunk(id="text-1"))
    projection.apply(TextDeltaChunk(id="text-1", delta="Public "))
    projection.apply(ReasoningStartChunk(id="reasoning-1"))
    projection.apply(ReasoningDeltaChunk(id="reasoning-1", delta="Private"))
    projection.apply(StartStepChunk())
    projection.apply(
        ToolInputAvailableChunk(
            toolCallId="call-1",
            toolName="search",
            input={"query": "q"},
            title="Searching",
        )
    )
    projection.apply(ToolOutputErrorChunk(toolCallId="call-1", errorText="unavailable"))
    projection.apply(
        DataRagSourcesChunk(
            id="durable",
            data=RagSourcesData(toolCallId="call-1", sources=[]),
        )
    )
    projection.apply(
        DataRagSourcesChunk(
            id="transient",
            data=RagSourcesData(toolCallId="call-1", sources=[]),
            transient=True,
        )
    )
    projection.apply(FinishStepChunk())
    projection.apply(TextStartChunk(id="text-2"))
    projection.apply(TextDeltaChunk(id="text-2", delta="answer"))

    committed = projection.commit_projection()
    assert committed is not None
    assert committed.assistant_message_id == assistant_id
    assert committed.emitted_text == "Public answer"
    assert committed.detached_ui_parts() == [
        {"type": "step-start"},
        {
            "type": "tool-search",
            "toolCallId": "call-1",
            "state": "output-error",
            "input": {"query": "q"},
            "title": "Searching",
            "errorText": "unavailable",
        },
        {
            "type": "data-rag-sources",
            "id": "durable",
            "data": {"toolCallId": "call-1", "sources": []},
        },
    ]


def test_projection_ignores_transitions_without_a_matching_part() -> None:
    projection = LiveAssistantProjection()

    assert projection.apply(TextDeltaChunk(id="missing", delta="ignored")) is None
    assert projection.apply(TextEndChunk(id="missing")) is None
    assert (
        projection.apply(
            ToolOutputAvailableChunk(toolCallId="missing", output="ignored")
        )
        is None
    )
    assert projection.revision == 0
