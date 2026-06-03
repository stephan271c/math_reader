from __future__ import annotations

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app.chat.streaming.langchain_adapter import (
    AGENT_RUNTIME_STEP_METADATA_KEY,
    _content_parts_from_message_stream_part,
    _messages_from_update,
    _stream_part,
)


def test_stream_part_accepts_dict_tuple_and_unknown_shapes() -> None:
    assert _stream_part({"type": "messages", "data": "payload"}) == (
        "messages",
        "payload",
    )
    assert _stream_part(("updates", {"agent": {}})) == ("updates", {"agent": {}})
    assert _stream_part("raw") == ("", "raw")


def test_messages_from_update_accepts_base_message_singleton_and_lists() -> None:
    human = HumanMessage(content="hello")
    ai = AIMessage(content="answer")
    tool = ToolMessage(content="[]", tool_call_id="call-list")

    assert _messages_from_update(human) == [human]
    assert _messages_from_update({"messages": ai}) == [ai]
    assert _messages_from_update({"messages": [human, "skip", tool]}) == [
        human,
        tool,
    ]
    assert _messages_from_update({"messages": "skip"}) == []
    assert _messages_from_update("skip") == []


def test_message_stream_adapter_ignores_tool_step_and_accepts_model_steps() -> None:
    assert (
        _content_parts_from_message_stream_part(
            (
                AIMessage(content="tool text"),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "tools"},
            )
        )
        == []
    )
    assert _content_parts_from_message_stream_part(
        (AIMessage(content="model text"), {AGENT_RUNTIME_STEP_METADATA_KEY: "model"})
    ) == [{"type": "text", "text": "model text"}]
    assert _content_parts_from_message_stream_part(
        (AIMessage(content="agent text"), {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"})
    ) == [{"type": "text", "text": "agent text"}]


def test_message_stream_adapter_rejects_system_message_without_leaking_content() -> (
    None
):
    with pytest.raises(
        RuntimeError,
        match="Internal system messages cannot be streamed to the UI.",
    ) as exc_info:
        _content_parts_from_message_stream_part(
            (
                SystemMessage(content="private generated context"),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            )
        )

    assert "private generated context" not in str(exc_info.value)


def test_message_stream_adapter_ignores_non_ai_and_malformed_stream_parts() -> None:
    assert _content_parts_from_message_stream_part(("messages", {})) == []
    assert _content_parts_from_message_stream_part(()) == []
    assert (
        _content_parts_from_message_stream_part(
            (HumanMessage(content="not model output"), {})
        )
        == []
    )


def test_message_stream_adapter_ignores_tool_calls_and_tool_call_chunks() -> None:
    assert (
        _content_parts_from_message_stream_part(
            (
                AIMessage(
                    content="hidden",
                    tool_calls=[
                        {
                            "name": "list_project_documents",
                            "args": {},
                            "id": "call-list",
                            "type": "tool_call",
                        }
                    ],
                ),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            )
        )
        == []
    )
    assert (
        _content_parts_from_message_stream_part(
            (
                AIMessageChunk(
                    content="hidden",
                    tool_call_chunks=[
                        {
                            "name": "list_project_documents",
                            "args": "{}",
                            "id": "call-list",
                            "index": 0,
                        }
                    ],
                ),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            )
        )
        == []
    )


def test_message_stream_adapter_parses_text_reasoning_and_thinking_blocks() -> None:
    assert _content_parts_from_message_stream_part(
        (
            AIMessageChunk(
                content=[
                    {"type": "reasoning", "text": "private thought"},
                    {"type": "thinking", "text": "private plan"},
                    {"type": "text", "text": "Public answer"},
                ]
            ),
            {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
        )
    ) == [
        {"type": "reasoning", "text": "private thought"},
        {"type": "reasoning", "text": "private plan"},
        {"type": "text", "text": "Public answer"},
    ]


def test_message_stream_adapter_parses_non_standard_and_unknown_blocks_as_text() -> (
    None
):
    assert _content_parts_from_message_stream_part(
        (
            AIMessageChunk(
                content=[
                    {
                        "type": "non_standard",
                        "value": {"type": "reasoning", "text": "wrapped thought"},
                    },
                    {"type": "code", "text": "x = 1"},
                ]
            ),
            {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
        )
    ) == [
        {"type": "reasoning", "text": "wrapped thought"},
        {"type": "text", "text": "x = 1"},
    ]


def test_message_stream_adapter_parses_string_and_list_content_shapes() -> None:
    assert _content_parts_from_message_stream_part(
        (AIMessage(content="plain"), {})
    ) == [{"type": "text", "text": "plain"}]
    assert _content_parts_from_message_stream_part(
        (
            AIMessage(
                content=[
                    "leading ",
                    {"type": "text", "text": "middle"},
                    {"type": "image", "url": "ignored"},
                ]
            ),
            {},
        )
    ) == [
        {"type": "text", "text": "leading "},
        {"type": "text", "text": "middle"},
    ]


def test_message_stream_adapter_ignores_empty_and_unknown_blocks() -> None:
    assert (
        _content_parts_from_message_stream_part(
            (
                AIMessageChunk(
                    content=[
                        {"type": "text", "text": ""},
                        {"type": "reasoning", "reasoning": ""},
                        {"type": "unknown"},
                    ]
                ),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            )
        )
        == []
    )
