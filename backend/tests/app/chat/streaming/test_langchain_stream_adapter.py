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
    content_parts_from_message_stream_part,
    content_to_text,
    messages_from_update,
    stream_part,
)


def test_stream_shape_accepts_dict_tuple_and_unknown_shapes() -> None:
    assert stream_part({"type": "messages", "data": "payload"}) == (
        "messages",
        "payload",
    )
    assert stream_part(("updates", {"agent": {}})) == ("updates", {"agent": {}})
    assert stream_part("raw") == ("", "raw")


def test_update_message_extraction_accepts_base_message_singleton_and_lists() -> None:
    human = HumanMessage(content="hello")
    ai = AIMessage(content="answer")
    tool = ToolMessage(content="[]", tool_call_id="call-list")

    assert messages_from_update(human) == [human]
    assert messages_from_update({"messages": ai}) == [ai]
    assert messages_from_update({"messages": [human, "skip", tool]}) == [
        human,
        tool,
    ]
    assert messages_from_update({"messages": "skip"}) == []
    assert messages_from_update("skip") == []


def test_message_stream_adapter_ignores_tool_step_and_accepts_model_steps() -> None:
    assert (
        content_parts_from_message_stream_part(
            (
                AIMessage(content="tool text"),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "tools"},
            )
        )
        == []
    )
    assert content_parts_from_message_stream_part(
        (AIMessage(content="model text"), {AGENT_RUNTIME_STEP_METADATA_KEY: "model"})
    ) == [{"type": "text", "text": "model text"}]
    assert content_parts_from_message_stream_part(
        (AIMessage(content="agent text"), {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"})
    ) == [{"type": "text", "text": "agent text"}]


def test_message_stream_adapter_rejects_system_message_without_leaking_content() -> (
    None
):
    with pytest.raises(
        RuntimeError,
        match="Internal system messages cannot be streamed to the UI.",
    ) as exc_info:
        content_parts_from_message_stream_part(
            (
                SystemMessage(content="private generated context"),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            )
        )

    assert "private generated context" not in str(exc_info.value)


def test_message_stream_adapter_ignores_non_ai_and_malformed_stream_parts() -> None:
    assert content_parts_from_message_stream_part(("messages", {})) == []
    assert content_parts_from_message_stream_part(()) == []
    assert (
        content_parts_from_message_stream_part(
            (HumanMessage(content="not model output"), {})
        )
        == []
    )


def test_message_stream_adapter_ignores_tool_calls_and_tool_call_chunks() -> None:
    assert (
        content_parts_from_message_stream_part(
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
        content_parts_from_message_stream_part(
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
    assert content_parts_from_message_stream_part(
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


def test_message_stream_adapter_parses_admitted_non_standard_reasoning_and_rejects_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert content_parts_from_message_stream_part(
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
    ]
    assert "Ignoring unsupported chat content block type 'code'" in caplog.text


def test_provider_extras_and_tool_blocks_do_not_change_visible_part_semantics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert content_parts_from_message_stream_part(
        (
            AIMessageChunk(
                content=[
                    {
                        "type": "reasoning",
                        "reasoning": "visible thought",
                        "extras": {"encrypted_content": "opaque"},
                    },
                    {
                        "type": "server_tool_call",
                        "id": "call-search",
                        "name": "web_search",
                        "args": {"query": "hidden from answer text"},
                    },
                    {
                        "type": "server_tool_result",
                        "tool_call_id": "call-search",
                        "status": "success",
                        "output": {"provider": "payload"},
                    },
                    {
                        "type": "provider_debug",
                        "text": "must not become answer text",
                        "raw_response": {"id": "response-secret"},
                    },
                    {
                        "type": "text",
                        "text": "Public answer",
                        "extras": {"provider_response_id": "response-secret"},
                    },
                ]
            ),
            {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
        )
    ) == [
        {"type": "reasoning", "text": "visible thought"},
        {"type": "text", "text": "Public answer"},
    ]
    assert (
        "Ignoring unsupported chat content block type 'provider_debug'" in caplog.text
    )
    assert "response-secret" not in caplog.text


def test_message_stream_adapter_parses_string_and_list_content_shapes() -> None:
    assert content_parts_from_message_stream_part((AIMessage(content="plain"), {})) == [
        {"type": "text", "text": "plain"}
    ]
    assert content_parts_from_message_stream_part(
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
        content_parts_from_message_stream_part(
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


def test_content_to_text_does_not_stringify_unknown_payloads() -> None:
    assert content_to_text({"provider": "payload"}) == ""
    assert content_to_text(42) == ""
