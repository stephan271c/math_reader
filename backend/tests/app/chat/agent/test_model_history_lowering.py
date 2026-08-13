from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_to_dict,
)
from langgraph.runtime import Runtime

from app.chat.agent.model_history_lowering import (
    ModelHistoryLoweringError,
    lower_model_history,
)
from app.chat.agent.pdf_chat import SelectPdfChatModelMiddleware
from app.llm_registry.provenance import (
    MODEL_EXECUTION_REF_METADATA_KEY,
    ModelExecutionRef,
    annotate_model_response_message,
    model_execution_ref_from_message,
)
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
)


def _execution_ref(
    *,
    family: str = "openai_compatible",
    version: int = 1,
    reasoning: str | None = "medium",
    model: str = "model-a",
) -> ModelExecutionRef:
    return ModelExecutionRef(
        provider_id=uuid4(),
        credential_id=uuid4(),
        model_id=uuid4(),
        remote_model_id=model,
        adapter_family=family,
        compatibility_version=version,
        reasoning_mode=reasoning,
    )


def _annotated(message: AIMessage, ref: ModelExecutionRef) -> AIMessage:
    annotated = annotate_model_response_message(message, ref)
    assert isinstance(annotated, AIMessage)
    return annotated


def _serialized(messages: list[object]) -> list[dict[str, object]]:
    return [message_to_dict(message) for message in messages]  # type: ignore[arg-type]


def test_homogeneous_compatible_history_retains_native_metadata_without_mutation() -> (
    None
):
    origin = _execution_ref(model="model-a")
    # Compatibility is an adapter protocol property, not model-name equality.
    target = _execution_ref(model="model-b")
    assistant = _annotated(
        AIMessage(
            content=[
                {"type": "reasoning", "reasoning": "native chain"},
                {"type": "text", "text": "Portable answer."},
            ],
            additional_kwargs={"reasoning_content": {"signature": "native-signature"}},
            response_metadata={
                "id": "provider-response-a",
                "transport": {"request_id": "request-a"},
            },
            usage_metadata={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        ),
        origin,
    )
    messages = [SystemMessage(content="system"), assistant]
    before = deepcopy(_serialized(messages))

    lowered = lower_model_history(messages, target=target)

    assert _serialized(messages) == before
    assert _serialized(lowered) == before
    assert lowered[0] is not messages[0]
    assert lowered[1] is not assistant
    lowered_ai = lowered[1]
    assert isinstance(lowered_ai, AIMessage)
    assert lowered_ai.additional_kwargs is not assistant.additional_kwargs
    assert lowered_ai.response_metadata is not assistant.response_metadata


def test_a_to_b_to_a_retains_each_compatible_a_and_neutralizes_only_b() -> None:
    route_a = _execution_ref(family="zai", model="glm-a")
    route_b = _execution_ref(family="anthropic", model="claude-b")
    first_a = _annotated(
        AIMessage(
            content="A one",
            additional_kwargs={"reasoning_content": "a-one-thought"},
            response_metadata={"response_id": "a-one-id"},
        ),
        route_a,
    )
    middle_b = _annotated(
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "b-thought", "signature": "b-sig"},
                {"type": "text", "text": "B answer"},
                {"type": "server_tool_call", "id": "hosted-b"},
            ],
            additional_kwargs={"encrypted_content": "b-encrypted"},
            response_metadata={"response_id": "b-id", "finish_reason": "stop"},
            usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        ),
        route_b,
    )
    final_a = _annotated(
        AIMessage(
            content="A two",
            additional_kwargs={"reasoning_content": "a-two-thought"},
            response_metadata={"response_id": "a-two-id"},
        ),
        route_a,
    )
    messages = [first_a, HumanMessage(content="switch"), middle_b, final_a]
    before = deepcopy(_serialized(messages))

    lowered = lower_model_history(messages, target=route_a)

    assert _serialized(messages) == before
    assert isinstance(lowered[0], AIMessage)
    assert lowered[0].additional_kwargs == first_a.additional_kwargs
    assert lowered[0].response_metadata == first_a.response_metadata
    assert isinstance(lowered[2], AIMessage)
    assert lowered[2].content == [{"type": "text", "text": "B answer"}]
    assert lowered[2].additional_kwargs == {}
    assert lowered[2].usage_metadata is None
    assert lowered[2].response_metadata == {
        MODEL_EXECUTION_REF_METADATA_KEY: middle_b.response_metadata[
            MODEL_EXECUTION_REF_METADATA_KEY
        ]
    }
    assert isinstance(lowered[3], AIMessage)
    assert lowered[3].additional_kwargs == final_a.additional_kwargs
    assert lowered[3].response_metadata == final_a.response_metadata


@pytest.mark.parametrize(
    "target",
    (
        _execution_ref(version=2),
        _execution_ref(reasoning="high"),
        _execution_ref(family="anthropic"),
    ),
)
def test_protocol_or_reasoning_incompatibility_strips_native_state(
    target: ModelExecutionRef,
) -> None:
    origin = _execution_ref()
    message = _annotated(
        AIMessage(
            content="answer",
            additional_kwargs={"signature": "origin-signature"},
            response_metadata={"response_id": "origin-response"},
            usage_metadata={"input_tokens": 2, "output_tokens": 2, "total_tokens": 4},
        ),
        origin,
    )

    lowered = lower_model_history([message], target=target)

    assert isinstance(lowered[0], AIMessage)
    assert lowered[0].content == "answer"
    assert lowered[0].additional_kwargs == {}
    assert lowered[0].usage_metadata is None
    assert set(lowered[0].response_metadata) == {MODEL_EXECUTION_REF_METADATA_KEY}


def test_unknown_legacy_origin_keeps_visible_text_and_summary_only() -> None:
    legacy = AIMessage(
        content=[
            {
                "type": "reasoning",
                "reasoning": "private thought",
                "summary": [{"type": "summary_text", "text": "Visible rationale."}],
            },
            {"type": "output_text", "text": "Legacy answer."},
            {"type": "server_tool_call", "id": "hosted-call"},
            {"type": "redacted_thinking", "data": "ciphertext"},
        ],
        additional_kwargs={
            "reasoning_content": "raw thought",
            "tool_calls": [{"id": "hosted-call"}],
        },
        response_metadata={"id": "legacy-response", "signature": "signature"},
        usage_metadata={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
    )

    lowered = lower_model_history([legacy], target=_execution_ref())

    assert isinstance(lowered[0], AIMessage)
    assert lowered[0].content == [
        {"type": "text", "text": "Reasoning summary:\nVisible rationale."},
        {"type": "text", "text": "Legacy answer."},
    ]
    assert lowered[0].additional_kwargs == {}
    assert lowered[0].response_metadata == {}
    assert lowered[0].usage_metadata is None


def test_multiple_local_tool_calls_results_and_errors_are_preserved() -> None:
    calls = _annotated(
        AIMessage(
            content="",
            tool_calls=[
                {"id": "call-one", "name": "lookup", "args": {"page": 1}},
                {"id": "call-two", "name": "lookup", "args": {"page": 2}},
            ],
            additional_kwargs={"provider_tool_state": "remove-me"},
        ),
        _execution_ref(family="anthropic"),
    )
    results = [
        ToolMessage(
            content="first result",
            tool_call_id="call-one",
            name="lookup",
            artifact={"nested": [1, 2]},
        ),
        ToolMessage(
            content="lookup failed",
            tool_call_id="call-two",
            name="lookup",
            status="error",
        ),
    ]
    messages = [calls, *results, HumanMessage(content="continue")]
    before = deepcopy(_serialized(messages))

    lowered = lower_model_history(messages, target=_execution_ref())

    assert _serialized(messages) == before
    lowered_calls = lowered[0]
    assert isinstance(lowered_calls, AIMessage)
    assert lowered_calls.tool_calls == calls.tool_calls
    assert lowered_calls.tool_calls is not calls.tool_calls
    assert lowered_calls.additional_kwargs == {}
    assert isinstance(lowered[1], ToolMessage)
    assert lowered[1].artifact == {"nested": [1, 2]}
    assert lowered[1].artifact is not results[0].artifact
    assert isinstance(lowered[2], ToolMessage)
    assert lowered[2].status == "error"


@pytest.mark.parametrize(
    "messages, match",
    (
        (
            [ToolMessage(content="orphan", tool_call_id="missing")],
            "no pending tool call",
        ),
        (
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "open", "name": "lookup", "args": {}}],
                )
            ],
            "ends with incomplete tool calls",
        ),
        (
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "same", "name": "lookup", "args": {}}],
                ),
                ToolMessage(content="ok", tool_call_id="same", name="other"),
            ],
            "does not match call",
        ),
        (
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "same", "name": "lookup", "args": {}}],
                ),
                ToolMessage(content="ok", tool_call_id="same"),
                AIMessage(
                    content="",
                    tool_calls=[{"id": "same", "name": "lookup", "args": {}}],
                ),
            ],
            "duplicated",
        ),
    ),
)
def test_malformed_or_incomplete_tool_sequences_are_rejected(
    messages: list[object],
    match: str,
) -> None:
    with pytest.raises(ModelHistoryLoweringError, match=match):
        lower_model_history(messages, target=_execution_ref())  # type: ignore[arg-type]


async def test_model_selector_passes_only_ephemeral_lowered_messages() -> None:
    origin = _execution_ref(family="anthropic")
    target = _execution_ref(family="zai")
    historical = _annotated(
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "private"},
                {"type": "text", "text": "answer"},
            ],
            additional_kwargs={"signature": "remove"},
            response_metadata={"response_id": "remove"},
        ),
        origin,
    )
    source_messages = [HumanMessage(content="question"), historical]
    before = deepcopy(_serialized(source_messages))
    selected_model = ScriptedToolChatModel(responses=[])
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context["runModel"] = selected_model
    context["runModelExecutionRef"] = target
    request = ModelRequest(
        model=ScriptedToolChatModel(responses=[]),
        messages=source_messages,
        runtime=Runtime(context=context),
    )
    captured: ModelRequest | None = None

    async def handle(selected_request: ModelRequest) -> ModelResponse:
        nonlocal captured
        captured = selected_request
        return ModelResponse(result=[AIMessage(content="new answer")])

    response = await SelectPdfChatModelMiddleware().awrap_model_call(request, handle)

    assert _serialized(source_messages) == before
    assert captured is not None
    assert captured.messages is not request.messages
    captured_ai = captured.messages[1]
    assert isinstance(captured_ai, AIMessage)
    assert captured_ai.content == [{"type": "text", "text": "answer"}]
    assert captured_ai.additional_kwargs == {}
    assert model_execution_ref_from_message(response.result[0]) == target
