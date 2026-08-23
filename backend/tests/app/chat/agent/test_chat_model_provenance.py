from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.model_history_lowering import model_routes_are_compatible
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata as AssistantMessageMetadataV4,
    assistant_metadata_from_storage,
    assistant_metadata_to_storage,
)
from app.chat.context.turn_context_snapshot import TurnContextSnapshot
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.llm_registry.provenance import (
    MODEL_EXECUTION_REF_METADATA_KEY,
    MODEL_ROUTE_SUMMARY_MAX_ROUTES,
    ModelExecutionRef,
    ModelExecutionRefDecodeError,
    model_execution_ref_from_message,
    model_execution_ref_from_route,
    environment_model_execution_ref,
    model_route_summary,
)
from app.llm_registry.adapter_compatibility import normalize_model_adapter_request
from app.llm_registry.task_routing import ResolvedLlmRoute
from tests.app.chat.agent.checkpoint_test_support import _checkpoint_messages
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


def _execution_ref(*, model: str = "model-a") -> ModelExecutionRef:
    compatibility = normalize_model_adapter_request(
        adapter_family="openai_compatible",
        reasoning_effort="medium",
        thinking_enabled=False,
    ).compatibility
    return ModelExecutionRef(
        provider_id=uuid4(),
        model_id=uuid4(),
        remote_model_id=model,
        adapter_family="openai_compatible",
        compatibility=compatibility,
    )


def _legacy_turn_snapshot() -> dict[str, object]:
    return {
        "version": 2,
        "frozen_model_context": "",
        "selections": [],
        "project_documents_added": [],
        "project_documents_changed": [],
        "mentioned_statements": None,
        "emitted_reading_position": None,
        "last_announced_reading_position": None,
    }


def test_model_execution_ref_snapshots_registry_route_without_secrets() -> None:
    secret = "provenance-secret-sentinel"
    route = ResolvedLlmRoute(
        provider_id=uuid4(),
        model_id=uuid4(),
        provider_slug="openai-compatible",
        adapter_family="openai_compatible",
        remote_model_id="remote/model-a",
        base_url="https://provider.example/v1",
        authentication_kind="api_key",
        secret_json={"api_key": secret},
        reasoning_effort="high",
    )

    ref = model_execution_ref_from_route(route)
    rendered = repr(ref) + ref.model_dump_json()

    assert ref.provider_id == route.provider_id
    assert ref.model_id == route.model_id
    assert ref.remote_model_id == route.remote_model_id
    assert ref.compatibility is not None
    assert ref.compatibility.reasoning_effort == "high"
    assert ref.compatibility.thinking_mode is None
    assert secret not in rendered
    assert route.base_url not in rendered


def test_compatibility_tracks_reasoning_and_thinking_independently() -> None:
    route = ResolvedLlmRoute(
        provider_id=uuid4(),
        model_id=uuid4(),
        provider_slug="openai",
        adapter_family="openai",
        remote_model_id="gpt-test",
        base_url="https://api.openai.com/v1",
        authentication_kind="api_key",
        secret_json={"api_key": "secret"},
        reasoning_effort="high",
    )

    thinking_off = model_execution_ref_from_route(route, thinking_enabled=False)
    thinking_on = model_execution_ref_from_route(route, thinking_enabled=True)

    assert thinking_off.compatibility is not None
    assert thinking_on.compatibility is not None
    assert thinking_off.compatibility.reasoning_effort == "high"
    assert thinking_off.compatibility.thinking_mode is None
    assert thinking_on.compatibility.reasoning_effort == "high"
    assert thinking_on.compatibility.thinking_mode == "enabled"
    assert not model_routes_are_compatible(thinking_off, thinking_on)


def test_compatibility_distinguishes_toggle_modes_and_graded_none() -> None:
    route = ResolvedLlmRoute(
        provider_id=uuid4(),
        model_id=uuid4(),
        provider_slug="openrouter",
        adapter_family="openrouter",
        remote_model_id="thinking-model",
        base_url="https://openrouter.ai/api/v1",
        authentication_kind="api_key",
        secret_json={"api_key": "secret"},
        reasoning_effort="none",
        reasoning_control_kind="toggle",
    )

    toggle_off = model_execution_ref_from_route(route)
    toggle_on = model_execution_ref_from_route(
        replace(route, reasoning_effort="default")
    )
    graded_none = model_execution_ref_from_route(
        replace(route, reasoning_control_kind="effort")
    )

    assert toggle_off.compatibility is not None
    assert toggle_on.compatibility is not None
    assert graded_none.compatibility is not None
    assert toggle_off.compatibility.reasoning_effort is None
    assert toggle_off.compatibility.thinking_mode == "disabled"
    assert toggle_on.compatibility.reasoning_effort is None
    assert toggle_on.compatibility.thinking_mode == "enabled"
    assert graded_none.compatibility.reasoning_effort == "none"
    assert graded_none.compatibility.thinking_mode is None
    assert not model_routes_are_compatible(toggle_off, toggle_on)
    assert not model_routes_are_compatible(toggle_off, graded_none)


def test_current_normalization_rejects_buggy_version_one_native_reuse() -> None:
    current = normalize_model_adapter_request(
        adapter_family="openrouter",
        reasoning_effort="none",
        reasoning_control_kind="effort",
        thinking_enabled=False,
    ).compatibility
    historical = current.model_copy(update={"adapter_version": 1})
    current_ref = ModelExecutionRef(
        provider_id=uuid4(),
        model_id=uuid4(),
        remote_model_id="reasoning-model",
        adapter_family="openrouter",
        compatibility=current,
    )
    historical_ref = current_ref.model_copy(update={"compatibility": historical})

    assert current.adapter_version == 2
    assert not model_routes_are_compatible(historical_ref, current_ref)


def test_environment_and_registry_routes_share_effective_adapter_semantics() -> None:
    route = ResolvedLlmRoute(
        provider_id=uuid4(),
        model_id=uuid4(),
        provider_slug="openai",
        adapter_family="openai",
        remote_model_id="glm-test",
        base_url="https://api.z.ai/api/paas/v4",
        authentication_kind="api_key",
        secret_json={"api_key": "secret"},
        reasoning_effort=None,
    )

    registry_ref = model_execution_ref_from_route(route)
    environment_ref = environment_model_execution_ref(
        provider="openai",
        model="glm-test",
        adapter_family="openai",
        base_url=route.base_url,
    )

    assert registry_ref.adapter_family == environment_ref.adapter_family == "zai"
    assert registry_ref.compatibility == environment_ref.compatibility
    assert model_routes_are_compatible(registry_ref, environment_ref)


def test_turn_snapshot_decodes_legacy_route_as_unknown_and_writes_current_ref() -> None:
    legacy = TurnContextSnapshot.from_metadata(_legacy_turn_snapshot())
    assert legacy.requested_model_route is None

    execution_ref = _execution_ref()
    current = legacy.with_requested_model_route(execution_ref)
    stored = current.to_metadata()

    assert stored["version"] == 3
    assert (
        TurnContextSnapshot.from_metadata(stored).requested_model_route == execution_ref
    )


def test_legacy_ai_message_origin_is_unknown_but_malformed_present_ref_fails() -> None:
    legacy = AIMessage(content="legacy")
    assert model_execution_ref_from_message(legacy) is None

    malformed = AIMessage(
        content="bad",
        response_metadata={MODEL_EXECUTION_REF_METADATA_KEY: {"schema_version": 1}},
    )
    try:
        model_execution_ref_from_message(malformed)
    except ModelExecutionRefDecodeError:
        pass
    else:
        raise AssertionError("Malformed present provenance must not become unknown.")


def test_unshipped_credential_bearing_execution_ref_is_not_decode_compatible() -> None:
    raw = _execution_ref().model_dump(mode="json")
    raw["credential_id"] = str(uuid4())
    message = AIMessage(
        content="bad",
        response_metadata={MODEL_EXECUTION_REF_METADATA_KEY: raw},
    )

    with pytest.raises(ModelExecutionRefDecodeError):
        model_execution_ref_from_message(message)


@tool
def provenance_lookup(query: str) -> str:
    """Return deterministic data for provenance tests."""

    return f"Found {query}."


class _ProvenanceToolMiddleware(AgentMiddleware):
    tools = [provenance_lookup]


async def test_every_model_output_is_annotated_before_checkpointing() -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    human_id = uuid4()
    execution_ref = _execution_ref()
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "provenance_lookup",
                        "args": {"query": "route"},
                        "id": "call-route",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Final answer."),
        ]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=checkpointer,
        middleware=[_ProvenanceToolMiddleware()],
    )
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context["agentRuntimeOverride"] = AgentRuntimeOverride(execution_ref=execution_ref)

    await agent.ainvoke(
        {"messages": [HumanMessage(content="Use the tool", id=str(human_id))]},
        config=pdf_chat_agent_config(
            str(thread_id),
            turn_id=str(turn_id),
            assistant_run_id=str(assistant_id),
        ),
        context=context,
    )
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    checkpoint_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=checkpoint_ref.checkpoint_id,
    )
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]

    assert len(ai_messages) == 2
    assert [model_execution_ref_from_message(message) for message in ai_messages] == [
        execution_ref,
        execution_ref,
    ]
    assert await history.model_execution_refs_for_checkpoint(
        thread_id=thread_id,
        ref=checkpoint_ref,
        human_message_id=human_id,
    ) == (execution_ref, execution_ref)


def test_sql_route_summary_uses_admitted_route_and_round_trips() -> None:
    admitted = _execution_ref(model="admitted")
    # Provider retries stay on the admitted resolved route today, so each
    # model-produced output is annotated with that same actual route.
    summary = model_route_summary(
        requested=admitted,
        actual=(admitted, admitted),
    )
    producer_id = uuid4()
    turn_id = uuid4()
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        canonical_checkpoint={
            "checkpoint_id": "checkpoint-route-summary",
            "turn_id": turn_id,
            "producer_assistant_run_id": producer_id,
        },
        model_route=summary,
    )

    stored = assistant_metadata_to_storage(metadata)
    hydrated = assistant_metadata_from_storage(stored, message_id=producer_id)

    assert summary.actual == (admitted,)
    assert hydrated.model_route == summary


def test_model_route_summary_compacts_runtime_segments_and_enforces_bound() -> None:
    segments = tuple(
        _execution_ref(model=f"runtime-segment-{index}")
        for index in range(MODEL_ROUTE_SUMMARY_MAX_ROUTES)
    )

    summary = model_route_summary(
        requested=segments[0],
        actual=tuple(segment for segment in segments for _ in range(2)),
    )

    assert summary.actual == segments
    with pytest.raises(ValueError, match="exceeds its bound"):
        model_route_summary(
            requested=segments[0],
            actual=(*segments, _execution_ref(model="runtime-segment-overflow")),
        )
