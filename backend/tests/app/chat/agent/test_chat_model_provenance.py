from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.model_history_lowering import (
    lower_model_history,
    ModelHistoryLoweringError,
    model_routes_are_compatible,
)
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadataV4,
)
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshot,
    TurnContextSnapshotDecodeError,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.llm_registry.provenance import (
    HistoricalEnvironmentModelIdentity,
    MODEL_EXECUTION_REF_METADATA_KEY,
    MigrationModelExecutionRef,
    ModelExecutionRef,
    ModelExecutionRefDecodeError,
    ModelRouteSummary,
    model_execution_ref_from_message,
    model_execution_ref_from_route,
    environment_model_execution_ref,
)
from app.llm_registry.adapter_compatibility import normalize_model_adapter_request
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.task_routing import ResolvedLlmRoute
from tests.app.chat.agent.checkpoint_test_support import _checkpoint_messages
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


def _execution_ref(*, model: str = "model-a") -> ModelExecutionRef:
    del model
    compatibility = normalize_model_adapter_request(
        adapter_family="openai_compatible",
        reasoning_effort="medium",
        thinking_enabled=False,
    ).compatibility
    return ModelExecutionRef(
        model_id=uuid4(),
        compatibility=compatibility,
    )


def _turn_snapshot(*, version: int = 4) -> dict[str, object]:
    return {
        "version": version,
        "frozen_model_context": "",
        "selections": [],
        "project_documents_added": [],
        "project_documents_changed": [],
        "mentioned_statements": None,
        "emitted_reading_position": None,
        "last_announced_reading_position": None,
    }


def _migration_execution_ref(*, model: str) -> MigrationModelExecutionRef:
    return MigrationModelExecutionRef(
        schema_version=2,
        provider_id=uuid4(),
        model_id=uuid4(),
        remote_model_id=model,
        adapter_family="openai_compatible",
        compatibility_version=None,
        reasoning_mode=None,
        compatibility=normalize_model_adapter_request(
            adapter_family="openai_compatible",
            reasoning_effort="medium",
            thinking_enabled=False,
        ).compatibility,
    )


def test_model_execution_ref_snapshots_registry_route_without_secrets() -> None:
    secret = "provenance-secret-sentinel"
    route = ResolvedLlmRoute(
        model_id=uuid4(),
        provider_slug="openai-compatible",
        adapter_family="openai_compatible",
        remote_model_id="remote/model-a",
        base_url="https://provider.example/v1",
        api_key_secret=ApiKeySecret(secret),
        reasoning_effort="high",
    )

    ref = model_execution_ref_from_route(route)
    rendered = repr(ref) + ref.model_dump_json()

    assert ref.model_id == route.model_id
    assert ref.emergency is None
    assert ref.compatibility is not None
    assert ref.compatibility.reasoning_effort == "high"
    assert ref.compatibility.thinking_mode is None
    assert secret not in rendered
    assert route.base_url not in rendered


def test_compatibility_tracks_reasoning_and_thinking_independently() -> None:
    route = ResolvedLlmRoute(
        model_id=uuid4(),
        provider_slug="openai",
        adapter_family="openai",
        remote_model_id="gpt-test",
        base_url="https://api.openai.com/v1",
        api_key_secret=ApiKeySecret("secret"),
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
        model_id=uuid4(),
        provider_slug="openrouter",
        adapter_family="openrouter",
        remote_model_id="thinking-model",
        base_url="https://openrouter.ai/api/v1",
        api_key_secret=ApiKeySecret("secret"),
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
        model_id=uuid4(),
        compatibility=current,
    )
    historical_ref = current_ref.model_copy(update={"compatibility": historical})

    assert current.adapter_version == 2
    assert not model_routes_are_compatible(historical_ref, current_ref)


def test_environment_and_registry_routes_share_effective_adapter_semantics() -> None:
    route = ResolvedLlmRoute(
        model_id=uuid4(),
        provider_slug="openai",
        adapter_family="openai",
        remote_model_id="glm-test",
        base_url="https://api.z.ai/api/paas/v4",
        api_key_secret=ApiKeySecret("secret"),
        reasoning_effort=None,
    )

    registry_ref = model_execution_ref_from_route(route)
    environment_ref = environment_model_execution_ref(
        provider="openai",
        model="glm-test",
        adapter_family="openai",
        base_url=route.base_url,
    )

    assert environment_ref.emergency is not None
    assert environment_ref.compatibility.adapter_family == "zai"
    assert "adapter_family" not in environment_ref.emergency.model_dump()
    assert registry_ref.compatibility == environment_ref.compatibility
    assert model_routes_are_compatible(registry_ref, environment_ref)


def test_historical_environment_identity_is_typed_and_non_executable() -> None:
    legacy_provider_id = uuid4()
    historical = ModelExecutionRef(
        historical_environment=HistoricalEnvironmentModelIdentity(
            legacy_provider_id=legacy_provider_id,
            remote_model_id="legacy-model",
        ),
        compatibility=_execution_ref().compatibility,
    )

    assert historical.executable is False
    assert historical.model_id is None
    assert historical.emergency is None
    assert historical.historical_environment is not None
    rendered = historical.model_dump(mode="json")
    assert rendered["historical_environment"] == {
        "legacy_provider_id": str(legacy_provider_id),
        "remote_model_id": "legacy-model",
    }
    assert "base_url" not in rendered["historical_environment"]
    with pytest.raises(ModelHistoryLoweringError, match="cannot be used"):
        lower_model_history([], target=historical)


def test_current_turn_snapshot_rejects_pre_migration_wide_versions() -> None:
    current = TurnContextSnapshot.from_metadata(_turn_snapshot())
    legacy_v3 = _turn_snapshot(version=3) | {
        "version": 3,
        "requested_model_route": {
            "schema_version": 2,
            "provider_id": str(uuid4()),
            "model_id": str(uuid4()),
            "remote_model_id": "old-model",
            "adapter_family": "openai",
            "compatibility": {
                "schema_version": 1,
                "adapter_family": "openai",
                "adapter_version": 1,
                "reasoning_effort": None,
                "thinking_mode": None,
            },
        },
    }
    stored = current.to_metadata()

    with pytest.raises(TurnContextSnapshotDecodeError, match="unsupported version"):
        TurnContextSnapshot.from_metadata(_turn_snapshot(version=2))
    with pytest.raises(TurnContextSnapshotDecodeError, match="unsupported version"):
        TurnContextSnapshot.from_metadata(legacy_v3)
    assert stored["version"] == 4
    assert "requested_model_route" not in stored
    assert TurnContextSnapshot.from_metadata(stored) == current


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


def test_current_runtime_rejects_pre_migration_wide_checkpoint_refs() -> None:
    current = _execution_ref()
    compatibility = current.compatibility.model_dump(mode="json")
    model_id = uuid4()
    version_two = AIMessage(
        content="old-v2",
        response_metadata={
            MODEL_EXECUTION_REF_METADATA_KEY: {
                "schema_version": 2,
                "provider_id": str(uuid4()),
                "model_id": str(model_id),
                "remote_model_id": "old-model",
                "adapter_family": compatibility["adapter_family"],
                "compatibility": compatibility,
                "compatibility_version": None,
                "reasoning_mode": None,
            }
        },
    )
    version_one = AIMessage(
        content="old-v1",
        response_metadata={
            MODEL_EXECUTION_REF_METADATA_KEY: {
                "schema_version": 1,
                "provider_id": str(uuid4()),
                "model_id": str(model_id),
                "remote_model_id": "old-model",
                "adapter_family": "openai_compatible",
                "compatibility_version": 1,
                "reasoning_mode": "medium",
                "compatibility": None,
            }
        },
    )

    with pytest.raises(ModelExecutionRefDecodeError):
        model_execution_ref_from_message(version_two)
    with pytest.raises(ModelExecutionRefDecodeError):
        model_execution_ref_from_message(version_one)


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


async def test_every_model_output_is_annotated_before_checkpointing(
    session_factory,
) -> None:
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
        session_factory=session_factory,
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


def test_legacy_sql_route_summary_round_trips_for_migration() -> None:
    admitted = _migration_execution_ref(model="admitted")
    summary = ModelRouteSummary(
        requested=admitted,
        actual=(admitted,),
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

    stored = metadata.model_dump(mode="json", exclude_unset=True)
    hydrated = AssistantMessageMetadataV4.model_validate(stored)

    assert hydrated.model_route == summary


def test_legacy_model_route_summary_remains_bounded_for_migration() -> None:
    segments = tuple(
        _migration_execution_ref(model=f"runtime-segment-{index}")
        for index in range(12)
    )

    summary = ModelRouteSummary(
        requested=segments[0],
        actual=segments,
    )

    assert summary.actual == segments
    with pytest.raises(ValueError, match="at most 12 items"):
        ModelRouteSummary(
            requested=segments[0],
            actual=(
                *segments,
                _migration_execution_ref(model="runtime-segment-overflow"),
            ),
        )
