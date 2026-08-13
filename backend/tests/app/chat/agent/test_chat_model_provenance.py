from __future__ import annotations

from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadataV3,
    assistant_metadata_from_storage,
    assistant_metadata_to_storage,
)
from app.chat.context.turn_context_snapshot import TurnContextSnapshot
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.llm_registry.provenance import (
    MODEL_EXECUTION_REF_METADATA_KEY,
    ModelExecutionRef,
    ModelExecutionRefDecodeError,
    model_execution_ref_from_message,
    model_execution_ref_from_route,
    model_route_summary,
)
from app.llm_registry.task_routing import ResolvedLlmRoute
from tests.app.chat.agent.checkpoint_test_support import _checkpoint_messages
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


def _execution_ref(*, model: str = "model-a") -> ModelExecutionRef:
    return ModelExecutionRef(
        provider_id=uuid4(),
        credential_id=uuid4(),
        model_id=uuid4(),
        remote_model_id=model,
        adapter_family="openai_compatible",
        reasoning_mode="medium",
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
        credential_id=uuid4(),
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
    assert ref.credential_id == route.credential_id
    assert ref.model_id == route.model_id
    assert ref.remote_model_id == route.remote_model_id
    assert ref.reasoning_mode == "high"
    assert secret not in rendered
    assert route.base_url not in rendered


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


def test_sql_assistant_model_route_summary_is_bounded_and_round_trips() -> None:
    requested = _execution_ref(model="requested")
    actual = _execution_ref(model="fallback")
    summary = model_route_summary(
        requested=requested,
        actual=(actual, actual, requested),
    )
    producer_id = uuid4()
    turn_id = uuid4()
    metadata = AssistantMessageMetadataV3(
        message_schema_version=3,
        canonical_checkpoint={
            "checkpoint_id": "checkpoint-route-summary",
            "turn_id": turn_id,
            "producer_assistant_run_id": producer_id,
        },
        model_route=summary,
    )

    stored = assistant_metadata_to_storage(metadata)
    hydrated = assistant_metadata_from_storage(stored, message_id=producer_id)

    assert summary.actual == (actual, requested)
    assert hydrated.model_route == summary
