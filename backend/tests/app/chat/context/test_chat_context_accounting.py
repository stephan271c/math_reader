from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import app.chat.context.snapshot as snapshot_module
from app.chat.agent.model_history_lowering import lower_model_history
from app.chat.agent.pdf_chat import MAX_CONTEXT_ANCHORS, _PdfChatAgentAdapter
from app.chat.context.checkpoint_context import CHECKPOINT_CONTEXT_FACTS_KEY
from app.chat.context.snapshot import (
    ChatContextBreakdown,
    ChatContextProviderAnchor,
    ChatContextRunAccumulator,
    estimated_serialized_tokens,
    estimated_snapshot_from_messages,
    estimated_tokens_for_messages,
    reconcile_token_breakdown,
)
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.provenance import (
    MODEL_EXECUTION_REF_METADATA_KEY,
    environment_model_execution_ref,
)
from app.llm_registry.model_context import ResolvedModelContext
from app.llm_registry.task_routing import ResolvedLlmRoute


def _route() -> ResolvedLlmRoute:
    return ResolvedLlmRoute(
        provider_slug="openai",
        adapter_family="openai",
        remote_model_id="model",
        base_url="https://example.test/v1",
        api_key_secret=ApiKeySecret("must-not-serialize"),
        model_context=ResolvedModelContext(100_000, 90_000, "default"),
    )


def _request(messages, *, tools=()):
    return SimpleNamespace(
        messages=list(messages),
        system_message=None,
        tools=list(tools),
    )


def _response(message: AIMessage):
    return SimpleNamespace(result=[message])


def test_proportional_reconciliation_assigns_all_residual_to_input() -> None:
    reconciled = reconcile_token_breakdown(
        ChatContextBreakdown(
            input_tokens=1,
            reasoning_tokens=1,
            tool_call_tokens=1,
            output_tokens=1,
        ),
        7,
    )

    assert reconciled == ChatContextBreakdown(
        input_tokens=4,
        reasoning_tokens=1,
        tool_call_tokens=1,
        output_tokens=1,
    )
    assert reconciled.total_tokens == 7


def test_repeated_model_rounds_replace_instead_of_sum_prompt_usage() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.record_request(_request([HumanMessage("first")]))
    accumulator.record_response(
        _response(
            AIMessage(
                "tool call",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
            )
        )
    )

    accumulator.record_request(
        _request(
            [
                HumanMessage("first"),
                AIMessage(
                    "",
                    tool_calls=[{"name": "read", "args": {"page": 1}, "id": "1"}],
                ),
                ToolMessage('{"answer": 42}', tool_call_id="1"),
            ]
        )
    )
    accumulator.record_response(
        _response(
            AIMessage(
                "done",
                usage_metadata={
                    "input_tokens": 18,
                    "output_tokens": 3,
                    "total_tokens": 21,
                },
            )
        )
    )
    snapshot = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=2,
        route=_route(),
    )

    assert snapshot is not None
    assert snapshot.used_tokens == 21
    assert snapshot.used_tokens != 10 + 18 + 2 + 3
    assert snapshot.breakdown.total_tokens == snapshot.used_tokens
    assert snapshot.breakdown.tool_call_tokens > 0
    assert snapshot.accounting_provenance == "authoritative"
    assert accumulator.provider_anchor_tokens == 21


def test_completed_tool_results_are_the_only_delta_after_provider_anchor() -> None:
    accumulator = ChatContextRunAccumulator()
    question = HumanMessage("question")
    tool_call = AIMessage(
        "",
        tool_calls=[{"name": "read", "args": {"page": 2}, "id": "call-1"}],
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
        },
    )
    first = _request([question], tools=[{"name": "read"}])
    accumulator.record_request(first)
    accumulator.record_response(_response(tool_call))
    result = ToolMessage("result" * 40, tool_call_id="call-1")

    projected = accumulator.estimate_request_tokens(
        _request([question, tool_call, result], tools=[{"name": "read"}])
    )

    expected_delta = estimated_tokens_for_messages([result])
    assert accumulator.provider_anchor_tokens == 120
    assert accumulator.known_delta_tokens == expected_delta
    assert projected == 120 + expected_delta


def test_next_turn_reuses_process_local_anchor_for_only_new_messages() -> None:
    first_turn = ChatContextRunAccumulator()
    question = HumanMessage("first question")
    answer = AIMessage(
        "first answer",
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
        },
    )
    tools = [{"name": "lookup", "description": "current contract"}]
    first_turn.record_request(_request([question], tools=tools))
    first_turn.record_response(_response(answer))
    anchor = first_turn.export_provider_anchor()
    assert anchor is not None
    assert set(anchor.__dataclass_fields__) == {
        "message_count",
        "message_digest",
        "tool_digest",
        "used_tokens",
    }
    assert len(anchor.message_digest) == 64
    assert len(anchor.tool_digest) == 64

    next_turn = ChatContextRunAccumulator()
    next_turn.seed_provider_anchor(anchor)
    generated_context = SystemMessage("current workspace context")
    follow_up = HumanMessage("follow-up question")

    projected = next_turn.estimate_request_tokens(
        _request([question, answer, generated_context, follow_up], tools=tools)
    )

    expected_delta = estimated_tokens_for_messages([generated_context, follow_up])
    assert projected == 120 + expected_delta
    assert next_turn.known_delta_tokens == expected_delta


def test_changed_tool_contract_resets_provider_anchor_without_a_fingerprint() -> None:
    accumulator = ChatContextRunAccumulator()
    question = HumanMessage("question")
    answer = AIMessage(
        "answer",
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
        },
    )
    accumulator.record_request(
        _request([question], tools=[{"name": "lookup", "description": "old"}])
    )
    accumulator.record_response(_response(answer))

    projected = accumulator.estimate_request_tokens(
        _request(
            [question, answer],
            tools=[{"name": "lookup", "description": "new"}],
        )
    )

    assert projected > 0
    assert accumulator.provider_anchor_tokens is None
    assert accumulator.known_delta_tokens == 0


def test_snapshot_carries_only_terminal_successful_compaction_facts() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.begin_compaction(before_tokens=120)
    assert accumulator.last_compaction is None
    accumulator.succeed_compaction(after_tokens=45)
    accumulator.record_request(_request([HumanMessage("compacted question")]))
    accumulator.record_response(_response(AIMessage("answer")))

    snapshot = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=3,
        route=_route(),
    )

    assert snapshot is not None
    assert snapshot.last_compaction is not None
    assert snapshot.last_compaction.before_tokens == 120
    assert snapshot.last_compaction.after_tokens == 45

    accumulator.begin_compaction(before_tokens=60)
    accumulator.fail_compaction()
    assert accumulator.last_compaction == snapshot.last_compaction


def test_legacy_compaction_lifecycle_hydrates_only_terminal_success() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.record_request(_request([HumanMessage("question")]))
    accumulator.record_response(_response(AIMessage("answer")))
    snapshot = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=2,
        route=_route(),
    )
    assert snapshot is not None
    raw = snapshot.model_dump(mode="json")
    raw["last_compaction"] = {
        "status": "succeeded",
        "before_tokens": 100,
        "after_tokens": 40,
        "generation": 3,
        "updated_at": "2026-08-29T12:00:00Z",
    }

    hydrated = snapshot_module.ChatContextSnapshot.model_validate(raw)

    assert hydrated.last_compaction is not None
    assert hydrated.last_compaction.before_tokens == 100
    assert hydrated.last_compaction.after_tokens == 40

    raw["last_compaction"] = {
        "status": "failed",
        "before_tokens": 100,
        "after_tokens": None,
        "generation": 4,
        "updated_at": "2026-08-29T12:00:00Z",
    }
    assert (
        snapshot_module.ChatContextSnapshot.model_validate(raw).last_compaction is None
    )


def test_hidden_reasoning_count_informs_total_without_exposing_content() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.record_request(_request([HumanMessage("question")]))
    accumulator.record_response(
        _response(
            AIMessage(
                "visible",
                usage_metadata={
                    "input_tokens": 20,
                    "output_tokens": 12,
                    "total_tokens": 32,
                    "output_token_details": {"reasoning": 7},
                },
                response_metadata={"hidden_reasoning": "private chain of thought"},
            )
        )
    )
    snapshot = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=2,
        route=_route(),
    )

    assert snapshot is not None
    assert snapshot.used_tokens == 25
    assert "private chain of thought" not in snapshot.model_dump_json()
    assert "must-not-serialize" not in snapshot.model_dump_json()


def test_fallback_estimate_is_deterministic_for_math_code_and_tool_json() -> None:
    messages = [
        SystemMessage("Use $\\int_0^1 x^2 dx$ and cite sources."),
        HumanMessage('```python\nprint({"x": 1})\n```'),
        AIMessage(
            "", tool_calls=[{"name": "lookup", "args": {"x": [1, 2]}, "id": "c"}]
        ),
        ToolMessage('{"result":"bounded"}', tool_call_id="c"),
        AIMessage("The answer is $1/3$."),
    ]
    first = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=4,
        route=_route(),
        messages=messages,
    )
    second = estimated_snapshot_from_messages(
        thread_id=first.thread_id if first is not None else uuid4(),
        canonical_revision=4,
        route=_route(),
        messages=messages,
    )

    assert first is not None and second is not None
    assert first.used_tokens == second.used_tokens
    assert first.breakdown == second.breakdown
    assert 0 < first.used_tokens < 10_000
    assert first.breakdown.input_tokens > 0
    assert first.breakdown.tool_call_tokens > 0
    assert first.breakdown.output_tokens > 0
    assert first.accounting_provenance == "estimated"


def test_characters_per_four_estimator_keeps_four_category_semantics() -> None:
    messages = [
        HumanMessage("question"),
        AIMessage(
            [
                {"type": "reasoning", "reasoning": "retained"},
                {"type": "text", "text": "answer"},
            ],
            tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "1"}],
        ),
        ToolMessage("result", tool_call_id="1"),
    ]
    snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=messages,
    )

    assert snapshot is not None
    assert snapshot.breakdown.input_tokens > 0
    assert snapshot.breakdown.reasoning_tokens > 0
    assert snapshot.breakdown.tool_call_tokens > 0
    assert snapshot.breakdown.output_tokens > 0
    assert snapshot.breakdown.total_tokens > 0


def test_characters_per_four_rounding_is_defined_once() -> None:
    assert estimated_serialized_tokens("ab") == 1
    assert estimated_serialized_tokens("abc") == 2
    assert estimated_serialized_tokens("") == 0


def test_fallback_estimate_includes_all_lowered_provider_metadata() -> None:
    portable = AIMessage(content="answer")
    provider_native = AIMessage(
        content="answer",
        response_metadata={
            MODEL_EXECUTION_REF_METADATA_KEY: environment_model_execution_ref(
                provider="origin",
                model="source-model",
                adapter_family="openai",
            ).model_dump(mode="json"),
            "opaque": {"nested_value_without_a_replayable_name": "n" * 400},
        },
    )
    [lowered] = lower_model_history(
        [provider_native],
        target=environment_model_execution_ref(
            provider="target",
            model="target-model",
            adapter_family="openai",
        ),
    )

    assert (
        lowered.response_metadata["opaque"]
        == (provider_native.response_metadata["opaque"])
    )
    assert snapshot_module._message_payload(lowered).value["response_metadata"] == {
        "opaque": provider_native.response_metadata["opaque"]
    }
    assert estimated_tokens_for_messages([lowered]) > (
        estimated_tokens_for_messages([portable])
    )


def test_fallback_estimate_excludes_only_application_execution_provenance() -> None:
    portable = AIMessage(content="answer")
    with_execution_provenance = AIMessage(
        content="answer",
        response_metadata={
            MODEL_EXECUTION_REF_METADATA_KEY: environment_model_execution_ref(
                provider="test",
                model="same-model",
                adapter_family="test",
            ).model_dump(mode="json"),
            CHECKPOINT_CONTEXT_FACTS_KEY: {"large": "application state " * 100},
        },
    )

    assert estimated_tokens_for_messages([with_execution_provenance]) == (
        estimated_tokens_for_messages([portable])
    )


def test_encrypted_reasoning_changes_category_without_changing_aggregate() -> None:
    encrypted = "opaque-encrypted-reasoning-" + "x" * 400
    native = AIMessage(
        content="answer",
        additional_kwargs={"encrypted_content": encrypted},
    )
    accounted = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[native],
    )
    input_classified = native.model_copy(
        update={"additional_kwargs": {"ordinary__content": encrypted}}
    )
    baseline = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[input_classified],
    )

    assert accounted is not None and baseline is not None
    assert snapshot_module._message_payload(native).value["additional_kwargs"] == {
        "encrypted_content": encrypted
    }
    assert accounted.used_tokens == baseline.used_tokens
    assert accounted.breakdown.reasoning_tokens > 0
    assert accounted.breakdown.reasoning_tokens > baseline.breakdown.reasoning_tokens
    assert accounted.breakdown.input_tokens < baseline.breakdown.input_tokens


def test_incompatible_lowering_removes_encrypted_continuation_from_accounting() -> None:
    origin = environment_model_execution_ref(
        provider="origin",
        model="source-model",
        adapter_family="openai",
    )
    message = AIMessage(
        content="portable answer",
        additional_kwargs={"encrypted_content": "secret-ciphertext-" + "x" * 400},
        response_metadata={
            MODEL_EXECUTION_REF_METADATA_KEY: origin.model_dump(mode="json"),
            "opaque_native_state": {"continuation": "y" * 400},
        },
    )
    [lowered] = lower_model_history(
        [message],
        target=environment_model_execution_ref(
            provider="target",
            model="target-model",
            adapter_family="anthropic",
        ),
    )

    projection = snapshot_module._message_payload(lowered)
    snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[lowered],
    )

    assert snapshot is not None
    assert "encrypted_content" not in projection.value.get("additional_kwargs", {})
    assert "opaque_native_state" not in projection.value.get("response_metadata", {})
    assert snapshot.breakdown.reasoning_tokens == 0


def test_category_collection_framing_is_input_residual() -> None:
    payload = snapshot_module._CategorizedPayload(
        value={"content": ["reason", "answer"]},
        reasoning_parts=("reason",),
        output_parts=("answer",),
    )

    weights = payload.weights()

    assert weights.reasoning_tokens == snapshot_module._serialized_character_count(
        "reason"
    )
    assert weights.output_tokens == snapshot_module._serialized_character_count(
        "answer"
    )
    assert weights.input_tokens > 0
    assert weights.total_tokens == snapshot_module._serialized_character_count(
        payload.value
    )


def test_live_terminal_fallback_and_offline_share_one_provider_visible_projection() -> (
    None
):
    thread_id = uuid4()
    question = HumanMessage(
        "question",
        additional_kwargs={"provider_input_id": "input-" + "x" * 100},
    )
    answer = AIMessage(
        "answer",
        response_metadata={"provider_continuation": "continuation-" + "y" * 200},
    )
    tools = [{"name": "lookup", "description": "schema"}]
    accumulator = ChatContextRunAccumulator()
    request = _request([question], tools=tools)

    live_tokens = accumulator.estimate_request_tokens(request)
    accumulator.record_request(request)
    accumulator.record_response(_response(answer))
    terminal = accumulator.snapshot(
        thread_id=thread_id,
        canonical_revision=2,
        route=_route(),
    )
    offline = estimated_snapshot_from_messages(
        thread_id=thread_id,
        canonical_revision=2,
        route=_route(),
        messages=[question, answer],
        tools=tools,
    )

    assert terminal is not None and offline is not None
    assert live_tokens < offline.used_tokens
    assert terminal.accounting_provenance == "estimated"
    assert terminal.used_tokens == offline.used_tokens
    assert terminal.breakdown == offline.breakdown


def test_native_and_normalized_tool_call_duplicates_are_counted_once() -> None:
    native_call = {
        "type": "tool_use",
        "id": "call-1",
        "name": "lookup",
        "input": {"query": "same"},
    }
    normalized_call = {
        "id": "call-1",
        "name": "lookup",
        "args": {"query": "same"},
    }
    duplicated = AIMessage([native_call], tool_calls=[normalized_call])
    native_only = AIMessage([native_call])

    duplicated_snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[duplicated],
    )
    native_snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[native_only],
    )

    assert duplicated_snapshot is not None and native_snapshot is not None
    assert duplicated_snapshot.used_tokens == native_snapshot.used_tokens
    assert duplicated_snapshot.breakdown == native_snapshot.breakdown


def test_wrapped_native_and_normalized_tool_call_duplicates_are_counted_once() -> None:
    native_call = {
        "type": "tool_use",
        "id": "call-1",
        "name": "lookup",
        "input": {"query": "same"},
    }
    wrapped_call = {"type": "non_standard", "value": native_call}
    normalized_call = {
        "id": "call-1",
        "name": "lookup",
        "args": {"query": "same"},
    }
    duplicated = AIMessage([wrapped_call], tool_calls=[normalized_call])
    native_only = AIMessage([wrapped_call])

    duplicated_snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[duplicated],
    )
    native_snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[native_only],
    )

    assert duplicated_snapshot is not None and native_snapshot is not None
    assert duplicated_snapshot.used_tokens == native_snapshot.used_tokens
    assert duplicated_snapshot.breakdown == native_snapshot.breakdown


def test_compact_provider_anchor_rejects_a_mismatched_prefix() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.seed_provider_anchor(
        ChatContextProviderAnchor(
            message_count=1,
            message_digest="0" * 64,
            tool_digest="0" * 64,
            used_tokens=500,
        )
    )

    projected = accumulator.estimate_request_tokens(
        _request([HumanMessage("different canonical prefix")])
    )

    assert projected > 0
    assert projected != 500
    assert accumulator.provider_anchor_tokens is None


def test_agent_retains_only_the_latest_bounded_anchor_per_thread_and_model() -> None:
    adapter: Any = object.__new__(_PdfChatAgentAdapter)
    adapter._context_anchors = OrderedDict()
    execution_ref = environment_model_execution_ref(
        provider="test",
        model="same-model",
        adapter_family="test",
    )
    first = ChatContextProviderAnchor(1, "1" * 64, "2" * 64, 10)
    latest = ChatContextProviderAnchor(2, "3" * 64, "4" * 64, 20)
    thread_id = uuid4()

    adapter.store_context_anchor(
        thread_id=thread_id,
        checkpoint_id="checkpoint-1",
        execution_ref=execution_ref,
        anchor=first,
    )
    adapter.store_context_anchor(
        thread_id=thread_id,
        checkpoint_id="checkpoint-2",
        execution_ref=execution_ref,
        anchor=latest,
    )

    assert len(adapter._context_anchors) == 1
    assert (
        adapter.context_anchor_for_checkpoint(
            thread_id=thread_id,
            checkpoint_id="checkpoint-1",
            execution_ref=execution_ref,
        )
        is None
    )
    assert (
        adapter.context_anchor_for_checkpoint(
            thread_id=thread_id,
            checkpoint_id="checkpoint-2",
            execution_ref=execution_ref,
        )
        is latest
    )

    for index in range(MAX_CONTEXT_ANCHORS + 2):
        adapter.store_context_anchor(
            thread_id=uuid4(),
            checkpoint_id=f"abandoned-{index}",
            execution_ref=execution_ref,
            anchor=latest,
        )

    assert len(adapter._context_anchors) == MAX_CONTEXT_ANCHORS
    assert all(
        not hasattr(stored.anchor, "message_payloads")
        and not hasattr(stored.anchor, "tool_payloads")
        for stored in adapter._context_anchors.values()
    )


def test_native_reasoning_is_not_counted_twice_and_content_tool_calls_are_tools() -> (
    None
):
    message = AIMessage(
        [
            {"type": "reasoning", "reasoning": "same retained reasoning"},
            {"type": "tool_use", "name": "lookup", "input": {"q": "x"}},
            {"type": "text", "text": "visible"},
        ],
        additional_kwargs={"reasoning_content": "same retained reasoning"},
    )
    with_native = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[message],
    )
    without_duplicate = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[message.model_copy(update={"additional_kwargs": {}})],
    )

    assert with_native is not None and without_duplicate is not None
    assert with_native.breakdown == without_duplicate.breakdown
    assert with_native.breakdown.reasoning_tokens > 0
    assert with_native.breakdown.tool_call_tokens > 0


def test_distinct_additional_reasoning_is_retained_with_native_reasoning() -> None:
    native_only = AIMessage(
        [{"type": "reasoning", "reasoning": "native retained reasoning"}]
    )
    with_distinct_additional = native_only.model_copy(
        update={
            "additional_kwargs": {
                "reasoning_content": "distinct provider reasoning " * 40
            }
        }
    )

    native_snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[native_only],
    )
    combined_snapshot = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[with_distinct_additional],
    )

    assert native_snapshot is not None and combined_snapshot is not None
    assert combined_snapshot.used_tokens > native_snapshot.used_tokens
    assert (
        combined_snapshot.breakdown.reasoning_tokens
        > native_snapshot.breakdown.reasoning_tokens
    )


def test_invalid_provider_usage_degrades_to_estimate_without_false_zero() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.record_request(_request([HumanMessage("question")]))
    accumulator.record_response(
        _response(
            AIMessage(
                "answer",
                response_metadata={
                    "usage": {"prompt_tokens": -1, "completion_tokens": 0}
                },
            )
        )
    )

    snapshot = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
    )

    assert snapshot is not None
    assert snapshot.accounting_provenance == "estimated"
    assert snapshot.used_tokens > 0
    assert accumulator.provider_anchor_tokens is None


def test_reasoning_route_without_provider_detail_is_marked_estimated() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.record_request(_request([HumanMessage("question")]))
    accumulator.record_response(
        _response(
            AIMessage(
                "answer",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "total_tokens": 14,
                },
            )
        )
    )
    route = replace(
        _route(),
        reasoning_control_kind="effort",
        reasoning_effort="medium",
    )

    snapshot = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=1,
        route=route,
    )

    assert snapshot is not None
    assert snapshot.accounting_provenance == "estimated"


def test_detailed_projection_is_cached_at_terminal_settlement(monkeypatch) -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.record_request(_request([HumanMessage("question")]))
    accumulator.record_response(
        _response(
            AIMessage(
                "answer",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
            )
        )
    )
    calls = 0
    original = snapshot_module._weights_for_request

    def counted(**kwargs):
        nonlocal calls
        calls += 1
        return original(**kwargs)

    monkeypatch.setattr(snapshot_module, "_weights_for_request", counted)

    first = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
    )
    second = accumulator.snapshot(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
    )

    assert first is not None and second is not None
    assert calls == 1
