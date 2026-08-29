from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.chat.context.snapshot import (
    ChatContextBreakdown,
    ChatContextRunAccumulator,
    estimated_snapshot_from_messages,
    reconcile_token_breakdown,
)
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.task_routing import ResolvedLlmRoute


def _route() -> ResolvedLlmRoute:
    return ResolvedLlmRoute(
        provider_slug="openai",
        adapter_family="openai",
        remote_model_id="model",
        base_url="https://example.test/v1",
        api_key_secret=ApiKeySecret("must-not-serialize"),
        context_limit_tokens=100_000,
        effective_compaction_threshold_tokens=90_000,
        compaction_threshold_source="default",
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
                AIMessage("", tool_calls=[{"name": "read", "args": {}, "id": "1"}]),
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


def test_snapshot_carries_bounded_compaction_lifecycle() -> None:
    accumulator = ChatContextRunAccumulator()
    accumulator.begin_compaction(before_tokens=120)
    assert accumulator.last_compaction is not None
    assert accumulator.last_compaction.status == "compacting"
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
    assert snapshot.last_compaction.status == "succeeded"
    assert snapshot.last_compaction.before_tokens == 120
    assert snapshot.last_compaction.after_tokens == 45
    assert snapshot.last_compaction.generation == 1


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


def test_tokenizer_and_fallback_keep_the_same_four_category_semantics() -> None:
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
    fallback = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=messages,
    )
    tokenized = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=messages,
        token_counter=lambda value: max(1, len(value.split())),
    )

    assert fallback is not None and tokenized is not None
    for breakdown in (fallback.breakdown, tokenized.breakdown):
        assert breakdown.input_tokens > 0
        assert breakdown.reasoning_tokens > 0
        assert breakdown.tool_call_tokens > 0
        assert breakdown.output_tokens > 0
        assert breakdown.total_tokens > 0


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
        token_counter=lambda value: len(value),
    )
    without_duplicate = estimated_snapshot_from_messages(
        thread_id=uuid4(),
        canonical_revision=1,
        route=_route(),
        messages=[message.model_copy(update={"additional_kwargs": {}})],
        token_counter=lambda value: len(value),
    )

    assert with_native is not None and without_duplicate is not None
    assert with_native.breakdown == without_duplicate.breakdown
    assert with_native.breakdown.reasoning_tokens > 0
    assert with_native.breakdown.tool_call_tokens > 0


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
