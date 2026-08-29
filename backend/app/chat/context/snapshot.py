"""Canonical active-context accounting contracts and deterministic projection."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Annotated, Any, Literal
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
import tiktoken

from app.llm_registry.task_routing import ResolvedLlmRoute
from doc_processing.llm_io.usage import NormalizedLlmUsage, normalize_llm_usage


NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveInt = Annotated[StrictInt, Field(ge=1)]
TokenCounter = Callable[[str], int]
EMPTY_TOOL_CONTRACT_FINGERPRINT = (
    "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
)


class _ContextModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        json_schema_serialization_defaults_required=True,
    )


class ChatContextBreakdown(_ContextModel):
    input_tokens: NonNegativeInt
    reasoning_tokens: NonNegativeInt
    tool_call_tokens: NonNegativeInt
    output_tokens: NonNegativeInt

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.reasoning_tokens
            + self.tool_call_tokens
            + self.output_tokens
        )


class ChatContextCompactionFacts(_ContextModel):
    status: Literal["compacting", "succeeded", "failed"]
    before_tokens: NonNegativeInt | None = None
    after_tokens: NonNegativeInt | None = None
    generation: NonNegativeInt
    updated_at: datetime


class ChatContextSnapshot(_ContextModel):
    """Secret-free active model-visible context at one canonical revision."""

    status: Literal["available"] = "available"
    thread_id: UUID
    canonical_revision: NonNegativeInt
    provider_slug: str = Field(min_length=1, max_length=64)
    remote_model_id: str = Field(min_length=1, max_length=512)
    context_limit_tokens: PositiveInt
    used_tokens: NonNegativeInt
    remaining_tokens: NonNegativeInt
    effective_compaction_threshold_tokens: PositiveInt
    compaction_threshold_source: Literal["default", "override"]
    breakdown: ChatContextBreakdown
    accounting_provenance: Literal["authoritative", "estimated"]
    breakdown_provenance: Literal["estimated"] = "estimated"
    tool_contract_fingerprint: str = Field(
        default=EMPTY_TOOL_CONTRACT_FINGERPRINT,
        pattern=r"^[0-9a-f]{64}$",
    )
    cached_input_tokens: NonNegativeInt | None = None
    updated_at: datetime
    last_compaction: ChatContextCompactionFacts | None = None

    @model_validator(mode="after")
    def validate_accounting_partition(self) -> "ChatContextSnapshot":
        if self.breakdown.total_tokens != self.used_tokens:
            raise ValueError("context breakdown must sum exactly to used tokens")
        if self.remaining_tokens != max(
            self.context_limit_tokens - self.used_tokens, 0
        ):
            raise ValueError(
                "remaining tokens must match the bounded context remainder"
            )
        if self.effective_compaction_threshold_tokens > self.context_limit_tokens:
            raise ValueError("compaction threshold must not exceed the context limit")
        return self


class ChatContextUnavailable(_ContextModel):
    status: Literal["unavailable"] = "unavailable"
    thread_id: UUID
    canonical_revision: NonNegativeInt
    provider_slug: str = Field(min_length=1, max_length=64)
    remote_model_id: str = Field(min_length=1, max_length=512)
    reason: Literal[
        "empty_thread",
        "context_limit_unavailable",
        "accounting_unavailable",
        "stale_revision",
    ]


type ChatContextRead = ChatContextSnapshot | ChatContextUnavailable


@dataclass(frozen=True, slots=True)
class _TokenWeights:
    input_tokens: int = 0
    reasoning_tokens: int = 0
    tool_call_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.reasoning_tokens
            + self.tool_call_tokens
            + self.output_tokens
        )

    def __add__(self, other: "_TokenWeights") -> "_TokenWeights":
        return _TokenWeights(
            input_tokens=self.input_tokens + other.input_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            tool_call_tokens=self.tool_call_tokens + other.tool_call_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True, slots=True)
class _AccountingBasis:
    request_weights: _TokenWeights
    response_weights: _TokenWeights
    usage: NormalizedLlmUsage
    tool_contract_fingerprint: str


class ChatContextRunAccumulator:
    """Process-owned final-call basis; repeated model rounds replace prior data."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        reasoning_detail_required: bool = False,
    ) -> None:
        self._token_counter = token_counter
        self._active_token_counter = token_counter
        self._reasoning_detail_required = reasoning_detail_required
        self._request_weights: _TokenWeights | None = None
        self._tool_contract_fingerprint: str | None = None
        self._basis: _AccountingBasis | None = None
        self._last_compaction: ChatContextCompactionFacts | None = None
        self._compaction_generation = 0

    def configure(
        self,
        *,
        token_counter: TokenCounter | None,
        reasoning_detail_required: bool,
    ) -> None:
        """Install admitted-run accounting facts before the first model call."""

        if self._request_weights is not None:
            raise RuntimeError("context accounting cannot change after a model call")
        self._token_counter = token_counter
        self._active_token_counter = token_counter
        self._reasoning_detail_required = reasoning_detail_required

    def record_request(self, request: Any) -> None:
        messages = list(getattr(request, "messages", ()) or ())
        system_message = getattr(request, "system_message", None)
        if system_message is not None:
            messages.insert(0, system_message)
        token_counter = self._token_counter
        self._active_token_counter = token_counter
        tools = list(getattr(request, "tools", ()) or ())
        self._request_weights = _weights_for_request(
            messages=messages,
            tools=tools,
            token_counter=token_counter,
        )
        self._tool_contract_fingerprint = tool_contract_fingerprint(tools)
        self._basis = None

    def record_response(self, response: Any) -> None:
        if self._request_weights is None or self._tool_contract_fingerprint is None:
            raise RuntimeError("context accounting response has no request basis")
        result = list(getattr(response, "result", ()) or ())
        response_weights = _weights_for_messages(
            result,
            token_counter=self._active_token_counter,
        )
        self._basis = _AccountingBasis(
            request_weights=self._request_weights,
            response_weights=response_weights,
            usage=_normalized_response_usage(result),
            tool_contract_fingerprint=self._tool_contract_fingerprint,
        )

    def estimate_request_tokens(self, request: Any) -> int:
        """Estimate one fully assembled request without changing final-call state."""

        messages = list(getattr(request, "messages", ()) or ())
        system_message = getattr(request, "system_message", None)
        if system_message is not None:
            messages.insert(0, system_message)
        tools = list(getattr(request, "tools", ()) or ())
        return _weights_for_request(
            messages=messages,
            tools=tools,
            token_counter=self._token_counter,
        ).total_tokens

    def begin_compaction(
        self,
        *,
        before_tokens: int,
        updated_at: datetime | None = None,
    ) -> None:
        """Publish the start of one bounded compaction attempt."""

        self._compaction_generation += 1
        self._last_compaction = ChatContextCompactionFacts(
            status="compacting",
            before_tokens=before_tokens,
            generation=self._compaction_generation,
            updated_at=updated_at or datetime.now(timezone.utc),
        )

    def succeed_compaction(
        self,
        *,
        after_tokens: int,
        updated_at: datetime | None = None,
    ) -> None:
        """Publish successful replacement for the active attempt."""

        current = self._require_active_compaction()
        self._last_compaction = current.model_copy(
            update={
                "status": "succeeded",
                "after_tokens": after_tokens,
                "updated_at": updated_at or datetime.now(timezone.utc),
            }
        )

    def fail_compaction(self, *, updated_at: datetime | None = None) -> None:
        """Publish failure without manufacturing an after-count."""

        current = self._require_active_compaction()
        self._last_compaction = current.model_copy(
            update={
                "status": "failed",
                "after_tokens": None,
                "updated_at": updated_at or datetime.now(timezone.utc),
            }
        )

    @property
    def last_compaction(self) -> ChatContextCompactionFacts | None:
        return self._last_compaction

    def _require_active_compaction(self) -> ChatContextCompactionFacts:
        current = self._last_compaction
        if current is None or current.status != "compacting":
            raise RuntimeError("context accounting has no active compaction")
        return current

    def snapshot(
        self,
        *,
        thread_id: UUID,
        canonical_revision: int,
        route: ResolvedLlmRoute,
        updated_at: datetime | None = None,
        last_compaction: ChatContextCompactionFacts | None = None,
    ) -> ChatContextSnapshot | None:
        limit = route.context_limit_tokens
        threshold = route.effective_compaction_threshold_tokens
        source = route.compaction_threshold_source
        if limit is None or threshold is None or source is None or self._basis is None:
            return None
        breakdown, provenance, cached_input_tokens = _resolve_breakdown(
            self._basis,
            reasoning_detail_required=(
                self._reasoning_detail_required
                or route.reasoning_effort is not None
                or route.reasoning_control_kind is not None
            ),
        )
        return ChatContextSnapshot(
            thread_id=thread_id,
            canonical_revision=canonical_revision,
            provider_slug=route.provider_slug,
            remote_model_id=route.remote_model_id,
            context_limit_tokens=limit,
            used_tokens=breakdown.total_tokens,
            remaining_tokens=max(limit - breakdown.total_tokens, 0),
            effective_compaction_threshold_tokens=threshold,
            compaction_threshold_source=source,
            breakdown=breakdown,
            accounting_provenance=provenance,
            tool_contract_fingerprint=self._basis.tool_contract_fingerprint,
            cached_input_tokens=cached_input_tokens,
            updated_at=updated_at or datetime.now(timezone.utc),
            last_compaction=(
                self._last_compaction if last_compaction is None else last_compaction
            ),
        )

    @property
    def has_basis(self) -> bool:
        return self._basis is not None


def estimated_snapshot_from_messages(
    *,
    thread_id: UUID,
    canonical_revision: int,
    route: ResolvedLlmRoute,
    messages: Sequence[BaseMessage],
    tools: Sequence[object] = (),
    updated_at: datetime | None = None,
    token_counter: TokenCounter | None = None,
) -> ChatContextSnapshot | None:
    """Reproject retained checkpoint context for a different concrete model."""

    if (
        route.context_limit_tokens is None
        or route.effective_compaction_threshold_tokens is None
        or route.compaction_threshold_source is None
    ):
        return None
    weights = _weights_for_request(
        messages=messages,
        tools=tools,
        token_counter=token_counter,
    )
    breakdown = _breakdown_from_weights(weights)
    return ChatContextSnapshot(
        thread_id=thread_id,
        canonical_revision=canonical_revision,
        provider_slug=route.provider_slug,
        remote_model_id=route.remote_model_id,
        context_limit_tokens=route.context_limit_tokens,
        used_tokens=breakdown.total_tokens,
        remaining_tokens=max(route.context_limit_tokens - breakdown.total_tokens, 0),
        effective_compaction_threshold_tokens=(
            route.effective_compaction_threshold_tokens
        ),
        compaction_threshold_source=route.compaction_threshold_source,
        breakdown=breakdown,
        accounting_provenance="estimated",
        tool_contract_fingerprint=tool_contract_fingerprint(tools),
        updated_at=updated_at or datetime.now(timezone.utc),
    )


def token_counter_for_route(route: ResolvedLlmRoute) -> TokenCounter | None:
    """Return a deterministic local tokenizer only for supported model IDs."""

    if route.adapter_family not in {"openai", "openai_compatible"}:
        return None
    model_id = route.remote_model_id.rsplit("/", 1)[-1]
    try:
        encoding = tiktoken.encoding_for_model(model_id)
    except KeyError:
        return None
    return lambda value: len(encoding.encode(value, disallowed_special=()))


def tool_contract_fingerprint(tools: Sequence[object]) -> str:
    serialized = json.dumps(
        [_tool_schema(tool) for tool in tools],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return sha256(serialized.encode("utf-8")).hexdigest()


def reconcile_token_breakdown(
    weights: ChatContextBreakdown, authoritative_total: int
) -> ChatContextBreakdown:
    """Reconcile proportional category weights, assigning residual to Input."""

    if isinstance(authoritative_total, bool) or authoritative_total < 0:
        raise ValueError("authoritative token total must be a nonnegative integer")
    weight_total = weights.total_tokens
    if authoritative_total == 0:
        return ChatContextBreakdown(
            input_tokens=0,
            reasoning_tokens=0,
            tool_call_tokens=0,
            output_tokens=0,
        )
    if weight_total == 0:
        return ChatContextBreakdown(
            input_tokens=authoritative_total,
            reasoning_tokens=0,
            tool_call_tokens=0,
            output_tokens=0,
        )
    reasoning = authoritative_total * weights.reasoning_tokens // weight_total
    tool_calls = authoritative_total * weights.tool_call_tokens // weight_total
    output = authoritative_total * weights.output_tokens // weight_total
    input_tokens = authoritative_total - reasoning - tool_calls - output
    return ChatContextBreakdown(
        input_tokens=input_tokens,
        reasoning_tokens=reasoning,
        tool_call_tokens=tool_calls,
        output_tokens=output,
    )


def _resolve_breakdown(
    basis: _AccountingBasis,
    *,
    reasoning_detail_required: bool,
) -> tuple[ChatContextBreakdown, Literal["authoritative", "estimated"], int | None]:
    usage = basis.usage
    input_tokens = _valid_usage_count(usage.input_tokens)
    output_tokens = _valid_usage_count(usage.output_tokens)
    reasoning_tokens = _valid_usage_count(usage.reasoning_tokens)
    request_has_content = basis.request_weights.total_tokens > 0
    response_has_content = basis.response_weights.total_tokens > 0
    if (
        input_tokens is None
        or output_tokens is None
        or (request_has_content and input_tokens == 0)
        or (response_has_content and output_tokens == 0)
    ):
        combined = basis.request_weights + basis.response_weights
        return (
            _breakdown_from_weights(combined),
            "estimated",
            _valid_usage_count(usage.cached_input_tokens),
        )

    request = reconcile_token_breakdown(
        _breakdown_from_weights(basis.request_weights), input_tokens
    )
    if reasoning_tokens is None and reasoning_detail_required:
        response = _breakdown_from_weights(basis.response_weights)
        return (
            _combine_breakdowns(request, response),
            "estimated",
            _valid_usage_count(usage.cached_input_tokens),
        )
    retained_reasoning = basis.response_weights.reasoning_tokens > 0
    nonretained_reasoning = (
        0
        if retained_reasoning or reasoning_tokens is None
        else min(reasoning_tokens, output_tokens)
    )
    retained_output_total = output_tokens - nonretained_reasoning
    response = reconcile_token_breakdown(
        _breakdown_from_weights(basis.response_weights), retained_output_total
    )
    return (
        _combine_breakdowns(request, response),
        "authoritative",
        _valid_usage_count(usage.cached_input_tokens),
    )


def _combine_breakdowns(
    request: ChatContextBreakdown,
    response: ChatContextBreakdown,
) -> ChatContextBreakdown:
    return ChatContextBreakdown(
        input_tokens=request.input_tokens + response.input_tokens,
        reasoning_tokens=request.reasoning_tokens + response.reasoning_tokens,
        tool_call_tokens=request.tool_call_tokens + response.tool_call_tokens,
        output_tokens=request.output_tokens + response.output_tokens,
    )


def _valid_usage_count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _weights_for_request(
    *,
    messages: Sequence[object],
    tools: Sequence[object],
    token_counter: TokenCounter | None,
) -> _TokenWeights:
    message_weights = _weights_for_messages(messages, token_counter=token_counter)
    tool_weight = sum(
        _serialized_weight(_tool_schema(tool), token_counter=token_counter)
        for tool in tools
    )
    return message_weights + _TokenWeights(input_tokens=tool_weight)


def _weights_for_messages(
    messages: Sequence[object], *, token_counter: TokenCounter | None
) -> _TokenWeights:
    weights = _TokenWeights()
    for message in messages:
        weights += _weights_for_message(message, token_counter=token_counter)
    return weights


def _weights_for_message(
    message: object, *, token_counter: TokenCounter | None
) -> _TokenWeights:
    if not isinstance(message, BaseMessage):
        return _TokenWeights(
            input_tokens=_serialized_weight(message, token_counter=token_counter)
        )
    envelope = {
        "type": message.type,
        "name": message.name,
        "id": message.id,
    }
    envelope_weight = _serialized_weight(envelope, token_counter=token_counter)
    if isinstance(message, ToolMessage):
        return _TokenWeights(
            tool_call_tokens=envelope_weight
            + _serialized_weight(message.content, token_counter=token_counter)
        )
    if isinstance(message, AIMessage):
        reasoning_content, content_tool_calls, visible_content = _partition_ai_content(
            message
        )
        return _TokenWeights(
            reasoning_tokens=_serialized_weight(
                reasoning_content, token_counter=token_counter
            ),
            tool_call_tokens=_serialized_weight(
                [
                    *content_tool_calls,
                    *message.tool_calls,
                    *message.invalid_tool_calls,
                ],
                token_counter=token_counter,
            ),
            output_tokens=envelope_weight
            + _serialized_weight(visible_content, token_counter=token_counter),
        )
    return _TokenWeights(
        input_tokens=envelope_weight
        + _serialized_weight(message.content, token_counter=token_counter)
    )


def _partition_ai_content(
    message: AIMessage,
) -> tuple[list[object], list[object], list[object]]:
    reasoning: list[object] = []
    tool_calls: list[object] = []
    visible: list[object] = []
    content = message.content
    values = content if isinstance(content, list) else [content]
    for item in values:
        block = item
        kind = block.get("type") if isinstance(block, Mapping) else None
        if kind == "non_standard" and isinstance(block, Mapping):
            nested = block.get("value")
            if isinstance(nested, Mapping):
                block = nested
                kind = block.get("type")
        if kind in {
            "reasoning",
            "reasoning_content",
            "thinking",
            "redacted_thinking",
        } or (
            isinstance(block, Mapping) and ("reasoning" in block or "thinking" in block)
        ):
            reasoning.append(block)
        elif kind in {
            "code_interpreter_call",
            "computer_call",
            "function_call",
            "function_call_output",
            "server_tool_call",
            "server_tool_result",
            "tool_call",
            "tool_call_chunk",
            "tool_use",
            "web_search_call",
        }:
            tool_calls.append(block)
        else:
            visible.append(block)
    additional_reasoning = message.additional_kwargs.get("reasoning_content")
    if additional_reasoning is not None and not reasoning:
        reasoning.append(additional_reasoning)
    for key in ("function_call", "tool_calls"):
        additional_tool_payload = message.additional_kwargs.get(key)
        if additional_tool_payload is not None:
            tool_calls.append(additional_tool_payload)
    return reasoning, tool_calls, visible


def _tool_schema(tool: object) -> object:
    if isinstance(tool, Mapping):
        return tool
    name = getattr(tool, "name", type(tool).__name__)
    description = getattr(tool, "description", None)
    schema: object = None
    get_input_schema = getattr(tool, "get_input_schema", None)
    if callable(get_input_schema):
        try:
            input_schema = get_input_schema()
            model_json_schema = getattr(input_schema, "model_json_schema", None)
            if callable(model_json_schema):
                schema = model_json_schema()
        except Exception:
            schema = None
    return {"name": name, "description": description, "input_schema": schema}


def _serialized_weight(value: object, *, token_counter: TokenCounter | None) -> int:
    if value in (None, "", [], {}, ()):
        return 0
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    if token_counter is not None:
        try:
            count = token_counter(serialized)
        except Exception:
            count = None
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            return count
    return max(1, (len(serialized) + 3) // 4)


def _normalized_response_usage(messages: Sequence[object]) -> NormalizedLlmUsage:
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        response_metadata = message.response_metadata
        if isinstance(response_metadata, Mapping):
            for key in ("token_usage", "usage"):
                if response_metadata.get(key) is not None:
                    try:
                        return normalize_llm_usage(response_metadata[key])
                    except (TypeError, ValueError):
                        break
        if message.usage_metadata:
            try:
                return normalize_llm_usage(message.usage_metadata)
            except (TypeError, ValueError):
                pass
    return normalize_llm_usage(None)


def _breakdown_from_weights(weights: _TokenWeights) -> ChatContextBreakdown:
    return ChatContextBreakdown(
        input_tokens=weights.input_tokens,
        reasoning_tokens=weights.reasoning_tokens,
        tool_call_tokens=weights.tool_call_tokens,
        output_tokens=weights.output_tokens,
    )
