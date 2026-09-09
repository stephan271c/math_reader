"""Canonical active-context accounting contracts and deterministic projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Annotated, Any, Literal
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

from app.chat.context.checkpoint_context import CHECKPOINT_CONTEXT_FACTS_KEY
from app.llm_registry.provenance import MODEL_EXECUTION_REF_METADATA_KEY
from app.llm_registry.task_routing import ResolvedLlmRoute
from doc_processing.llm_io.usage import NormalizedLlmUsage, normalize_llm_usage


NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveInt = Annotated[StrictInt, Field(ge=1)]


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
    before_tokens: NonNegativeInt
    after_tokens: NonNegativeInt
    updated_at: datetime


@dataclass(slots=True)
class ChatContextRetrySafety:
    """Run-owned evidence that closes ordinary overflow retry eligibility."""

    assistant_output_accepted: bool = False
    tool_executed: bool = False

    @property
    def can_retry(self) -> bool:
        return not self.assistant_output_accepted and not self.tool_executed

    def accept_assistant_output(self) -> None:
        self.assistant_output_accepted = True

    def record_tool_execution(self) -> None:
        self.tool_executed = True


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
    cached_input_tokens: NonNegativeInt | None = None
    updated_at: datetime
    last_compaction: ChatContextCompactionFacts | None = None

    @field_validator("last_compaction", mode="before")
    @classmethod
    def hydrate_terminal_legacy_compaction_facts(cls, value: object) -> object:
        if not isinstance(value, Mapping) or "status" not in value:
            return value
        if value.get("status") != "succeeded":
            return None
        return {
            key: value[key]
            for key in ("before_tokens", "after_tokens", "updated_at")
            if key in value
        }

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
    request_messages: tuple[object, ...]
    tools: tuple[object, ...]
    response_messages: tuple[object, ...]
    usage: NormalizedLlmUsage


@dataclass(frozen=True, slots=True)
class _RequestProjection:
    message_payloads: tuple[object, ...]
    tool_payloads: tuple[object, ...]
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class ChatContextProviderAnchor:
    """Process-local provider usage anchored to an exact model-visible prefix."""

    message_count: int
    message_digest: str
    tool_digest: str
    used_tokens: int


@dataclass(frozen=True, slots=True)
class _CategorizedPayload:
    """One canonical model-visible serialization plus its semantic partition."""

    value: object
    input_parts: tuple[object, ...] = ()
    reasoning_parts: tuple[object, ...] = ()
    tool_call_parts: tuple[object, ...] = ()
    output_parts: tuple[object, ...] = ()

    def weights(self) -> _TokenWeights:
        direct = _TokenWeights(
            input_tokens=_serialized_parts_character_count(self.input_parts),
            reasoning_tokens=_serialized_parts_character_count(self.reasoning_parts),
            tool_call_tokens=_serialized_parts_character_count(self.tool_call_parts),
            output_tokens=_serialized_parts_character_count(self.output_parts),
        )
        protocol_residual = max(
            _serialized_character_count(self.value) - direct.total_tokens,
            0,
        )
        return _TokenWeights(
            input_tokens=direct.input_tokens + protocol_residual,
            reasoning_tokens=direct.reasoning_tokens,
            tool_call_tokens=direct.tool_call_tokens,
            output_tokens=direct.output_tokens,
        )


class ChatContextRunAccumulator:
    """Provider anchor plus cheap additions for one admitted graph invocation."""

    def __init__(
        self,
        *,
        reasoning_detail_required: bool = False,
    ) -> None:
        self._reasoning_detail_required = reasoning_detail_required
        self._provider_anchor: ChatContextProviderAnchor | None = None
        self._known_delta_tokens = 0
        self._request_projection: _RequestProjection | None = None
        self._request_object: Any | None = None
        self._request_messages: tuple[object, ...] | None = None
        self._request_tools: tuple[object, ...] | None = None
        self._basis: _AccountingBasis | None = None
        self._resolved_basis: (
            tuple[
                bool,
                ChatContextBreakdown,
                Literal["authoritative", "estimated"],
                int | None,
            ]
            | None
        ) = None
        self._last_compaction: ChatContextCompactionFacts | None = None
        self._pending_compaction_before_tokens: int | None = None

    def configure(
        self,
        *,
        reasoning_detail_required: bool,
    ) -> None:
        """Install admitted-run accounting facts before the first model call."""

        if self._request_messages is not None:
            raise RuntimeError("context accounting cannot change after a model call")
        self._reasoning_detail_required = reasoning_detail_required

    def seed_provider_anchor(self, anchor: ChatContextProviderAnchor) -> None:
        """Reuse a comparable provider anchor before this run's first model call."""

        if self._request_messages is not None or self._request_projection is not None:
            raise RuntimeError("provider anchor must be seeded before a model call")
        self._provider_anchor = anchor
        self._known_delta_tokens = 0

    def export_provider_anchor(self) -> ChatContextProviderAnchor | None:
        """Return the latest exact anchor for process-local continuation reuse."""

        return self._provider_anchor

    def record_request(self, request: Any) -> None:
        projection = self._projection_for_request(request)
        messages, tools = _request_values(request)
        self._request_projection = projection
        self._request_object = request
        self._request_messages = tuple(deepcopy(messages))
        self._request_tools = tuple(deepcopy(projection.tool_payloads))
        self._basis = None
        self._resolved_basis = None

    def record_response(self, response: Any) -> None:
        if (
            self._request_messages is None
            or self._request_tools is None
            or self._request_projection is None
        ):
            raise RuntimeError("context accounting response has no request basis")
        response_messages = list(getattr(response, "result", ()) or ())
        usage = _normalized_response_usage(response_messages)
        self._basis = _AccountingBasis(
            request_messages=self._request_messages,
            tools=self._request_tools,
            response_messages=tuple(deepcopy(response_messages)),
            usage=usage,
        )
        self._resolved_basis = None
        anchor_tokens = _provider_anchor_tokens(
            usage,
            request_has_content=self._request_projection.estimated_tokens > 0,
            response_messages=response_messages,
        )
        if anchor_tokens is None:
            self._provider_anchor = None
            self._known_delta_tokens = 0
            return
        anchored_messages = (
            *self._request_projection.message_payloads,
            *(_model_visible_message(message) for message in response_messages),
        )
        self._provider_anchor = ChatContextProviderAnchor(
            message_count=len(anchored_messages),
            message_digest=_payload_digest(anchored_messages),
            tool_digest=_payload_digest(self._request_projection.tool_payloads),
            used_tokens=anchor_tokens,
        )
        self._known_delta_tokens = 0

    def estimate_request_tokens(self, request: Any) -> int:
        """Project the next request from an anchor or one complete reconstruction."""

        projection = self._projection_for_request(request)
        self._request_projection = projection
        self._request_object = request
        return projection.estimated_tokens

    def _projection_for_request(self, request: Any) -> _RequestProjection:
        if self._request_object is request and self._request_projection is not None:
            return self._request_projection
        messages, tools = _request_values(request)
        message_payloads = tuple(
            _model_visible_message(message) for message in messages
        )
        tool_payloads = tuple(_tool_schema(tool) for tool in tools)
        anchor = self._provider_anchor
        if (
            anchor is not None
            and _payload_digest(tool_payloads) == anchor.tool_digest
            and len(message_payloads) >= anchor.message_count
            and _payload_digest(message_payloads[: anchor.message_count])
            == anchor.message_digest
        ):
            additions = message_payloads[anchor.message_count :]
            self._known_delta_tokens = estimated_serialized_tokens(additions)
            return _RequestProjection(
                message_payloads=message_payloads,
                tool_payloads=tool_payloads,
                estimated_tokens=anchor.used_tokens + self._known_delta_tokens,
            )
        self._provider_anchor = None
        self._known_delta_tokens = 0
        return _RequestProjection(
            message_payloads=message_payloads,
            tool_payloads=tool_payloads,
            estimated_tokens=estimated_serialized_tokens(
                {"messages": message_payloads, "tools": tool_payloads}
            ),
        )

    def begin_compaction(
        self,
        *,
        before_tokens: int,
        updated_at: datetime | None = None,
    ) -> None:
        """Remember one private attempt without publishing lifecycle state."""

        del updated_at
        if self._pending_compaction_before_tokens is not None:
            raise RuntimeError("context accounting already has an active compaction")
        self._pending_compaction_before_tokens = before_tokens

    def succeed_compaction(
        self,
        *,
        after_tokens: int,
        updated_at: datetime | None = None,
    ) -> None:
        """Publish only the terminal facts for a successful replacement."""

        before_tokens = self._require_active_compaction()
        self._last_compaction = ChatContextCompactionFacts(
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            updated_at=updated_at or datetime.now(timezone.utc),
        )
        self._pending_compaction_before_tokens = None

    def fail_compaction(self, *, updated_at: datetime | None = None) -> None:
        """Clear a private failed attempt without publishing lifecycle state."""

        del updated_at
        self._require_active_compaction()
        self._pending_compaction_before_tokens = None

    @property
    def last_compaction(self) -> ChatContextCompactionFacts | None:
        return self._last_compaction

    def _require_active_compaction(self) -> int:
        before_tokens = self._pending_compaction_before_tokens
        if before_tokens is None:
            raise RuntimeError("context accounting has no active compaction")
        return before_tokens

    def snapshot(
        self,
        *,
        thread_id: UUID,
        canonical_revision: int,
        route: ResolvedLlmRoute,
        updated_at: datetime | None = None,
        last_compaction: ChatContextCompactionFacts | None = None,
    ) -> ChatContextSnapshot | None:
        model_context = route.model_context
        if model_context is None or self._basis is None:
            return None
        limit = model_context.context_limit_tokens
        threshold = model_context.effective_compaction_threshold_tokens
        source = model_context.compaction_threshold_source
        reasoning_detail_required = (
            self._reasoning_detail_required
            or route.reasoning_effort is not None
            or route.reasoning_control_kind is not None
        )
        resolved = self._resolved_basis
        if resolved is None or resolved[0] != reasoning_detail_required:
            breakdown, provenance, cached_input_tokens = _resolve_breakdown(
                self._basis,
                reasoning_detail_required=reasoning_detail_required,
            )
            self._resolved_basis = (
                reasoning_detail_required,
                breakdown,
                provenance,
                cached_input_tokens,
            )
        else:
            _, breakdown, provenance, cached_input_tokens = resolved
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
            cached_input_tokens=cached_input_tokens,
            updated_at=updated_at or datetime.now(timezone.utc),
            last_compaction=(
                self._last_compaction if last_compaction is None else last_compaction
            ),
        )

    @property
    def has_basis(self) -> bool:
        return self._basis is not None

    @property
    def provider_anchor_tokens(self) -> int | None:
        anchor = self._provider_anchor
        return None if anchor is None else anchor.used_tokens

    @property
    def known_delta_tokens(self) -> int:
        return self._known_delta_tokens


def estimated_snapshot_from_messages(
    *,
    thread_id: UUID,
    canonical_revision: int,
    route: ResolvedLlmRoute,
    messages: Sequence[BaseMessage],
    tools: Sequence[object] = (),
    updated_at: datetime | None = None,
    last_compaction: ChatContextCompactionFacts | None = None,
) -> ChatContextSnapshot | None:
    """Reproject retained checkpoint context for a different concrete model."""

    model_context = route.model_context
    if model_context is None:
        return None
    weights = _weights_for_request(
        messages=messages,
        tools=tools,
    )
    breakdown = _breakdown_from_weights(weights)
    return ChatContextSnapshot(
        thread_id=thread_id,
        canonical_revision=canonical_revision,
        provider_slug=route.provider_slug,
        remote_model_id=route.remote_model_id,
        context_limit_tokens=model_context.context_limit_tokens,
        used_tokens=breakdown.total_tokens,
        remaining_tokens=max(
            model_context.context_limit_tokens - breakdown.total_tokens, 0
        ),
        effective_compaction_threshold_tokens=(
            model_context.effective_compaction_threshold_tokens
        ),
        compaction_threshold_source=model_context.compaction_threshold_source,
        breakdown=breakdown,
        accounting_provenance="estimated",
        updated_at=updated_at or datetime.now(timezone.utc),
        last_compaction=last_compaction,
    )


def estimated_serialized_tokens(value: object) -> int:
    """Estimate canonical serialized content using one characters/4 policy."""

    if value in (None, "", [], {}, ()):
        return 0
    return max(1, (_serialized_character_count(value) + 3) // 4)


def estimated_tokens_for_messages(messages: Sequence[object]) -> int:
    """Estimate a complete model-visible message sequence as one value."""

    return estimated_serialized_tokens(_messages_payload(messages).value)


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
    request_weights = _weights_for_request(
        messages=basis.request_messages,
        tools=basis.tools,
    )
    response_weights = _weights_for_messages(basis.response_messages)
    input_tokens = _valid_usage_count(usage.input_tokens)
    output_tokens = _valid_usage_count(usage.output_tokens)
    reasoning_tokens = _valid_usage_count(usage.reasoning_tokens)
    request_has_content = request_weights.total_tokens > 0
    response_has_content = response_weights.total_tokens > 0
    if (
        input_tokens is None
        or output_tokens is None
        or (request_has_content and input_tokens == 0)
        or (response_has_content and output_tokens == 0)
    ):
        combined = _weights_for_request(
            messages=(*basis.request_messages, *basis.response_messages),
            tools=basis.tools,
        )
        return (
            _breakdown_from_weights(combined),
            "estimated",
            _valid_usage_count(usage.cached_input_tokens),
        )

    request = reconcile_token_breakdown(
        _breakdown_from_weights(request_weights), input_tokens
    )
    if reasoning_tokens is None and reasoning_detail_required:
        response = _breakdown_from_weights(response_weights)
        return (
            _combine_breakdowns(request, response),
            "estimated",
            _valid_usage_count(usage.cached_input_tokens),
        )
    retained_reasoning = response_weights.reasoning_tokens > 0
    nonretained_reasoning = (
        0
        if retained_reasoning or reasoning_tokens is None
        else min(reasoning_tokens, output_tokens)
    )
    retained_output_total = output_tokens - nonretained_reasoning
    response = reconcile_token_breakdown(
        _breakdown_from_weights(response_weights), retained_output_total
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


def _provider_anchor_tokens(
    usage: NormalizedLlmUsage,
    *,
    request_has_content: bool,
    response_messages: Sequence[object],
) -> int | None:
    input_tokens = _valid_usage_count(usage.input_tokens)
    output_tokens = _valid_usage_count(usage.output_tokens)
    if input_tokens is None or output_tokens is None:
        return None
    if request_has_content and input_tokens == 0:
        return None
    response_has_content = any(
        estimated_serialized_tokens(_model_visible_message(message)) > 0
        for message in response_messages
    )
    if response_has_content and output_tokens == 0:
        return None
    reasoning_tokens = _valid_usage_count(usage.reasoning_tokens)
    retained_reasoning = any(
        isinstance(message, AIMessage) and bool(_partition_ai_content(message)[0])
        for message in response_messages
    )
    hidden_reasoning = (
        0
        if retained_reasoning or reasoning_tokens is None
        else min(reasoning_tokens, output_tokens)
    )
    return input_tokens + output_tokens - hidden_reasoning


def _request_values(request: Any) -> tuple[list[object], list[object]]:
    messages: list[object] = list(getattr(request, "messages", ()) or ())
    system_message = getattr(request, "system_message", None)
    if system_message is not None:
        messages.insert(0, system_message)
    tools: list[object] = list(getattr(request, "tools", ()) or ())
    return messages, tools


def _model_visible_message(message: object) -> object:
    return _message_payload(message).value


def _request_payload(
    *,
    messages: Sequence[object],
    tools: Sequence[object],
) -> _CategorizedPayload:
    message_projection = _messages_payload(messages)
    tool_payloads = tuple(_tool_schema(tool) for tool in tools)
    return _CategorizedPayload(
        value={"messages": message_projection.value, "tools": tool_payloads},
        input_parts=(*message_projection.input_parts, *tool_payloads),
        reasoning_parts=message_projection.reasoning_parts,
        tool_call_parts=message_projection.tool_call_parts,
        output_parts=message_projection.output_parts,
    )


def _messages_payload(messages: Sequence[object]) -> _CategorizedPayload:
    projections = tuple(_message_payload(message) for message in messages)
    return _CategorizedPayload(
        value=tuple(projection.value for projection in projections),
        input_parts=tuple(
            part for projection in projections for part in projection.input_parts
        ),
        reasoning_parts=tuple(
            part for projection in projections for part in projection.reasoning_parts
        ),
        tool_call_parts=tuple(
            part for projection in projections for part in projection.tool_call_parts
        ),
        output_parts=tuple(
            part for projection in projections for part in projection.output_parts
        ),
    )


def _message_payload(message: object) -> _CategorizedPayload:
    if not isinstance(message, BaseMessage):
        value = deepcopy(message)
        return _CategorizedPayload(value=value, input_parts=(value,))

    envelope: dict[str, object] = {
        "type": message.type,
        "name": message.name,
        "id": message.id,
    }
    provider_metadata = _model_visible_provider_metadata(message.response_metadata)
    additional_kwargs = deepcopy(message.additional_kwargs)
    payload = dict(envelope)
    input_parts: list[object] = [envelope]
    if provider_metadata:
        payload["response_metadata"] = provider_metadata
        input_parts.append(provider_metadata)

    if isinstance(message, ToolMessage):
        payload["content"] = deepcopy(message.content)
        payload["tool_call_id"] = message.tool_call_id
        if message.status is not None:
            payload["status"] = message.status
        if additional_kwargs:
            payload["additional_kwargs"] = additional_kwargs
            input_parts.append(additional_kwargs)
        return _CategorizedPayload(
            value=payload,
            input_parts=tuple(input_parts),
            tool_call_parts=(deepcopy(message.content),),
        )

    if not isinstance(message, AIMessage):
        payload["content"] = deepcopy(message.content)
        input_parts.append(deepcopy(message.content))
        if additional_kwargs:
            payload["additional_kwargs"] = additional_kwargs
            input_parts.append(additional_kwargs)
        return _CategorizedPayload(value=payload, input_parts=tuple(input_parts))

    reasoning, native_tool_calls, visible, canonical_content = _partition_ai_content(
        message
    )
    payload["content"] = canonical_content
    additional_reasoning = additional_kwargs.pop("reasoning_content", None)
    additional_tool_calls = [
        additional_kwargs.pop(key)
        for key in ("function_call", "tool_calls")
        if key in additional_kwargs
    ]
    if additional_reasoning is not None and not any(
        _reasoning_payloads_match(native, additional_reasoning) for native in reasoning
    ):
        reasoning.append(additional_reasoning)
        payload["reasoning_content"] = deepcopy(additional_reasoning)
    canonical_tool_calls = _deduplicated_tool_payloads(
        native_tool_calls,
        additional_tool_calls,
        message.tool_calls,
        message.invalid_tool_calls,
    )
    if canonical_tool_calls:
        payload["tool_calls"] = canonical_tool_calls
    if additional_kwargs:
        payload["additional_kwargs"] = additional_kwargs
        input_kwargs = {
            key: value
            for key, value in additional_kwargs.items()
            if key != "encrypted_content"
        }
        if input_kwargs:
            input_parts.append(input_kwargs)
    encrypted_reasoning = additional_kwargs.get("encrypted_content")
    if encrypted_reasoning not in (None, "", [], {}, ()):
        reasoning.append(encrypted_reasoning)
    return _CategorizedPayload(
        value=payload,
        input_parts=tuple(input_parts),
        reasoning_parts=tuple(reasoning),
        tool_call_parts=tuple(
            body
            for tool_call in canonical_tool_calls
            if (body := _tool_payload_body(tool_call)) is not None
        ),
        output_parts=tuple(visible),
    )


def _weights_for_request(
    *,
    messages: Sequence[object],
    tools: Sequence[object],
) -> _TokenWeights:
    return _weights_from_payload(_request_payload(messages=messages, tools=tools))


def _weights_for_messages(messages: Sequence[object]) -> _TokenWeights:
    return _weights_from_payload(_messages_payload(messages))


def _partition_ai_content(
    message: AIMessage,
) -> tuple[list[object], list[object], list[object], object]:
    reasoning: list[object] = []
    tool_calls: list[object] = []
    visible: list[object] = []
    retained_content: list[object] = []
    content = message.content
    values = content if isinstance(content, list) else [content]
    for item in values:
        original = deepcopy(item)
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
            reasoning.append(original)
            retained_content.append(original)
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
            tool_calls.append(original)
        else:
            visible.append(original)
            retained_content.append(original)
    if isinstance(content, list):
        canonical_content: object = retained_content
    else:
        canonical_content = deepcopy(content)
    return reasoning, tool_calls, visible, canonical_content


def _deduplicated_tool_payloads(*groups: object) -> list[object]:
    result: list[object] = []
    seen: set[str] = set()
    for group in groups:
        values = group if isinstance(group, (list, tuple)) else [group]
        for value in values:
            if value in (None, "", [], {}, ()):
                continue
            copied = _unwrap_non_standard_payload(deepcopy(value))
            identity = _tool_payload_identity(copied)
            key = identity if identity is not None else _payload_digest(copied)
            if key in seen:
                continue
            seen.add(key)
            result.append(copied)
    return result


def _unwrap_non_standard_payload(value: object) -> object:
    if not isinstance(value, Mapping) or value.get("type") != "non_standard":
        return value
    nested = value.get("value")
    return nested if isinstance(nested, Mapping) else value


def _reasoning_payloads_match(left: object, right: object) -> bool:
    return _payload_digest(_reasoning_payload_body(left)) == _payload_digest(
        _reasoning_payload_body(right)
    )


def _reasoning_payload_body(value: object) -> object:
    value = _unwrap_non_standard_payload(value)
    if not isinstance(value, Mapping):
        return value
    for key in ("reasoning", "reasoning_content", "thinking", "text", "content"):
        if key in value:
            return value[key]
    return value


def _model_visible_provider_metadata(
    metadata: Mapping[str, object],
) -> dict[str, object]:
    """Exclude only application-owned metadata absent from provider requests."""

    return {
        key: deepcopy(value)
        for key, value in metadata.items()
        if key
        not in {
            CHECKPOINT_CONTEXT_FACTS_KEY,
            MODEL_EXECUTION_REF_METADATA_KEY,
        }
    }


def _tool_payload_identity(value: object) -> str | None:
    if not isinstance(value, Mapping):
        return None
    nested = value.get("function")
    function = nested if isinstance(nested, Mapping) else value
    call_id = next(
        (
            candidate
            for key in ("id", "call_id", "tool_call_id")
            if isinstance((candidate := value.get(key)), str) and candidate
        ),
        None,
    )
    name = function.get("name")
    if not isinstance(name, str) or not name:
        name = value.get("name")
    arguments = next(
        (
            function.get(key)
            for key in ("args", "input", "arguments")
            if key in function
        ),
        None,
    )
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass
    if call_id is None and not isinstance(name, str) and arguments is None:
        return None
    return _payload_digest({"id": call_id, "name": name, "arguments": arguments})


def _tool_payload_body(value: object) -> object | None:
    if not isinstance(value, Mapping):
        return value
    nested = value.get("function")
    function = nested if isinstance(nested, Mapping) else value
    for key in ("args", "input", "arguments"):
        if key in function:
            return function[key]
    for key in ("output", "result", "content"):
        if key in value:
            return value[key]
    return None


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


def _weights_from_payload(payload: _CategorizedPayload) -> _TokenWeights:
    breakdown = reconcile_token_breakdown(
        _breakdown_from_weights(payload.weights()),
        estimated_serialized_tokens(payload.value),
    )
    return _TokenWeights(
        input_tokens=breakdown.input_tokens,
        reasoning_tokens=breakdown.reasoning_tokens,
        tool_call_tokens=breakdown.tool_call_tokens,
        output_tokens=breakdown.output_tokens,
    )


def _serialized_character_count(value: object) -> int:
    if value in (None, "", [], {}, ()):
        return 0
    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    )


def _serialized_parts_character_count(parts: Sequence[object]) -> int:
    """Count semantic bodies without charging category-local collection framing."""

    return sum(_serialized_character_count(part) for part in parts)


def _payload_digest(value: object) -> str:
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return sha256(serialized.encode("utf-8")).hexdigest()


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
