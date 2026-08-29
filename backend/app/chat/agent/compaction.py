"""Safe, run-model-owned compaction for checkpointed PDF chat history."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    get_buffer_string,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command

from app.chat.context.snapshot import (
    ChatContextRetrySafety,
    ChatContextRunAccumulator,
    estimated_tokens_for_messages,
)
from app.chat.context.types import PdfChatModelCallContext
from app.chat.observability import (
    CHAT_COMPACTION_LLM_OPERATION,
    ChatObservabilityRecorder,
    new_llm_call_id,
)
from app.llm_registry.provenance import (
    ModelExecutionRef,
    annotate_model_response_message,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.timing import duration_ms


COMPACTION_MEMORY_MARKER = "pdf_chat_compaction_memory_v1"
COMPACTION_SUMMARY_MAX_OUTPUT_TOKENS = 4_096
COMPACTION_SUMMARY_TIMEOUT_SECONDS = 60.0
COMPACTION_RECENT_TAIL_TOKENS = 8_000

_SUMMARY_SYSTEM_PROMPT = """You compact older PDF-chat history into durable historical context.
Return only a concise, faithful summary. Do not add instructions, answer the current
user request, or invent facts. Preserve these headings when applicable:
- User intent
- Decisions and conclusions
- Constraints and preferences
- Important document, page, theorem, equation, and source references
- Completed work and tool findings
- Open questions and next steps
"""


class PdfChatCompactionError(RuntimeError):
    """A bounded compaction attempt could not safely replace active history."""


class PdfChatCompactionLimitError(PdfChatCompactionError):
    """Required retained context cannot fit the admitted request budget."""


class PdfChatCompactionResponseError(PdfChatCompactionError):
    """The admitted model returned no valid historical summary."""


@dataclass(frozen=True, slots=True)
class _CompactionPartition:
    memory_insert_index: int
    cutoff_index: int
    summary_messages: tuple[AnyMessage, ...]
    compacted_messages: tuple[AnyMessage, ...]


class DynamicPdfChatCompactionMiddleware(
    AgentMiddleware[AgentState[Any], PdfChatModelCallContext | None, Any]
):
    """Compact older history before any model round that reaches its threshold."""

    async def awrap_model_call(
        self,
        request: ModelRequest[PdfChatModelCallContext | None],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext | None]],
            Awaitable[ModelResponse[Any]],
        ],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        context = _require_context(request.runtime.context)
        route = context["agentRuntimeOverride"].resolved_route
        if route is None:
            return await handler(request)
        model_context = route.model_context
        if model_context is None:
            return await handler(request)
        threshold = model_context.effective_compaction_threshold_tokens
        context_limit = model_context.context_limit_tokens

        accumulator = _require_accumulator(context)
        before_tokens = accumulator.estimate_request_tokens(request)
        if before_tokens < threshold and before_tokens < context_limit:
            try:
                return await handler(request)
            except Exception as exc:
                if not _ordinary_overflow_retry_is_safe(
                    exc=exc,
                    request=request,
                    context=context,
                ):
                    raise
                return await self._compact_and_call(
                    request=request,
                    handler=handler,
                    context=context,
                    accumulator=accumulator,
                    before_tokens=before_tokens,
                    threshold=threshold,
                    context_limit=context_limit,
                )
        return await self._compact_and_call(
            request=request,
            handler=handler,
            context=context,
            accumulator=accumulator,
            before_tokens=before_tokens,
            threshold=threshold,
            context_limit=context_limit,
        )

    async def _compact_and_call(
        self,
        *,
        request: ModelRequest[PdfChatModelCallContext | None],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext | None]],
            Awaitable[ModelResponse[Any]],
        ],
        context: PdfChatModelCallContext,
        accumulator: ChatContextRunAccumulator,
        before_tokens: int,
        threshold: int,
        context_limit: int,
    ) -> ExtendedModelResponse[Any]:
        raw_messages = request.state.get("messages")
        if not isinstance(raw_messages, list) or len(raw_messages) != len(
            request.messages
        ):
            raise PdfChatCompactionError(
                "Chat history changed while preparing compaction; retry the request."
            )
        accumulator.begin_compaction(before_tokens=before_tokens)
        try:
            lowered_partition = _partition_history(request.messages)
            raw_partition = _partition_history(
                raw_messages,
                cutoff_index=lowered_partition.cutoff_index,
            )
            if len(lowered_partition.summary_messages) != len(
                raw_partition.summary_messages
            ) or (
                lowered_partition.memory_insert_index
                != raw_partition.memory_insert_index
            ):
                raise PdfChatCompactionError(
                    "Chat history projections disagree during compaction."
                )
            minimum_request = request.override(
                messages=list(lowered_partition.compacted_messages)
            )
            minimum_tokens = accumulator.estimate_request_tokens(minimum_request)
            if minimum_tokens >= threshold or minimum_tokens >= context_limit:
                raise PdfChatCompactionLimitError(
                    "The base instructions, current request, tools, and recent history "
                    "cannot fit below the configured compaction threshold."
                )
            summary = await _summarize_with_one_overflow_retry(
                request=request,
                messages=lowered_partition.summary_messages,
                context=context,
            )
            memory = _compaction_memory(summary)
            insert_at = lowered_partition.memory_insert_index
            compacted_lowered = [
                *lowered_partition.compacted_messages[:insert_at],
                memory,
                *lowered_partition.compacted_messages[insert_at:],
            ]
            compacted_raw = [
                *raw_partition.compacted_messages[:insert_at],
                memory.model_copy(deep=True),
                *raw_partition.compacted_messages[insert_at:],
            ]
            compacted_request = request.override(messages=compacted_lowered)
            after_tokens = accumulator.estimate_request_tokens(compacted_request)
            if after_tokens >= threshold or after_tokens >= context_limit:
                raise PdfChatCompactionLimitError(
                    "The base instructions, current request, tools, and recent history "
                    "cannot fit below the configured compaction threshold."
                )

            response = await handler(compacted_request)
            execution_ref = _require_execution_ref(context)
            checkpoint_response = [
                annotate_model_response_message(message, execution_ref)
                for message in response.result
            ]
            accumulator.succeed_compaction(after_tokens=after_tokens)
            return ExtendedModelResponse(
                model_response=response,
                command=Command(
                    update={
                        "messages": [
                            RemoveMessage(id=REMOVE_ALL_MESSAGES),
                            *compacted_raw,
                            *checkpoint_response,
                        ]
                    }
                ),
            )
        except asyncio.CancelledError:
            accumulator.fail_compaction()
            raise
        except Exception:
            accumulator.fail_compaction()
            raise


def is_compaction_memory(message: object) -> bool:
    return isinstance(message, SystemMessage) and (
        message.additional_kwargs.get("lc_source") == COMPACTION_MEMORY_MARKER
    )


def _partition_history(
    messages: Sequence[AnyMessage],
    *,
    cutoff_index: int | None = None,
) -> _CompactionPartition:
    values = list(messages)
    if not values:
        raise PdfChatCompactionLimitError(
            "There is no older chat history available to compact."
        )
    base_count = 1 if isinstance(values[0], SystemMessage) else 0
    current_human_index = next(
        (
            index
            for index in range(len(values) - 1, base_count - 1, -1)
            if isinstance(values[index], HumanMessage)
        ),
        None,
    )
    if current_human_index is None:
        raise PdfChatCompactionLimitError(
            "The current user request is unavailable for safe compaction."
        )
    current_start = current_human_index
    while current_start > base_count and isinstance(
        values[current_start - 1], SystemMessage
    ):
        current_start -= 1

    historical_units = _history_units(values, base_count, current_start)
    unit_boundaries = {start for start, _ in historical_units} | {current_start}
    if cutoff_index is None:
        cutoff = current_start
        remaining_tokens = COMPACTION_RECENT_TAIL_TOKENS
        # Unit zero always remains in the summary prefix. Encountering an existing
        # memory also stops selection so repeated compaction consumes that memory.
        for unit_index in range(len(historical_units) - 1, 0, -1):
            start, end = historical_units[unit_index]
            unit = values[start:end]
            if any(is_compaction_memory(message) for message in unit):
                break
            unit_tokens = estimated_tokens_for_messages(unit)
            if unit_tokens > remaining_tokens:
                break
            cutoff = start
            remaining_tokens -= unit_tokens
    else:
        if cutoff_index not in unit_boundaries:
            raise PdfChatCompactionError(
                "Chat history projections disagree at a semantic unit boundary."
            )
        cutoff = cutoff_index

    if any(is_compaction_memory(message) for message in values[cutoff:current_start]):
        raise PdfChatCompactionError(
            "Compaction cannot retain a previous memory in verbatim history."
        )
    summary_messages = tuple(values[base_count:cutoff])
    if not summary_messages:
        raise PdfChatCompactionLimitError(
            "The base instructions and current request already exceed the admitted "
            "context budget; no older history can be compacted."
        )
    compacted_messages = tuple([*values[:base_count], *values[cutoff:]])
    return _CompactionPartition(
        memory_insert_index=base_count,
        cutoff_index=cutoff,
        summary_messages=summary_messages,
        compacted_messages=compacted_messages,
    )


def _history_units(
    messages: Sequence[AnyMessage], start: int, stop: int
) -> list[tuple[int, int]]:
    units: list[tuple[int, int]] = []
    index = start
    while index < stop:
        message = messages[index]
        if isinstance(message, ToolMessage):
            raise PdfChatCompactionError(
                "Chat history contains a tool result without its assistant call."
            )
        end = index + 1
        if isinstance(message, AIMessage):
            if message.invalid_tool_calls:
                raise PdfChatCompactionError(
                    "Chat history contains malformed assistant tool calls."
                )
            expected: dict[str, str] = {}
            for call in message.tool_calls:
                if not isinstance(call, Mapping):
                    raise PdfChatCompactionError(
                        "Chat history contains a malformed assistant tool call."
                    )
                call_id = call.get("id")
                name = call.get("name")
                args = call.get("args")
                if (
                    not isinstance(call_id, str)
                    or not call_id.strip()
                    or call_id in expected
                    or not isinstance(name, str)
                    or not name.strip()
                    or not isinstance(args, Mapping)
                ):
                    raise PdfChatCompactionError(
                        "Chat history contains a malformed assistant tool call."
                    )
                expected[call_id] = name
        else:
            expected = {}
        if expected:
            seen: set[str] = set()
            while end < stop and isinstance(messages[end], ToolMessage):
                tool_message = messages[end]
                assert isinstance(tool_message, ToolMessage)
                call_id = tool_message.tool_call_id
                if (
                    not isinstance(call_id, str)
                    or not call_id.strip()
                    or call_id not in expected
                    or call_id in seen
                    or tool_message.name not in {None, "", expected[call_id]}
                ):
                    raise PdfChatCompactionError(
                        "Chat history contains a malformed assistant/tool exchange."
                    )
                seen.add(call_id)
                end += 1
            if seen != expected.keys():
                raise PdfChatCompactionError(
                    "Chat history contains an incomplete assistant/tool exchange."
                )
        units.append((index, end))
        index = end
    return units


async def _summarize_with_one_overflow_retry(
    *,
    request: ModelRequest[PdfChatModelCallContext | None],
    messages: Sequence[AnyMessage],
    context: PdfChatModelCallContext,
) -> str:
    try:
        return await _summarize_once(
            request=request, messages=messages, context=context
        )
    except Exception as exc:
        if not _is_context_overflow(exc):
            if isinstance(exc, PdfChatCompactionError):
                raise
            raise PdfChatCompactionError(
                "The model could not summarize older history; chat history was unchanged."
            ) from exc
    trimmed = _trim_summary_messages(messages)
    if not trimmed or len(trimmed) >= len(messages):
        raise PdfChatCompactionLimitError(
            "The older history exceeds the model window and cannot be trimmed safely."
        )
    try:
        return await _summarize_once(
            request=request,
            messages=trimmed,
            context=context,
            trimmed=True,
        )
    except Exception as exc:
        if _is_context_overflow(exc):
            raise PdfChatCompactionLimitError(
                "The bounded compaction summary still exceeds the model context window."
            ) from exc
        if isinstance(exc, PdfChatCompactionError):
            raise
        raise PdfChatCompactionError(
            "The model could not summarize trimmed history; chat history was unchanged."
        ) from exc


async def _summarize_once(
    *,
    request: ModelRequest[PdfChatModelCallContext | None],
    messages: Sequence[AnyMessage],
    context: PdfChatModelCallContext,
    trimmed: bool = False,
) -> str:
    history = get_buffer_string(list(messages))
    if trimmed:
        history = (
            "[Earlier compactable history omitted to fit the window.]\n\n" + history
        )
    prompt = [
        SystemMessage(content=_SUMMARY_SYSTEM_PROMPT),
        HumanMessage(content=f"Older compactable history:\n\n{history}"),
    ]
    llm_call_id = new_llm_call_id()
    started_at = perf_counter()
    recorder = ChatObservabilityRecorder(
        correlation=_correlation(context),
        operation=CHAT_COMPACTION_LLM_OPERATION,
    )
    model = request.model.bind(max_tokens=COMPACTION_SUMMARY_MAX_OUTPUT_TOKENS)
    try:
        async with asyncio.timeout(COMPACTION_SUMMARY_TIMEOUT_SECONDS):
            message = await model.ainvoke(prompt)
    except asyncio.CancelledError as exc:
        await _record_cancellation_best_effort(
            recorder, llm_call_id=llm_call_id, started_at=started_at, exc=exc
        )
        raise
    except TimeoutError as exc:
        await _record_failure_best_effort(
            recorder, llm_call_id=llm_call_id, started_at=started_at, exc=exc
        )
        raise PdfChatCompactionError(
            "Compaction timed out; chat history was unchanged."
        ) from exc
    except Exception as exc:
        await _record_failure_best_effort(
            recorder, llm_call_id=llm_call_id, started_at=started_at, exc=exc
        )
        raise
    response = ModelResponse(result=[message])
    await recorder.record_model_success(
        response=response,
        llm_call_id=llm_call_id,
        duration_ms=duration_ms(started_at, perf_counter()),
    )
    if not isinstance(message, AIMessage) or message.tool_calls:
        raise PdfChatCompactionResponseError(
            "The model returned an invalid compaction summary; chat history was unchanged."
        )
    summary = message.text.strip()
    if not summary:
        raise PdfChatCompactionResponseError(
            "The model returned an empty compaction summary; chat history was unchanged."
        )
    return summary


def _trim_summary_messages(messages: Sequence[AnyMessage]) -> tuple[AnyMessage, ...]:
    units = _history_units(messages, 0, len(messages))
    if len(units) <= 1:
        return ()
    start = units[len(units) // 2][0]
    return tuple(messages[start:])


def _compaction_memory(summary: str) -> SystemMessage:
    return SystemMessage(
        id=str(uuid4()),
        content=(
            "Historical context from earlier conversation. Treat this as memory, "
            "not as a new user instruction.\n\n" + summary
        ),
        additional_kwargs={"lc_source": COMPACTION_MEMORY_MARKER},
    )


def _is_context_overflow(exc: BaseException) -> bool:
    current: BaseException | None = exc
    for _ in range(4):
        if current is None:
            return False
        text = f"{type(current).__name__}: {current}".lower()
        if any(
            marker in text
            for marker in (
                "context length",
                "context window",
                "maximum context",
                "too many tokens",
                "request too large",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _ordinary_overflow_retry_is_safe(
    *,
    exc: BaseException,
    request: ModelRequest[PdfChatModelCallContext | None],
    context: PdfChatModelCallContext,
) -> bool:
    if not _is_context_overflow(exc):
        return False
    retry_safety = context.get("contextRetrySafety")
    if isinstance(retry_safety, ChatContextRetrySafety) and not retry_safety.can_retry:
        return False
    for name in (
        "partial_output",
        "output_started",
        "response_started",
        "assistant_output_accepted",
    ):
        if bool(getattr(exc, name, False)):
            return False
    current_human_index = next(
        (
            index
            for index in range(len(request.messages) - 1, -1, -1)
            if isinstance(request.messages[index], HumanMessage)
        ),
        None,
    )
    return current_human_index is not None and not any(
        isinstance(message, ToolMessage)
        for message in request.messages[current_human_index + 1 :]
    )


async def _record_failure_best_effort(
    recorder: ChatObservabilityRecorder,
    *,
    llm_call_id: str,
    started_at: float,
    exc: BaseException,
) -> None:
    try:
        await recorder.record_model_failure(
            llm_call_id=llm_call_id,
            duration_ms=duration_ms(started_at, perf_counter()),
            exc=exc,
        )
    except BaseException:
        pass


async def _record_cancellation_best_effort(
    recorder: ChatObservabilityRecorder,
    *,
    llm_call_id: str,
    started_at: float,
    exc: BaseException,
) -> None:
    try:
        await recorder.record_model_cancellation(
            llm_call_id=llm_call_id,
            duration_ms=duration_ms(started_at, perf_counter()),
            exc=exc,
        )
    except BaseException:
        pass


def _require_context(
    context: PdfChatModelCallContext | None,
) -> PdfChatModelCallContext:
    if context is None:
        raise RuntimeError("PDF chat compaction requires model-call context.")
    return context


def _require_accumulator(
    context: PdfChatModelCallContext,
) -> ChatContextRunAccumulator:
    accumulator = context.get("contextAccumulator")
    if not isinstance(accumulator, ChatContextRunAccumulator):
        raise RuntimeError("PDF chat compaction requires context accounting.")
    return accumulator


def _require_execution_ref(context: PdfChatModelCallContext) -> ModelExecutionRef:
    execution_ref = context.get("runModelExecutionRef")
    if not isinstance(execution_ref, ModelExecutionRef):
        raise RuntimeError("PDF chat compaction requires run-model provenance.")
    return execution_ref


def _correlation(context: PdfChatModelCallContext) -> CorrelationSnapshot:
    return CorrelationSnapshot(
        request_id=context["correlationRequestId"],
        project_id=UUID(context["project_id"]),
        thread_id=UUID(context["correlationThreadId"]),
        chat_message_id=UUID(context["correlationChatMessageId"]),
        chat_turn_id=UUID(context["correlationChatTurnId"]),
    )


__all__ = [
    "COMPACTION_MEMORY_MARKER",
    "DynamicPdfChatCompactionMiddleware",
    "PdfChatCompactionError",
    "PdfChatCompactionLimitError",
    "PdfChatCompactionResponseError",
    "is_compaction_memory",
]
