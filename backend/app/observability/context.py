from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any


CORRELATION_FIELDS = (
    "request_id",
    "parent_request_id",
    "celery_task_id",
    "document_id",
    "project_id",
    "thread_id",
    "chat_message_id",
    "chat_turn_id",
    "pipeline_phase",
    "llm_call_id",
)

_correlation_context: ContextVar[dict[str, Any]] = ContextVar(
    "correlation_context",
    default={},
)


def get_correlation_context() -> dict[str, Any]:
    return dict(_correlation_context.get())


def set_correlation_context(**fields: Any) -> Token[dict[str, Any]]:
    current = get_correlation_context()
    for key, value in fields.items():
        if key not in CORRELATION_FIELDS:
            raise KeyError(f"Unknown correlation field: {key}")
        if value is None:
            current.pop(key, None)
        else:
            current[key] = value
    return _correlation_context.set(current)


def reset_correlation_context(token: Token[dict[str, Any]] | None) -> None:
    if token is not None:
        _correlation_context.reset(token)


def clear_correlation_context() -> Token[dict[str, Any]]:
    return _correlation_context.set({})


@contextmanager
def bind_correlation_context(
    fields: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Iterator[dict[str, Any]]:
    values = dict(fields or {})
    values.update(kwargs)
    token = set_correlation_context(**values)
    try:
        yield get_correlation_context()
    finally:
        reset_correlation_context(token)
