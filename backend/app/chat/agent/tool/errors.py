"""Small model-safe failure taxonomy for PDF chat tools."""

from __future__ import annotations


MAX_MODEL_TOOL_ERROR_CHARS = 200


class RecoverableToolError(Exception):
    """Base for failures whose message is deliberately safe for the model."""


class ModelToolInputError(RecoverableToolError, ValueError):
    """A semantic tool-input error whose message is safe to return to the model."""


class ModelToolUnavailableError(RecoverableToolError, RuntimeError):
    """An expected unavailable resource with a safe corrective next action."""


def bounded_model_tool_error(message: str) -> str:
    """Normalize a classified model-facing failure to the persistence bound."""

    # Recovery guidance may contain an exact filename. Interior whitespace is
    # part of that locator, so only trim the surrounding message whitespace.
    normalized = message.strip()
    if not normalized:
        normalized = "This tool is temporarily unavailable. Try another tool."
    if len(normalized) > MAX_MODEL_TOOL_ERROR_CHARS:
        normalized = normalized[: MAX_MODEL_TOOL_ERROR_CHARS - 1].rstrip() + "…"
    return normalized


__all__ = [
    "MAX_MODEL_TOOL_ERROR_CHARS",
    "ModelToolInputError",
    "ModelToolUnavailableError",
    "RecoverableToolError",
    "bounded_model_tool_error",
]
