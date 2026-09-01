"""Closed API-protocol contract for provider-neutral LLM I/O."""

from __future__ import annotations

from typing import Literal, cast


ApiProtocol = Literal["chat_completions", "responses"]


def admit_api_protocol(value: object) -> ApiProtocol:
    """Admit one explicit model-level inference protocol."""

    if value == "chat_completions" or value == "responses":
        return cast(ApiProtocol, value)
    raise ValueError("API protocol must be 'chat_completions' or 'responses'")


__all__ = ["ApiProtocol", "admit_api_protocol"]
