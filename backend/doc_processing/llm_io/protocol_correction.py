"""Strict runtime evidence for switching one admitted generation protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re

from openai import APIStatusError

from .api_protocol import ApiProtocol


_RESPONSES_REQUIRED = re.compile(
    r"this model is only supported in /(?:v1/)?responses, "
    r"not /(?:v1/)?chat/completions\.?",
    re.IGNORECASE,
)
_CHAT_REQUIRED = re.compile(
    r"this model is only supported in /(?:v1/)?chat/completions, "
    r"not /(?:v1/)?responses\.?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ProtocolMismatch:
    """Structured evidence that one exact alternate protocol is required."""

    attempted_protocol: ApiProtocol
    required_protocol: ApiProtocol


class ProviderProtocolMismatchError(RuntimeError):
    """Internal retry handoff carrying only secret-safe protocol facts."""

    def __init__(
        self,
        mismatch: ProtocolMismatch,
        *,
        provider_error: Exception,
    ) -> None:
        super().__init__(
            f"Provider explicitly requires {mismatch.required_protocol} instead of "
            f"{mismatch.attempted_protocol}."
        )
        self.mismatch = mismatch
        self.provider_error = provider_error


def classify_protocol_mismatch(
    error: Exception,
    *,
    attempted_protocol: ApiProtocol,
) -> ProtocolMismatch | None:
    """Accept only the bounded structured wrong-endpoint error signatures."""

    # LiteLLM's BadRequestError subclasses OpenAI's APIStatusError and retains
    # the normalized provider error object in ``body``. Never inspect exception
    # strings or arbitrary response text here.
    if not isinstance(error, APIStatusError) or error.status_code != 400:
        return None
    body = error.body
    if not isinstance(body, Mapping):
        return None
    if body.get("type") != "invalid_request_error" or body.get("param") != "model":
        return None
    message = body.get("message")
    if not isinstance(message, str) or not 1 <= len(message) <= 1_024:
        return None
    normalized = " ".join(message.split())
    if attempted_protocol == "chat_completions" and _RESPONSES_REQUIRED.fullmatch(
        normalized
    ):
        return ProtocolMismatch("chat_completions", "responses")
    if attempted_protocol == "responses" and _CHAT_REQUIRED.fullmatch(normalized):
        return ProtocolMismatch("responses", "chat_completions")
    return None


__all__ = [
    "ProtocolMismatch",
    "ProviderProtocolMismatchError",
    "classify_protocol_mismatch",
]
