"""Shared app-facing utilities for LLM clients, jobs, and payload normalization."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .api_protocol import ApiProtocol, admit_api_protocol
    from .client_config import get_client
    from .litellm_client import send_llm_request
    from .payloads import (
        extract_json_from_text,
        extract_response_text,
        normalize_llm_payload,
    )
    from .responses_adapter import responses_chat_openai_kwargs

__all__ = [
    "ApiProtocol",
    "admit_api_protocol",
    "extract_json_from_text",
    "extract_response_text",
    "get_client",
    "normalize_llm_payload",
    "responses_chat_openai_kwargs",
    "send_llm_request",
]

_LAZY_EXPORTS = {
    "ApiProtocol": (".api_protocol", "ApiProtocol"),
    "admit_api_protocol": (".api_protocol", "admit_api_protocol"),
    "extract_json_from_text": (".payloads", "extract_json_from_text"),
    "extract_response_text": (".payloads", "extract_response_text"),
    "normalize_llm_payload": (".payloads", "normalize_llm_payload"),
    "responses_chat_openai_kwargs": (
        ".responses_adapter",
        "responses_chat_openai_kwargs",
    ),
    "get_client": (".client_config", "get_client"),
    "send_llm_request": (".litellm_client", "send_llm_request"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, symbol_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    from importlib import import_module

    value = getattr(import_module(module_name, __name__), symbol_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
