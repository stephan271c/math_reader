"""Shared app-facing utilities for LLM clients, jobs, and payload normalization."""

__all__ = [
    "extract_json_from_text",
    "extract_response_text",
    "get_client",
    "is_shutdown_requested",
    "normalize_llm_payload",
    "parse_response_entries",
    "reset_shutdown_requested",
    "send_llm_request",
    "setup_signal_handlers",
]

_LAZY_EXPORTS = {
    "extract_json_from_text": (".payloads", "extract_json_from_text"),
    "extract_response_text": (".payloads", "extract_response_text"),
    "normalize_llm_payload": (".payloads", "normalize_llm_payload"),
    "parse_response_entries": (".payloads", "parse_response_entries"),
    "get_client": (".client_config", "get_client"),
    "is_shutdown_requested": (".shutdown", "is_shutdown_requested"),
    "reset_shutdown_requested": (".shutdown", "reset_shutdown_requested"),
    "send_llm_request": (".litellm_client", "send_llm_request"),
    "setup_signal_handlers": (".shutdown", "setup_signal_handlers"),
}


def __getattr__(name: str):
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
