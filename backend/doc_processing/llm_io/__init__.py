"""Shared utilities for LLM output paths, discovery, and payload normalization."""

__all__ = [
    "discover_paper_ids_from_llm_parts",
    "default_report_path",
    "extract_json_from_text",
    "extract_response_text",
    "extract_paper_id_from_part",
    "find_llm_model_dir",
    "find_llm_output_dir",
    "get_client",
    "is_shutdown_requested",
    "iter_llm_part_json_files",
    "llm_output_path_for_reference_audit",
    "llm_output_path_for_split",
    "normalize_llm_payload",
    "parse_response_entries",
    "reset_shutdown_requested",
    "sanitize_model_name",
    "send_llm_request",
    "setup_signal_handlers",
]

_LAZY_EXPORTS = {
    "discover_paper_ids_from_llm_parts": (
        ".discovery",
        "discover_paper_ids_from_llm_parts",
    ),
    "iter_llm_part_json_files": (".discovery", "iter_llm_part_json_files"),
    "default_report_path": (".model_paths", "default_report_path"),
    "extract_paper_id_from_part": (".model_paths", "extract_paper_id_from_part"),
    "find_llm_model_dir": (".model_paths", "find_llm_model_dir"),
    "find_llm_output_dir": (".model_paths", "find_llm_output_dir"),
    "llm_output_path_for_reference_audit": (
        ".model_paths",
        "llm_output_path_for_reference_audit",
    ),
    "llm_output_path_for_split": (".model_paths", "llm_output_path_for_split"),
    "sanitize_model_name": (".model_paths", "sanitize_model_name"),
    "extract_json_from_text": (".payloads", "extract_json_from_text"),
    "extract_response_text": (".payloads", "extract_response_text"),
    "normalize_llm_payload": (".payloads", "normalize_llm_payload"),
    "parse_response_entries": (".payloads", "parse_response_entries"),
    "get_client": (".litellm_client", "get_client"),
    "is_shutdown_requested": (".litellm_client", "is_shutdown_requested"),
    "reset_shutdown_requested": (".litellm_client", "reset_shutdown_requested"),
    "send_llm_request": (".litellm_client", "send_llm_request"),
    "setup_signal_handlers": (".litellm_client", "setup_signal_handlers"),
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
