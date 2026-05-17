"""Shared utilities for LLM output paths, discovery, and payload normalization."""

from .discovery import discover_paper_ids_from_llm_parts, iter_llm_part_json_files
from .model_paths import (
    default_report_path,
    extract_paper_id_from_part,
    find_llm_model_dir,
    find_llm_output_dir,
    llm_output_path_for_reference_audit,
    llm_output_path_for_split,
    sanitize_model_name,
)
from .litellm_client import (
    get_client,
    is_shutdown_requested,
    reset_shutdown_requested,
    send_llm_request,
    setup_signal_handlers,
)
from .payloads import (
    extract_json_from_text,
    extract_response_text,
    normalize_llm_payload,
    parse_response_entries,
)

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
