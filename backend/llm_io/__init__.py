"""Shared utilities for LLM output paths, discovery, and payload normalization."""

from .discovery import discover_paper_ids_from_llm_parts, iter_llm_part_json_files
from .model_paths import llm_output_path_for_reference_audit, llm_output_path_for_split, sanitize_model_name
from .openrouter import get_client, is_shutdown_requested, reset_shutdown_requested, send_to_openrouter, setup_signal_handlers
from .payloads import (
    extract_json_from_text,
    extract_response_text,
    normalize_llm_payload,
    parse_response_entries,
)

__all__ = [
    "discover_paper_ids_from_llm_parts",
    "extract_json_from_text",
    "extract_response_text",
    "get_client",
    "is_shutdown_requested",
    "iter_llm_part_json_files",
    "llm_output_path_for_reference_audit",
    "llm_output_path_for_split",
    "normalize_llm_payload",
    "parse_response_entries",
    "reset_shutdown_requested",
    "sanitize_model_name",
    "send_to_openrouter",
    "setup_signal_handlers",
]
