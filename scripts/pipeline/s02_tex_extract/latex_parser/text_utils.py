"""Compatibility wrapper for shared statement text helpers."""

from latex_utils.statement_text import (
    extract_line_context,
    extract_trailing_proof,
    extract_trailing_proof_with_offset,
    find_first_proof_marker,
    is_position_commented,
    line_number_from_pos,
    line_positions,
    normalize_shorthand_env_endings,
    split_statement_and_proof,
    split_statement_and_proof_with_offset,
)

__all__ = [
    "is_position_commented",
    "normalize_shorthand_env_endings",
    "find_first_proof_marker",
    "split_statement_and_proof",
    "split_statement_and_proof_with_offset",
    "extract_trailing_proof",
    "extract_trailing_proof_with_offset",
    "line_positions",
    "line_number_from_pos",
    "extract_line_context",
]
