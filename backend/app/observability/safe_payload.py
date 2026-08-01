"""Allow-list projection for payloads exposed by observability APIs.

Persisted payloads may contain redacted diagnostic context. Timeline responses
only return fields whose names and value shapes are explicitly safe here.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
import math
import re
from typing import Any
from uuid import UUID

PayloadPolicy = Callable[[Any], Any]

_SAFE_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,127}$")
_SAFE_DIAGNOSTIC_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+#-]{0,191}$")
_SAFE_HASH_PATTERN = re.compile(r"^[A-Fa-f0-9]{16,128}$")
_SAFE_PATH_PATTERN = re.compile(r"^/[A-Za-z0-9._~!$&'()*+,;=:@%/{}/-]{0,511}$")
_UNSAFE_VALUE = object()


def keep_boolean(value: Any) -> bool | object:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    return _UNSAFE_VALUE


def keep_non_negative_number(value: Any) -> int | float | object:
    if value is None:
        return None
    if isinstance(value, bool):
        return _UNSAFE_VALUE
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and math.isfinite(value) and value >= 0:
        return value
    return _UNSAFE_VALUE


def keep_token(value: Any) -> str | object:
    if value is None:
        return None
    if isinstance(value, Decimal | UUID):
        value = str(value)
    if not isinstance(value, str):
        return _UNSAFE_VALUE
    return value if _SAFE_TOKEN_PATTERN.fullmatch(value) is not None else _UNSAFE_VALUE


def keep_path(value: Any) -> str | object:
    if value is None:
        return None
    if not isinstance(value, str):
        return _UNSAFE_VALUE
    return value if _SAFE_PATH_PATTERN.fullmatch(value) is not None else _UNSAFE_VALUE


def keep_hash(value: Any) -> str | object:
    if value is None:
        return None
    if not isinstance(value, str):
        return _UNSAFE_VALUE
    return value if _SAFE_HASH_PATTERN.fullmatch(value) is not None else _UNSAFE_VALUE


def keep_token_list(value: Any) -> list[str] | object:
    if value is None:
        return None
    if not isinstance(value, list | tuple):
        return _UNSAFE_VALUE
    projected = [keep_token(item) for item in value]
    if any(item is _UNSAFE_VALUE for item in projected):
        return _UNSAFE_VALUE
    return projected


def keep_token_count_mapping(value: Any) -> dict[str, int] | object:
    if not isinstance(value, dict) or len(value) > 32:
        return _UNSAFE_VALUE
    projected: dict[str, int] = {}
    for raw_key, raw_count in value.items():
        key = keep_token(raw_key)
        count = keep_non_negative_number(raw_count)
        if not isinstance(key, str) or not isinstance(count, int):
            return _UNSAFE_VALUE
        projected[key] = count
    return projected


def _keep_bounded_diagnostic_value(value: Any, *, depth: int) -> Any:
    if depth > 5:
        return _UNSAFE_VALUE
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return keep_non_negative_number(value)
    if isinstance(value, str):
        return (
            value
            if _SAFE_DIAGNOSTIC_TOKEN_PATTERN.fullmatch(value) is not None
            else _UNSAFE_VALUE
        )
    if isinstance(value, dict) and len(value) <= 24:
        projected: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key = keep_token(raw_key)
            item = _keep_bounded_diagnostic_value(raw_value, depth=depth + 1)
            if not isinstance(key, str) or item is _UNSAFE_VALUE:
                return _UNSAFE_VALUE
            projected[key] = item
        return projected
    if isinstance(value, list | tuple) and len(value) <= 16:
        projected_items = [
            _keep_bounded_diagnostic_value(item, depth=depth + 1) for item in value
        ]
        if any(item is _UNSAFE_VALUE for item in projected_items):
            return _UNSAFE_VALUE
        return projected_items
    return _UNSAFE_VALUE


def keep_bounded_diagnostic_records(value: Any) -> list[dict[str, Any]] | object:
    if not isinstance(value, list | tuple) or len(value) > 5:
        return _UNSAFE_VALUE
    projected = _keep_bounded_diagnostic_value(value, depth=0)
    if not isinstance(projected, list) or any(
        not isinstance(item, dict) for item in projected
    ):
        return _UNSAFE_VALUE
    return projected


# Only include non-sensitive identifiers, counts, booleans, and status tokens.
# Unknown payload keys stay stored for diagnostics but are hidden from API reads.
SAFE_PAYLOAD_FIELDS: dict[str, PayloadPolicy] = {
    "alignment_pages_built_or_replaced": keep_boolean,
    "ambiguous_statement_count": keep_non_negative_number,
    "aux_attempt_count": keep_non_negative_number,
    "aux_available": keep_boolean,
    "aux_bibliography_mapping_count": keep_non_negative_number,
    "aux_compilation_profile": keep_token,
    "aux_had_errors": keep_boolean,
    "aux_label_mapping_count": keep_non_negative_number,
    "aux_runner_policy_version": keep_token,
    "aux_runner_profile": keep_token,
    "aux_status": keep_token,
    "aux_successful_engine": keep_token,
    "block_count": keep_non_negative_number,
    "cached_chunk_count": keep_non_negative_number,
    "cached_chunk_ids": keep_token_list,
    "chunk_count": keep_non_negative_number,
    "chunk_hash": keep_hash,
    "chunk_id": keep_token,
    "chunk_index": keep_non_negative_number,
    "chunk_total": keep_non_negative_number,
    "client_host": keep_token,
    "completed": keep_non_negative_number,
    "canonical_arxiv_id": keep_token,
    "config_hash": keep_hash,
    "content_hash": keep_hash,
    "document_hash": keep_hash,
    "duration_ms": keep_non_negative_number,
    "embedding_count": keep_non_negative_number,
    "embedding_backend": keep_token,
    "embedding_batch_size": keep_non_negative_number,
    "embedding_device": keep_token,
    "embedding_model": keep_token,
    "embedding_verbose_diagnostics": keep_boolean,
    "excluded_statement_count": keep_non_negative_number,
    "error_type": keep_token,
    "failed": keep_boolean,
    "file_hash": keep_hash,
    "invalid_mapping_count": keep_non_negative_number,
    "invalid_statement_count": keep_non_negative_number,
    "label_identity_conflict_count": keep_non_negative_number,
    "label_identity_conflict_examples": keep_bounded_diagnostic_records,
    "llm_call_id": keep_token,
    "method": keep_token,
    "missing_document": keep_boolean,
    "model": keep_token,
    "matched_statement_count": keep_non_negative_number,
    "merged_row_abstained_count": keep_non_negative_number,
    "merged_row_detected_count": keep_non_negative_number,
    "merged_row_recovery_examples": keep_bounded_diagnostic_records,
    "merged_row_split_recovered_count": keep_non_negative_number,
    "matcher_version": keep_token,
    "missing_or_excluded_target_count": keep_non_negative_number,
    "non_statement_target_count": keep_non_negative_number,
    "oversized_chunk_count": keep_non_negative_number,
    "ocr_layout_alignment_hydration_ms": keep_non_negative_number,
    "ocr_layout_cache_build_duration_ms": keep_non_negative_number,
    "ocr_layout_cache_entry_count": keep_non_negative_number,
    "ocr_layout_cache_eviction_count": keep_non_negative_number,
    "ocr_layout_cache_hit": keep_boolean,
    "ocr_layout_context_construction_ms": keep_non_negative_number,
    "ocr_layout_database_hydration_ms": keep_non_negative_number,
    "page_count": keep_non_negative_number,
    "parent_request_id": keep_token,
    "path": keep_path,
    "payload_hash": keep_hash,
    "provider": keep_token,
    "proposed_recovered_statement_count": keep_non_negative_number,
    "proof_ambiguous_count": keep_non_negative_number,
    "proof_abstained_count": keep_non_negative_number,
    "proof_already_complete_count": keep_non_negative_number,
    "proof_attached_count": keep_non_negative_number,
    "proof_before_owner_rejection_count": keep_non_negative_number,
    "proof_located_count": keep_non_negative_number,
    "proof_owned_count": keep_non_negative_number,
    "proof_proposed_attachment_count": keep_non_negative_number,
    "proof_unowned_count": keep_non_negative_number,
    "recovered_statement_count": keep_non_negative_number,
    "reference_conflict_count": keep_non_negative_number,
    "reference_corroborated_count": keep_non_negative_number,
    "reference_eligible_count": keep_non_negative_number,
    "reference_mention_count": keep_non_negative_number,
    "reference_projected_count": keep_non_negative_number,
    "reference_self_target_count": keep_non_negative_number,
    "remote_pdf_byte_count": keep_non_negative_number,
    "remote_pdf_sha256": keep_hash,
    "retry_attempt": keep_non_negative_number,
    "route_path": keep_path,
    "slow": keep_boolean,
    "source_hash": keep_hash,
    "stage": keep_token,
    "status": keep_token,
    "status_code": keep_non_negative_number,
    "statement_count": keep_non_negative_number,
    "statement_no_link_reason_counts": keep_token_count_mapping,
    "tex_extractor_version": keep_token,
    "tex_source_byte_count": keep_non_negative_number,
    "tex_source_magic_type": keep_token,
    "tex_source_sha256": keep_hash,
    "tex_source_status": keep_token,
    "tex_statement_count": keep_non_negative_number,
    "total": keep_non_negative_number,
    "unmatched_statement_count": keep_non_negative_number,
    "upsert_count": keep_non_negative_number,
    "vector_write_count": keep_non_negative_number,
    "verify_generation": keep_boolean,
}


def project_safe_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the API-safe subset of a stored event payload."""

    if payload is None:
        return None

    projected: dict[str, Any] = {}
    for raw_key, value in payload.items():
        key = str(raw_key)
        policy = SAFE_PAYLOAD_FIELDS.get(key)
        if policy is None:
            continue

        safe_value = policy(value)
        if safe_value is not _UNSAFE_VALUE:
            projected[key] = safe_value

    return projected or None
