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


# Only include non-sensitive identifiers, counts, booleans, and status tokens.
# Unknown payload keys stay stored for diagnostics but are hidden from API reads.
SAFE_PAYLOAD_FIELDS: dict[str, PayloadPolicy] = {
    "alignment_pages_built_or_replaced": keep_boolean,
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
    "config_hash": keep_hash,
    "content_hash": keep_hash,
    "document_hash": keep_hash,
    "duration_ms": keep_non_negative_number,
    "embedding_count": keep_non_negative_number,
    "embedding_model": keep_token,
    "error_type": keep_token,
    "failed": keep_boolean,
    "file_hash": keep_hash,
    "llm_call_id": keep_token,
    "method": keep_token,
    "missing_document": keep_boolean,
    "model": keep_token,
    "oversized_chunk_count": keep_non_negative_number,
    "page_count": keep_non_negative_number,
    "parent_request_id": keep_token,
    "path": keep_path,
    "payload_hash": keep_hash,
    "provider": keep_token,
    "retry_attempt": keep_non_negative_number,
    "route_path": keep_path,
    "slow": keep_boolean,
    "source_hash": keep_hash,
    "stage": keep_token,
    "status": keep_token,
    "status_code": keep_non_negative_number,
    "statement_count": keep_non_negative_number,
    "total": keep_non_negative_number,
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
