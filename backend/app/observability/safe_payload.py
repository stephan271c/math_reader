from __future__ import annotations

from decimal import Decimal
import math
import re
from typing import Any
from uuid import UUID

SAFE_PAYLOAD_FIELDS = {
    "alignment_rebuilt": "boolean",
    "block_count": "number",
    "cached_chunk_count": "number",
    "cached_chunk_ids": "string_list",
    "chunk_count": "number",
    "chunk_hash": "hash",
    "chunk_id": "token",
    "chunk_index": "number",
    "chunk_total": "number",
    "client_host": "token",
    "completed": "number",
    "config_hash": "hash",
    "content_hash": "hash",
    "document_hash": "hash",
    "duration_ms": "number",
    "embedding_count": "number",
    "embedding_model": "token",
    "error_type": "token",
    "failed": "boolean",
    "file_hash": "hash",
    "llm_call_id": "token",
    "method": "token",
    "missing_document": "boolean",
    "model": "token",
    "oversized_chunk_count": "number",
    "page_count": "number",
    "parent_request_id": "token",
    "path": "path",
    "payload_hash": "hash",
    "provider": "token",
    "retry_attempt": "number",
    "route_path": "path",
    "slow": "boolean",
    "source_hash": "hash",
    "stage": "token",
    "status": "token",
    "status_code": "number",
    "statement_count": "number",
    "total": "number",
    "upsert_count": "number",
    "vector_write_count": "number",
    "verify_generation": "boolean",
}

_UNSAFE_STRING_MARKERS = (
    "bearer ",
    "api_key",
    "apikey",
    "authorization:",
    "completion",
    "markdown",
    "password",
    "prompt",
    "secret",
    "source_pdf",
    "token",
)
_SAFE_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,127}$")
_SAFE_HASH_PATTERN = re.compile(r"^[A-Fa-f0-9]{16,128}$")
_SAFE_PATH_PATTERN = re.compile(r"^/[A-Za-z0-9._~!$&'()*+,;=:@%/{}/-]{0,511}$")
_UNSAFE_VALUE = object()


def project_safe_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None

    projected: dict[str, Any] = {}
    for raw_key, value in payload.items():
        key = str(raw_key)
        sanitizer_name = SAFE_PAYLOAD_FIELDS.get(key)
        if sanitizer_name is None:
            continue

        safe_value = _sanitize_value(sanitizer_name, value)
        if safe_value is not _UNSAFE_VALUE:
            projected[key] = safe_value

    return projected or None


def _sanitize_value(sanitizer_name: str, value: Any) -> Any:
    if value is None:
        return None
    if sanitizer_name == "boolean":
        return _sanitize_boolean(value)
    if sanitizer_name == "number":
        return _sanitize_number(value)
    if sanitizer_name == "token":
        return _sanitize_token(value)
    if sanitizer_name == "path":
        return _sanitize_path(value)
    if sanitizer_name == "hash":
        return _sanitize_hash(value)
    if sanitizer_name == "string_list":
        return _sanitize_string_list(value)
    return _UNSAFE_VALUE


def _sanitize_boolean(value: Any) -> bool | object:
    if isinstance(value, bool):
        return value
    return _UNSAFE_VALUE


def _sanitize_number(value: Any) -> int | float | object:
    if isinstance(value, bool):
        return _UNSAFE_VALUE
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return _UNSAFE_VALUE


def _sanitize_token(value: Any) -> str | object:
    if isinstance(value, Decimal | UUID):
        value = str(value)
    if not isinstance(value, str):
        return _UNSAFE_VALUE
    return value if _is_safe_token(value) else _UNSAFE_VALUE


def _sanitize_path(value: Any) -> str | object:
    if not isinstance(value, str):
        return _UNSAFE_VALUE
    return value if _is_safe_path(value) else _UNSAFE_VALUE


def _sanitize_hash(value: Any) -> str | object:
    if not isinstance(value, str):
        return _UNSAFE_VALUE
    return value if _is_safe_hash(value) else _UNSAFE_VALUE


def _sanitize_string_list(value: Any) -> list[str] | object:
    if not isinstance(value, list | tuple):
        return _UNSAFE_VALUE
    projected = [_sanitize_token(item) for item in value]
    if any(item is _UNSAFE_VALUE for item in projected):
        return _UNSAFE_VALUE
    return projected


def _is_safe_token(value: str) -> bool:
    normalized = value.lower()
    if any(marker in normalized for marker in _UNSAFE_STRING_MARKERS):
        return False
    return _SAFE_TOKEN_PATTERN.fullmatch(value) is not None


def _is_safe_path(value: str) -> bool:
    normalized = value.lower()
    if any(marker in normalized for marker in _UNSAFE_STRING_MARKERS):
        return False
    return _SAFE_PATH_PATTERN.fullmatch(value) is not None


def _is_safe_hash(value: str) -> bool:
    return _SAFE_HASH_PATTERN.fullmatch(value) is not None
