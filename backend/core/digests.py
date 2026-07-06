"""Shared digest helpers for canonical backend hashes."""

from __future__ import annotations

import hashlib
import json


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(payload: object, *, ensure_ascii: bool = True) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=ensure_ascii,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
