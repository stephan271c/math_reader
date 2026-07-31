"""Shared digest helpers for canonical backend hashes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping


def canonical_json_bytes(payload: object, *, ensure_ascii: bool = True) -> bytes:
    """Serialize a JSON value using the backend's deterministic byte contract."""

    return json.dumps(
        payload,
        ensure_ascii=ensure_ascii,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(payload: object, *, ensure_ascii: bool = True) -> str:
    return sha256_hex(canonical_json_bytes(payload, ensure_ascii=ensure_ascii))


def checksummed_output_bundle(
    artifacts: Mapping[str, bytes],
    *,
    checksum_name: str = "SHA256SUMS",
) -> dict[str, bytes]:
    """Return artifact bytes plus a deterministic sha256sum-compatible index."""

    if checksum_name in artifacts:
        raise ValueError(f"artifact bundle already contains {checksum_name!r}")
    bundle = dict(artifacts)
    bundle[checksum_name] = b"".join(
        f"{sha256_hex(content)}  {name}\n".encode("utf-8")
        for name, content in sorted(artifacts.items())
    )
    return bundle
