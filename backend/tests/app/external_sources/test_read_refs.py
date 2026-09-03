from __future__ import annotations

from uuid import UUID

from cryptography.fernet import Fernet
import pytest

from app.external_sources.contracts import ExternalSourceReadReference
from app.external_sources.errors import (
    ExternalSourceHandleError,
    ExternalSourceInvariantError,
)
from app.external_sources.read_refs import (
    EXTERNAL_SOURCE_READ_REF_MAX_CHARS,
    EXTERNAL_SOURCE_READ_REF_TTL_SECONDS,
    ExternalSourceReadRefCodec,
)


def _reference() -> ExternalSourceReadReference:
    return ExternalSourceReadReference(
        source="nlab",
        document_id=UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
        content_hash="b" * 64,
        first_line=73,
    )


def test_read_ref_is_bounded_opaque_and_round_trips_exact_facts() -> None:
    codec = ExternalSourceReadRefCodec(Fernet.generate_key().decode("ascii"))

    read_ref = codec.seal(_reference())

    assert len(read_ref) <= EXTERNAL_SOURCE_READ_REF_MAX_CHARS
    assert "nlab" not in read_ref
    assert "aaaaaaaa" not in read_ref
    assert "73" not in read_ref
    assert codec.open(read_ref) == _reference()


@pytest.mark.parametrize("read_ref", ["", "not-a-ref", " external-read:v1:x"])
def test_read_ref_rejects_malformed_values(read_ref: str) -> None:
    codec = ExternalSourceReadRefCodec(Fernet.generate_key().decode("ascii"))

    with pytest.raises(ExternalSourceHandleError, match="invalid"):
        codec.open(read_ref)


def test_read_ref_rejects_tampering_and_another_key() -> None:
    codec = ExternalSourceReadRefCodec(Fernet.generate_key().decode("ascii"))
    other = ExternalSourceReadRefCodec(Fernet.generate_key().decode("ascii"))
    read_ref = codec.seal(_reference())
    changed = read_ref[:40] + ("A" if read_ref[40] != "A" else "B") + read_ref[41:]

    with pytest.raises(ExternalSourceHandleError, match="invalid or expired"):
        codec.open(changed)
    with pytest.raises(ExternalSourceHandleError, match="invalid or expired"):
        other.open(read_ref)


def test_read_ref_expires_at_the_fixed_ttl() -> None:
    now = [1_800_000_000.0]
    codec = ExternalSourceReadRefCodec(
        Fernet.generate_key().decode("ascii"), clock=lambda: now[0]
    )
    read_ref = codec.seal(_reference())
    now[0] += EXTERNAL_SOURCE_READ_REF_TTL_SECONDS + 1

    with pytest.raises(ExternalSourceHandleError, match="expired"):
        codec.open(read_ref)


@pytest.mark.parametrize("key", [None, "", "not-a-fernet-key"])
def test_read_ref_codec_requires_valid_provisioned_key(key: str | None) -> None:
    with pytest.raises(ExternalSourceInvariantError, match="encryption key"):
        ExternalSourceReadRefCodec(key)
