"""Opaque authenticated references for exact external-source read positions."""

from __future__ import annotations

from base64 import b64decode, urlsafe_b64encode
from collections.abc import Callable
import hmac
import json
from uuid import UUID

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

from app.external_sources.contracts import ExternalSourceReadReference
from app.external_sources.errors import (
    ExternalSourceHandleError,
    ExternalSourceInvariantError,
)
from app.external_sources.models import ExternalSource


EXTERNAL_SOURCE_READ_REF_MAX_CHARS = 512
EXTERNAL_SOURCE_READ_REF_TTL_SECONDS = 24 * 60 * 60
_READ_REF_PREFIX = "external-read:v1:"
_READ_REF_KEY_CONTEXT = b"math-reader/external-source-read-ref/v1"


class ExternalSourceReadRefCodec:
    """Seal and admit bounded read capabilities without exposing coordinates."""

    def __init__(
        self,
        encryption_key: SecretStr | str | None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        raw_key = (
            encryption_key.get_secret_value()
            if isinstance(encryption_key, SecretStr)
            else encryption_key
        )
        if not isinstance(raw_key, str) or not raw_key:
            raise ExternalSourceInvariantError(
                "External-source read-ref encryption key is not provisioned."
            )
        try:
            key_bytes = b64decode(
                raw_key.encode("ascii"), altchars=b"-_", validate=True
            )
            if len(key_bytes) != 32:
                raise ValueError("invalid key length")
            derived_key = urlsafe_b64encode(
                hmac.digest(key_bytes, _READ_REF_KEY_CONTEXT, "sha256")
            )
            self._fernet = Fernet(derived_key)
        except (TypeError, UnicodeEncodeError, ValueError) as exc:
            raise ExternalSourceInvariantError(
                "External-source read-ref encryption key is invalid."
            ) from exc
        self._clock = clock

    def seal(self, reference: ExternalSourceReadReference) -> str:
        payload = json.dumps(
            [
                1,
                reference.source,
                reference.document_id.hex,
                reference.content_hash,
                reference.first_line,
            ],
            separators=(",", ":"),
        ).encode("utf-8")
        token = (
            self._fernet.encrypt(payload)
            if self._clock is None
            else self._fernet.encrypt_at_time(payload, int(self._clock()))
        )
        read_ref = _READ_REF_PREFIX + token.decode("ascii")
        if len(read_ref) > EXTERNAL_SOURCE_READ_REF_MAX_CHARS:
            raise ExternalSourceInvariantError(
                "External-source read ref exceeded its fixed bound."
            )
        return read_ref

    def open(self, read_ref: str) -> ExternalSourceReadReference:
        if (
            not isinstance(read_ref, str)
            or not read_ref.startswith(_READ_REF_PREFIX)
            or len(read_ref) > EXTERNAL_SOURCE_READ_REF_MAX_CHARS
            or read_ref != read_ref.strip()
        ):
            raise ExternalSourceHandleError("External-source read ref is invalid.")
        token = read_ref[len(_READ_REF_PREFIX) :]
        try:
            payload = (
                self._fernet.decrypt(
                    token.encode("ascii"), ttl=EXTERNAL_SOURCE_READ_REF_TTL_SECONDS
                )
                if self._clock is None
                else self._fernet.decrypt_at_time(
                    token.encode("ascii"),
                    ttl=EXTERNAL_SOURCE_READ_REF_TTL_SECONDS,
                    current_time=int(self._clock()),
                )
            )
            value = json.loads(payload)
            if (
                not isinstance(value, list)
                or len(value) != 5
                or value[0] != 1
                or not isinstance(value[1], str)
                or not isinstance(value[2], str)
                or not isinstance(value[3], str)
                or type(value[4]) is not int
            ):
                raise ValueError("invalid payload")
            source = ExternalSource(value[1]).value
            document_id = UUID(value[2])
            if value[2] != document_id.hex:
                raise ValueError("non-canonical document identity")
            return ExternalSourceReadReference(
                source=source,  # type: ignore[arg-type]
                document_id=document_id,
                content_hash=value[3],
                first_line=value[4],
            )
        except (
            InvalidToken,
            TypeError,
            UnicodeDecodeError,
            UnicodeEncodeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise ExternalSourceHandleError(
                "External-source read ref is invalid or expired."
            ) from exc


__all__ = [
    "EXTERNAL_SOURCE_READ_REF_MAX_CHARS",
    "EXTERNAL_SOURCE_READ_REF_TTL_SECONDS",
    "ExternalSourceReadRefCodec",
]
