"""Authenticated storage boundary for provider API keys."""

from __future__ import annotations

from dataclasses import dataclass, field

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

from app.llm_registry.contracts import ApiKeySecret


_CIPHERTEXT_PREFIX = "fernet:v1:"


class LlmSecretStoreError(RuntimeError):
    """Raised without secret material when the store cannot seal or open a key."""


@dataclass(frozen=True, slots=True)
class EncryptedApiKey:
    """Opaque authenticated ciphertext safe to persist but not to expose."""

    _value: str = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self._value, str) or not self._value.startswith(
            _CIPHERTEXT_PREFIX
        ):
            raise LlmSecretStoreError("Stored LLM API key has an unsupported format.")

    def storage_value(self) -> str:
        return self._value


class LlmApiKeySecretStore:
    """Fernet-backed API-key store with one explicitly provisioned master key."""

    def __init__(self, encryption_key: SecretStr | str | None) -> None:
        raw_key = (
            encryption_key.get_secret_value()
            if isinstance(encryption_key, SecretStr)
            else encryption_key
        )
        if not isinstance(raw_key, str) or not raw_key:
            raise LlmSecretStoreError("LLM secret encryption key is not provisioned.")
        try:
            self._fernet = Fernet(raw_key.encode("ascii"))
        except (TypeError, ValueError) as exc:
            raise LlmSecretStoreError("LLM secret encryption key is invalid.") from exc

    def seal(self, api_key: ApiKeySecret) -> EncryptedApiKey:
        ciphertext = self._fernet.encrypt(
            api_key.get_secret_value().encode("utf-8")
        ).decode("ascii")
        return EncryptedApiKey(f"{_CIPHERTEXT_PREFIX}{ciphertext}")

    def open(self, encrypted: EncryptedApiKey) -> ApiKeySecret:
        token = encrypted.storage_value()[len(_CIPHERTEXT_PREFIX) :]
        try:
            plaintext = self._fernet.decrypt(token.encode("ascii")).decode("utf-8")
            return ApiKeySecret(plaintext)
        except (InvalidToken, UnicodeDecodeError, ValueError) as exc:
            raise LlmSecretStoreError(
                "Stored LLM API key cannot be decrypted."
            ) from exc


__all__ = [
    "EncryptedApiKey",
    "LlmApiKeySecretStore",
    "LlmSecretStoreError",
]
