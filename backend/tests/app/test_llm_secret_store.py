from __future__ import annotations

from cryptography.fernet import Fernet
from pydantic import SecretStr
import pytest

from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.secret_store import (
    EncryptedApiKey,
    LlmApiKeySecretStore,
    LlmSecretStoreError,
)


def test_api_key_secret_store_encrypts_and_redacts_plaintext() -> None:
    plaintext = "provider-key-that-must-stay-secret"
    store = LlmApiKeySecretStore(SecretStr(Fernet.generate_key().decode("ascii")))

    encrypted = store.seal(ApiKeySecret(plaintext))

    assert encrypted.storage_value().startswith("fernet:v1:")
    assert plaintext not in encrypted.storage_value()
    assert plaintext not in repr(encrypted)
    opened = store.open(encrypted)
    assert opened.get_secret_value() == plaintext
    assert plaintext not in repr(opened)


def test_api_key_secret_store_fails_closed_without_matching_key() -> None:
    first = LlmApiKeySecretStore(Fernet.generate_key().decode("ascii"))
    second = LlmApiKeySecretStore(Fernet.generate_key().decode("ascii"))
    encrypted = first.seal(ApiKeySecret("provider-secret"))

    with pytest.raises(LlmSecretStoreError, match="cannot be decrypted") as captured:
        second.open(encrypted)

    assert "provider-secret" not in repr(captured.value)


@pytest.mark.parametrize("key", [None, "", "not-a-fernet-key"])
def test_api_key_secret_store_requires_explicit_valid_key(key: str | None) -> None:
    with pytest.raises(LlmSecretStoreError, match="encryption key"):
        LlmApiKeySecretStore(key)


@pytest.mark.parametrize("stored", ["plaintext-provider-secret", None, 42])
def test_encrypted_api_key_rejects_untyped_storage(stored: object) -> None:
    with pytest.raises(LlmSecretStoreError, match="unsupported format"):
        EncryptedApiKey(stored)  # type: ignore[arg-type]
