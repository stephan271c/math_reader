from __future__ import annotations

import pytest

from app.observability.redaction import (
    sanitize_observability_payload,
    sanitize_observability_text,
)


@pytest.mark.parametrize(
    ("value", "secret", "expected_fragment"),
    [
        (
            "Authorization: Bearer bearer-secret",
            "bearer-secret",
            "Authorization: [redacted]",
        ),
        (
            'ProviderAuthError {"Authorization": "Basic abc123=="}',
            "abc123==",
            '"Authorization": "[redacted]"',
        ),
        ("api_key=plain-secret", "plain-secret", "api_key=[redacted]"),
        (
            'headers={"apiToken":"token-secret"}',
            "token-secret",
            '"apiToken":"[redacted]"',
        ),
        (
            "https://user:password@example.test/v1",
            "user:password@",
            "https://[redacted]@example.test/v1",
        ),
        ("provider rejected sk-secret12345678", "secret12345678", "sk-[redacted]"),
    ],
)
def test_sanitize_observability_text_redacts_credential_shapes(
    value: str,
    secret: str,
    expected_fragment: str,
) -> None:
    sanitized = sanitize_observability_text(value)

    assert secret not in sanitized
    assert expected_fragment in sanitized


def test_sanitize_observability_text_preserves_metric_fields() -> None:
    value = 'provider error {"total_tokens": 42, "prompt_tokens": 21}'

    assert sanitize_observability_text(value) == value


def test_sanitize_observability_payload_owns_nested_credential_matrix() -> None:
    payload = {
        "provider": "openai",
        "api_key": "plain-secret",
        "nested": {
            "headers": {"Authorization": "Bearer nested-secret"},
            "prompt_tokens": 15,
            "total_tokens": 20,
        },
        "items": [
            {
                "url": "https://name:password@example.test/v1",
                "status": "failed",
            }
        ],
    }

    assert sanitize_observability_payload(payload) == {
        "provider": "openai",
        "api_key": "[redacted]",
        "nested": {
            "headers": {"Authorization": "[redacted]"},
            "prompt_tokens": 15,
            "total_tokens": 20,
        },
        "items": [
            {
                "url": "https://[redacted]@example.test/v1",
                "status": "failed",
            }
        ],
    }


def test_sanitize_observability_payload_redacts_token_suffix_keys() -> None:
    payload = {
        "session_token": "session-secret",
        "authToken": "auth-secret",
        "apiToken": "api-secret",
        "prompt_tokens": 15,
        "total_tokens": 20,
        "cached_input_tokens": 7,
        "reasoning_tokens": 3,
        "message": "authToken=auth-secret apiToken=api-secret session_token=session-secret",
    }

    assert sanitize_observability_payload(payload) == {
        "session_token": "[redacted]",
        "authToken": "[redacted]",
        "apiToken": "[redacted]",
        "prompt_tokens": 15,
        "total_tokens": 20,
        "cached_input_tokens": 7,
        "reasoning_tokens": 3,
        "message": "authToken=[redacted] apiToken=[redacted] session_token=[redacted]",
    }


def test_sanitize_observability_payload_does_not_mutate_input() -> None:
    payload = {
        "safe": {"provider": "openai"},
        "nested": [{"api_key": "sk-secret12345678"}],
    }

    sanitized = sanitize_observability_payload(payload)

    assert sanitized == {
        "safe": {"provider": "openai"},
        "nested": [{"api_key": "[redacted]"}],
    }
    assert payload == {
        "safe": {"provider": "openai"},
        "nested": [{"api_key": "sk-secret12345678"}],
    }
