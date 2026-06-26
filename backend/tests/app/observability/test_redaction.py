from __future__ import annotations

from app.observability.redaction import sanitize_observability_payload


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
