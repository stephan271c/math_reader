"""Best-effort redaction for observability text and JSON before persistence.

Redaction is storage hygiene, not an authorization boundary. API responses
still project stored payloads through the explicit safe-payload allow-list.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any


REDACTED = "[redacted]"

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "apikey",
        "authorization",
        "bearer",
        "bearertoken",
        "clientsecret",
        "extractionapikey",
        "extractionllmapikey",
        "password",
        "secret",
        "token",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "agentapikey",
    }
)
_SENSITIVE_KEY_SUFFIXES = ("apikey", "password", "secret", "authorization", "token")
_NON_SECRET_TOKEN_KEY_NAMES = frozenset(
    {
        "cachedinputtokens",
        "completiontokens",
        "inputtokens",
        "outputtokens",
        "prompttokens",
        "reasoningtokens",
        "totaltokens",
    }
)

_URL_CREDENTIALS_PATTERN = re.compile(
    r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)(?P<credentials>[^/\s:@]+:[^/\s@]+@)",
    re.IGNORECASE,
)
_AUTHORIZATION_PATTERN = re.compile(
    r"\b(authorization\s*[:=]\s*)"
    r"(?:(?:bearer|basic|token|apikey|api-key)\s+)?[A-Za-z0-9._~+/=-]+",
    re.IGNORECASE,
)
_BEARER_PATTERN = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_OPENAI_STYLE_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_SENSITIVE_ASSIGNMENT_PATTERN = re.compile(
    r"\b(api[_-]?key|apikey|api[_-]?token|agentApiKey|auth[_-]?token|"
    r"extraction_api_key|password|session[_-]?token|secret|token)"
    r"(\s*[:=]\s*)([\"']?)[^\"'\s,;}\]]+",
    re.IGNORECASE,
)
_QUOTED_KEYED_VALUE_PATTERN = re.compile(
    r"(?P<key_quote>[\"'])(?P<key>[A-Za-z0-9_-]+)(?P=key_quote)"
    r"(?P<separator>\s*[:=]\s*)"
    r"(?P<value_quote>[\"'])(?P<value>.*?)(?P=value_quote)"
)
_UNQUOTED_KEY_QUOTED_VALUE_PATTERN = re.compile(
    r"\b(?P<key>[A-Za-z0-9_-]+)"
    r"(?P<separator>\s*[:=]\s*)"
    r"(?P<value_quote>[\"'])(?P<value>.*?)(?P=value_quote)"
)


def sanitize_observability_text(value: str) -> str:
    """Remove common credential shapes from log messages and error text."""

    sanitized = _URL_CREDENTIALS_PATTERN.sub(
        lambda match: f"{match.group('scheme')}{REDACTED}@",
        value,
    )
    sanitized = _AUTHORIZATION_PATTERN.sub(
        lambda match: f"{match.group(1)}{REDACTED}",
        sanitized,
    )
    sanitized = _QUOTED_KEYED_VALUE_PATTERN.sub(
        _redact_serialized_keyed_value,
        sanitized,
    )
    sanitized = _UNQUOTED_KEY_QUOTED_VALUE_PATTERN.sub(
        _redact_serialized_keyed_value,
        sanitized,
    )
    sanitized = _BEARER_PATTERN.sub("Bearer [redacted]", sanitized)
    sanitized = _OPENAI_STYLE_KEY_PATTERN.sub("sk-[redacted]", sanitized)
    sanitized = _SENSITIVE_ASSIGNMENT_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}{match.group(3)}{REDACTED}",
        sanitized,
    )
    return sanitized


def sanitize_observability_payload(value: Any) -> Any:
    """Recursively redact sensitive keys and strings in JSON-compatible payloads."""

    if isinstance(value, Mapping):
        return {
            key: REDACTED
            if _is_sensitive_key(key)
            else sanitize_observability_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize_observability_payload(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_observability_payload(item) for item in value]
    if isinstance(value, str):
        return sanitize_observability_text(value)
    return value


def _redact_serialized_keyed_value(match: re.Match[str]) -> str:
    if not _is_sensitive_key(match.group("key")):
        return match.group(0)
    key_quote = match.groupdict().get("key_quote") or ""
    value_quote = match.group("value_quote")
    return (
        f"{key_quote}{match.group('key')}{key_quote}"
        f"{match.group('separator')}{value_quote}{REDACTED}{value_quote}"
    )


def _is_sensitive_key(key: object) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
    if normalized in _NON_SECRET_TOKEN_KEY_NAMES:
        return False
    if normalized in _SENSITIVE_KEY_NAMES:
        return True
    return normalized.endswith(_SENSITIVE_KEY_SUFFIXES)
