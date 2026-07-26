"""Hermetic settings, subprocess, and network helpers for tests."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
import ipaddress
import os
import socket
from typing import Any


INVALID_CREDENTIAL = ""
HERMETIC_DATABASE_URL = "sqlite+aiosqlite:///:memory:"
HERMETIC_SYNC_DATABASE_URL = "sqlite:///:memory:"

_CREDENTIAL_ENV_NAMES = (
    "ANTHROPIC_API_KEY",
    "APP_EXTRACTION_LLM_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GOOGLE_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "LLM_API_KEY",
    "OCR_HF_TOKEN",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
)
_OFFLINE_ENV = {
    "CUDA_VISIBLE_DEVICES": "-1",
    "DO_NOT_TRACK": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TRANSFORMERS_OFFLINE": "1",
}
_SAFE_HOST_ENV_NAMES = (
    "LANG",
    "LC_ALL",
    "PATH",
    "PYTHONPATH",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "VIRTUAL_ENV",
)


class NetworkAccessDenied(RuntimeError):
    """An ordinary test attempted to open a network connection."""


def install_hermetic_environment(environ: MutableMapping[str, str]) -> None:
    """Replace host credentials and force supported model libraries offline."""

    environ.update(_OFFLINE_ENV)
    environ["DATABASE_URL"] = HERMETIC_DATABASE_URL
    environ["SYNC_DATABASE_URL"] = HERMETIC_SYNC_DATABASE_URL
    environ["REDIS_URL"] = "redis://127.0.0.1:1/15"
    environ["CELERY_BROKER_URL"] = "redis://127.0.0.1:1/15"
    environ["LLM_MODEL_KWARGS_JSON"] = ""
    environ["MATH_READER_CONFIG_PATH"] = (
        f"/tmp/math-reader-test-config-{os.getpid()}/config.json"
    )
    environ["MATH_READER_OCR_BOOT_PREFERENCE"] = '{"provider":"glmocr"}'
    environ["HTTP_PROXY"] = "http://127.0.0.1:1"
    environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    environ["ALL_PROXY"] = "http://127.0.0.1:1"
    environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
    for name in _CREDENTIAL_ENV_NAMES:
        environ[name] = INVALID_CREDENTIAL


def sanitized_subprocess_env(
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a small subprocess environment without copying host secrets."""

    result = {
        name: value
        for name in _SAFE_HOST_ENV_NAMES
        if (value := os.environ.get(name)) is not None
    }
    install_hermetic_environment(result)
    if overrides:
        result.update(overrides)
    return result


def test_settings(**overrides: Any):
    """Construct uncached application settings without reading an env file."""

    from app.core.config import Settings

    return Settings(_env_file=None, **overrides)


def is_loopback_address(address: object) -> bool:
    """Return whether a socket address is unambiguously local."""

    if isinstance(address, str):
        host = address
    elif isinstance(address, tuple) and address:
        host = address[0]
    else:
        return False
    if not isinstance(host, str):
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def deny_network(monkeypatch: Any, *, allow_loopback: bool) -> None:
    """Deny new INET connections, optionally retaining loopback access."""

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_sendto = socket.socket.sendto
    original_getaddrinfo = socket.getaddrinfo

    def require_allowed(sock: socket.socket, address: object) -> None:
        if sock.family not in {socket.AF_INET, socket.AF_INET6}:
            return
        if allow_loopback and is_loopback_address(address):
            return
        raise NetworkAccessDenied(
            "Network access is disabled for ordinary tests; use the registered "
            "loopback or network marker."
        )

    def guarded_connect(sock: socket.socket, address: object) -> Any:
        require_allowed(sock, address)
        return original_connect(sock, address)  # type: ignore[arg-type]

    def guarded_connect_ex(sock: socket.socket, address: object) -> int:
        require_allowed(sock, address)
        return original_connect_ex(sock, address)  # type: ignore[arg-type]

    def guarded_sendto(sock: socket.socket, data: bytes, *args: object) -> int:
        if not args:
            raise TypeError("sendto requires a destination")
        require_allowed(sock, args[-1])
        return original_sendto(sock, data, *args)  # type: ignore[arg-type]

    def guarded_getaddrinfo(host: object, *args: object, **kwargs: object):
        if allow_loopback and is_loopback_address(host):
            return original_getaddrinfo(host, *args, **kwargs)
        raise NetworkAccessDenied(
            "DNS access is disabled for ordinary tests; use the registered "
            "network marker."
        )

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", guarded_sendto)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
