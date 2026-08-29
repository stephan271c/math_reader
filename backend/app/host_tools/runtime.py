"""Immutable process-boot availability for the optional host-tool bridge."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from threading import Lock
from typing import Literal

from app.core.config import Settings

from .client import (
    AvailableHostToolSnapshot,
    HostToolCapabilitySnapshot,
    HostToolClient,
    HostToolSyncClient,
    UnavailableHostToolSnapshot,
)
from .spool import (
    DEFAULT_STALE_AFTER_SECONDS,
    HostToolSpool,
    HostToolSpoolError,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class UnavailableHostToolRuntime:
    """One safely classified bridge failure retained for the process lifetime."""

    reason: Literal["not_configured", "unreachable", "incompatible"]


type HostToolRuntime = AvailableHostToolSnapshot | UnavailableHostToolRuntime | None


class HostToolProcessState:
    """Own the at-most-once host-tool snapshot for one worker process."""

    __slots__ = ("_capture_lock", "_captured", "_runtime")

    def __init__(self) -> None:
        self._capture_lock = Lock()
        self._captured = False
        self._runtime: HostToolRuntime = None

    @property
    def captured(self) -> bool:
        with self._capture_lock:
            return self._captured

    def capture(self, runtime: HostToolRuntime) -> HostToolRuntime:
        with self._capture_lock:
            if self._captured:
                return self._runtime
            self._runtime = runtime
            self._captured = True
            return runtime

    def runtime(self) -> HostToolRuntime:
        with self._capture_lock:
            if not self._captured:
                raise RuntimeError(
                    "Host-tool capabilities have not been captured for this process."
                )
            return self._runtime


def _client_configuration(settings: Settings) -> tuple[str, str] | None:
    token = settings.host_tool_token
    if not settings.host_tool_base_url or token is None:
        return None
    raw_token = token.get_secret_value()
    if not raw_token:
        return None
    return settings.host_tool_base_url, raw_token


def build_host_tool_client(settings: Settings) -> HostToolClient:
    """Build one loop-local client without re-running capability discovery."""

    configuration = _client_configuration(settings)
    if configuration is None:
        raise RuntimeError("Host-tool agent transport is not configured.")
    base_url, token = configuration
    return HostToolClient(base_url=base_url, token=token)


def build_host_tool_sync_client(settings: Settings) -> HostToolSyncClient:
    """Build one blocking client for compiler work isolated in a worker thread."""

    configuration = _client_configuration(settings)
    if configuration is None:
        raise RuntimeError("Host-tool agent transport is not configured.")
    base_url, token = configuration
    return HostToolSyncClient(base_url=base_url, token=token)


async def capture_host_tool_runtime(settings: Settings) -> HostToolRuntime:
    """Capture one typed bridge result; absence never prevents worker startup."""

    if settings.host_tool_execution_mode == "direct":
        return None
    try:
        HostToolSpool(settings.host_tool_spool_root).recover_stale_jobs(
            stale_after_seconds=DEFAULT_STALE_AFTER_SECONDS
        )
    except (OSError, HostToolSpoolError):
        # Optional execution remains unavailable-safe; never log job IDs or paths.
        logger.warning("Host-tool stale spool recovery failed.")
    configuration = _client_configuration(settings)
    if configuration is None:
        return UnavailableHostToolRuntime("not_configured")
    base_url, token = configuration
    try:
        async with HostToolClient(base_url=base_url, token=token) as client:
            snapshot: HostToolCapabilitySnapshot = (
                await client.capture_capability_snapshot()
            )
    except ValueError:
        return UnavailableHostToolRuntime("not_configured")
    if isinstance(snapshot, UnavailableHostToolSnapshot):
        return UnavailableHostToolRuntime(snapshot.reason)
    return snapshot


__all__ = [
    "HostToolProcessState",
    "HostToolRuntime",
    "UnavailableHostToolRuntime",
    "build_host_tool_client",
    "build_host_tool_sync_client",
    "capture_host_tool_runtime",
]
