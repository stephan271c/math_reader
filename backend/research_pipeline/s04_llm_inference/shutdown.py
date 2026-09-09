"""Cooperative shutdown flag shared by the LLM inference CLI runners.

The runners stop scheduling new API work after the first signal but let
already-started requests finish so they can either persist complete artifacts or
skip incomplete writes. A second signal exits immediately.
"""

from __future__ import annotations

import logging
import signal
import sys

logger = logging.getLogger(__name__)

_shutdown_requested = False


def reset_shutdown_requested() -> None:
    """Clear stale shutdown state before a new CLI invocation installs handlers."""
    global _shutdown_requested
    _shutdown_requested = False


def is_shutdown_requested() -> bool:
    """Return whether runners should stop scheduling additional LLM jobs."""
    return _shutdown_requested


def setup_signal_handlers(active_logger: logging.Logger | None = None) -> None:
    """Install signal handlers that wait for in-flight requests to complete."""
    log = active_logger or logger

    def signal_handler(signum, frame):  # noqa: ARG001
        global _shutdown_requested
        if _shutdown_requested:
            log.warning("Force quit! (press Ctrl+C again for immediate exit)")
            sys.exit(1)
        log.info("\nShutdown requested. Waiting for in-flight requests to complete...")
        log.info("(Press Ctrl+C again to force quit)")
        _shutdown_requested = True

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


__all__ = [
    "is_shutdown_requested",
    "reset_shutdown_requested",
    "setup_signal_handlers",
]
