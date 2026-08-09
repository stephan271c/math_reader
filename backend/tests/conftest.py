"""Process-wide safety policy for the backend test suite."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from tests.safety import deny_network, install_hermetic_environment
from tests.postgres_support import (  # noqa: F401
    postgres_database,
    postgres_session_factory,
)


# Apply the safety policy before pytest imports application test modules. This
# prevents Settings and provider SDKs from observing credentials from the host
# or the repository .env during test collection.
install_hermetic_environment(os.environ)


_FIRST_PARTY_LOGGER_NAMES = ("app", "doc_processing")


@pytest.fixture(autouse=True)
def _reset_first_party_log_propagation() -> None:
    """Re-enable propagation on first-party loggers before each test.

    configure_logging() (run by app fixtures such as create_app and the FastAPI
    lifespan, some of which are session-scoped) owns handlers on the ``app`` and
    ``doc_processing`` loggers and sets ``propagate = False`` so each emits
    through its own handler. That state leaks across the session and breaks
    caplog for later doc_processing.* tests whose records must reach the root
    handler. Reset propagation here so caplog captures are reliable regardless
    of what earlier fixtures did. Tests that assert on non-propagating behavior
    call configure_logging() inside the test body, after this fixture runs.
    """
    for name in _FIRST_PARTY_LOGGER_NAMES:
        logging.getLogger(name).propagate = True


@pytest.fixture(scope="session", autouse=True)
def _require_cpu_only_test_worker() -> None:
    """Verify every executing pytest worker inherited the CPU-only policy."""
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"


@pytest.fixture(autouse=True)
def _deny_unregistered_network(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deny sockets unless the test explicitly declares its requirement."""

    if any(
        request.node.get_closest_marker(name) is not None
        for name in ("network", "postgres")
    ):
        return
    allow_loopback = request.node.get_closest_marker("loopback") is not None
    deny_network(monkeypatch, allow_loopback=allow_loopback)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assign every backend test to an explicit execution tier."""

    for item in items:
        path = Path(str(item.path)).as_posix()
        requires_postgres = item.get_closest_marker("postgres") is not None
        requires_network = item.get_closest_marker("network") is not None
        if requires_postgres or requires_network:
            # Explicit service ownership wins over every path-based tier.
            pass
        elif "/research_pipeline/" in path:
            item.add_marker(pytest.mark.research)
        elif "/db/" in path and "migration" in path:
            item.add_marker(pytest.mark.migration)
        elif path.endswith("/test_local_dev_contracts.py") or any(
            part in path
            for part in (
                "/tex_aux/test_compiler.py",
                "/doc_processing/integration/",
                "/app/test_support/test_import_isolation.py",
            )
        ):
            item.add_marker(pytest.mark.toolchain)
        elif path.startswith("tests/app/") or "/tests/app/" in path:
            item.add_marker(pytest.mark.sqlite)
        else:
            item.add_marker(pytest.mark.domain)

        excluded_from_fast = any(
            item.get_closest_marker(name) is not None
            for name in (
                "migration",
                "network",
                "postgres",
                "research",
                "slow",
                "toolchain",
            )
        )
        if not excluded_from_fast:
            item.add_marker(pytest.mark.fast)
