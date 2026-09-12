"""Per-tool provenance handoff without shared mutable backend state or rereads."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any


_captured_artifacts: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "project_file_artifacts", default=None
)


@contextmanager
def capture_file_artifacts() -> Iterator[list[dict[str, Any]]]:
    artifacts: list[dict[str, Any]] = []
    token = _captured_artifacts.set(artifacts)
    try:
        yield artifacts
    finally:
        _captured_artifacts.reset(token)


def record_file_artifact(artifact: dict[str, Any]) -> None:
    capture = _captured_artifacts.get()
    if capture is not None:
        capture.append(artifact)
