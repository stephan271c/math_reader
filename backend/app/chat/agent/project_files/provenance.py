"""Per-tool provenance handoff without shared mutable backend state or rereads."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.projects.artifact_citations import ArtifactCitationProvenance


_captured_artifacts: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "project_file_artifacts", default=None
)
_write_provenance: ContextVar["ArtifactCitationProvenance | None"] = ContextVar(
    "artifact_write_provenance", default=None
)


@contextmanager
def capture_file_artifacts() -> Iterator[list[dict[str, Any]]]:
    artifacts: list[dict[str, Any]] = []
    ancestor = _captured_artifacts.get()
    token = _captured_artifacts.set(artifacts)
    try:
        yield artifacts
    finally:
        _captured_artifacts.reset(token)
        if ancestor is not None:
            ancestor.extend(
                artifact
                for artifact in artifacts
                if artifact.get("kind") in {"saved_artifact", "saved_artifacts"}
            )


def record_file_artifact(artifact: dict[str, Any]) -> None:
    capture = _captured_artifacts.get()
    if capture is not None:
        capture.append(artifact)


@contextmanager
def artifact_write_provenance(
    provenance: "ArtifactCitationProvenance",
) -> Iterator[None]:
    token = _write_provenance.set(provenance)
    try:
        yield
    finally:
        _write_provenance.reset(token)


def current_artifact_write_provenance() -> "ArtifactCitationProvenance | None":
    return _write_provenance.get()
