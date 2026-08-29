"""Typed execution seam for optional TeX processes outside this package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Literal, Protocol

from .aux_compiler import AuxProcessOutcome


type TexEngine = Literal["pdflatex", "lualatex"]


@dataclass(frozen=True, slots=True)
class TexExecutionQuery:
    """One transport identity and canonical source location for SyncTeX."""

    query_id: str
    source_member: str
    recorder_spelling: str
    line: int


@dataclass(frozen=True, slots=True)
class TexSynctexArtifact:
    """Opaque retained final-attempt artifacts owned by one execution backend."""

    artifact_id: str
    execution_source_root: str
    backend_state: object


@dataclass(frozen=True, slots=True)
class TexSynctexCompilationOutcome:
    """One final compile attempt and its optional retained artifact identity."""

    process: AuxProcessOutcome
    artifact: TexSynctexArtifact | None = None


class TexExecutionBackend(Protocol):
    """Execute only the two admitted TeX operation shapes."""

    def run_aux(
        self,
        *,
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> AuxProcessOutcome: ...

    def compile_synctex(
        self,
        *,
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> TexSynctexCompilationOutcome: ...

    def query_synctex(
        self,
        *,
        artifact: TexSynctexArtifact,
        queries: Sequence[TexExecutionQuery],
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> Mapping[str, str]: ...

    def release_synctex(self, artifact: TexSynctexArtifact) -> None: ...


__all__ = [
    "TexEngine",
    "TexExecutionBackend",
    "TexExecutionQuery",
    "TexSynctexArtifact",
    "TexSynctexCompilationOutcome",
]
