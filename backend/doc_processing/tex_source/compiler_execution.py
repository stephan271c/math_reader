"""Typed execution seam for optional TeX processes outside this package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import MappingProxyType
from typing import Literal, Protocol

from .aux_compiler import AuxProcessOutcome


type TexEngine = Literal["pdflatex", "lualatex"]


@dataclass(frozen=True, slots=True)
class TexExecutionQuery:
    """One transport identity and canonical source location for SyncTeX."""

    query_id: str
    source_member: str
    line: int


@dataclass(frozen=True, slots=True)
class TexSynctexExecutionOutcome:
    """A final compiler outcome plus bounded raw SyncTeX query output."""

    process: AuxProcessOutcome
    query_output: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "query_output",
            MappingProxyType(dict(self.query_output)),
        )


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

    def run_synctex(
        self,
        *,
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        queries: Sequence[TexExecutionQuery],
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> TexSynctexExecutionOutcome: ...


__all__ = [
    "TexEngine",
    "TexExecutionBackend",
    "TexExecutionQuery",
    "TexSynctexExecutionOutcome",
]
