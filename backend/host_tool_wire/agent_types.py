"""Small stdlib-only configuration DTOs for the standalone host agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class ConfigurationError(RuntimeError):
    """The host agent's process-boot configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ToolCapability:
    executable: str | None
    version: str | None

    def response(self) -> dict[str, object]:
        return {"available": self.executable is not None, "version": self.version}


@dataclass(frozen=True, slots=True)
class Configuration:
    bind: str
    port: int
    token: str
    spool_root: Path
    mineru: ToolCapability
    pdflatex: ToolCapability
    lualatex: ToolCapability
    synctex: ToolCapability
