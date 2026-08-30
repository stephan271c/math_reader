"""Agent-owned configuration and capability value objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class ConfigurationError(RuntimeError):
    """The host agent's process-boot configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ToolCapability:
    executable: str | None
    version: str | None
    configured_path: str | None = None
    discovery_source: str | None = None
    attempts: tuple[tuple[str, str], ...] = ()
    diagnostic: str | None = None

    def response(self) -> dict[str, object]:
        response: dict[str, object] = {
            "available": self.executable is not None,
            "version": self.version,
        }
        if self.discovery_source is not None:
            response.update(
                {
                    "configured_path": self.configured_path,
                    "executable": self.executable,
                    "discovery_source": self.discovery_source,
                    "attempts": [
                        {"candidate": candidate, "diagnostic": diagnostic}
                        for candidate, diagnostic in self.attempts
                    ],
                    "diagnostic": self.diagnostic,
                }
            )
        return response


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
