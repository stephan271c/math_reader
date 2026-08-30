"""Agent-owned configuration and capability value objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from host_tool_wire import MAX_TOOL_VERSION_LENGTH
from host_tool_wire.mineru_discovery import (
    MAX_MINERU_ATTEMPTS,
    MAX_MINERU_PATH_LENGTH,
    MineruDiscoverySource,
    MineruProbeOutcome,
    MineruTerminalDiagnostic,
    no_attempt_diagnostic_is_valid,
    terminal_diagnostic,
)


class ConfigurationError(RuntimeError):
    """The host agent's process-boot configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ToolCapability:
    executable: str | None
    version: str | None

    def __post_init__(self) -> None:
        if (self.executable is None) != (self.version is None):
            raise ValueError("tool executable and version must agree")
        if self.version is not None and (
            not self.version.strip()
            or len(self.version) > MAX_TOOL_VERSION_LENGTH
            or "\n" in self.version
            or "\r" in self.version
        ):
            raise ValueError("tool version must be one bounded line")

    def response(self) -> dict[str, object]:
        return {
            "available": self.executable is not None,
            "version": self.version,
        }


@dataclass(frozen=True, slots=True)
class MineruCapability:
    configured_path: str | None
    executable: str | None
    version: str | None
    discovery_source: MineruDiscoverySource
    attempts: tuple[tuple[str, MineruProbeOutcome], ...]
    diagnostic: MineruTerminalDiagnostic | None

    def __post_init__(self) -> None:
        available = self.executable is not None
        if available != (self.version is not None):
            raise ValueError("MinerU executable and version must agree")
        if self.configured_path is not None and not (
            0 < len(self.configured_path) <= MAX_MINERU_PATH_LENGTH
        ):
            raise ValueError("configured MinerU path must be bounded and nonblank")
        if self.executable is not None and not (
            0 < len(self.executable) <= MAX_MINERU_PATH_LENGTH
        ):
            raise ValueError("MinerU executable must be bounded and nonblank")
        if self.version is not None and (
            not self.version.strip()
            or len(self.version) > MAX_TOOL_VERSION_LENGTH
            or "\n" in self.version
            or "\r" in self.version
        ):
            raise ValueError("MinerU version must be one bounded line")
        if self.discovery_source == "configured" and self.configured_path is None:
            raise ValueError("configured MinerU discovery requires its input path")
        if self.discovery_source == "path" and self.configured_path is not None:
            raise ValueError("PATH MinerU discovery cannot have a configured path")
        if available != (self.diagnostic is None):
            raise ValueError("MinerU availability and diagnostic must disagree")
        if len(self.attempts) > MAX_MINERU_ATTEMPTS:
            raise ValueError("MinerU attempts exceed the supported layout bound")
        if any(
            not candidate or len(candidate) > MAX_MINERU_PATH_LENGTH
            for candidate, _outcome in self.attempts
        ):
            raise ValueError("MinerU attempts require a bounded candidate path")
        if available:
            if (
                not self.attempts
                or self.attempts[-1] != (self.executable, "available")
                or any(
                    outcome == "available"
                    for _candidate, outcome in self.attempts[:-1]
                )
            ):
                raise ValueError(
                    "available MinerU must identify its successful final attempt"
                )
            return
        if any(outcome == "available" for _candidate, outcome in self.attempts):
            raise ValueError("unavailable MinerU cannot retain a successful attempt")
        if not self.attempts and not no_attempt_diagnostic_is_valid(
            self.discovery_source, self.diagnostic
        ):
            raise ValueError(
                "MinerU terminal diagnostic disagrees with its discovery source"
            )
        if self.attempts and self.diagnostic not in {
            "probe_budget_exhausted",
            terminal_diagnostic(
                [outcome for _candidate, outcome in self.attempts],
                directory_input=len(self.attempts) > 1,
            ),
        }:
            raise ValueError("MinerU terminal diagnostic disagrees with its attempts")

    @property
    def available(self) -> bool:
        return self.executable is not None

    def response(self) -> dict[str, object]:
        return {
            "available": self.available,
            "version": self.version,
            "configured_path": self.configured_path,
            "executable": self.executable,
            "discovery_source": self.discovery_source,
            "attempts": [
                {"candidate": candidate, "diagnostic": diagnostic}
                for candidate, diagnostic in self.attempts
            ],
            "diagnostic": self.diagnostic,
        }


@dataclass(frozen=True, slots=True)
class Configuration:
    bind: str
    port: int
    token: str
    spool_root: Path
    mineru: MineruCapability
    pdflatex: ToolCapability
    lualatex: ToolCapability
    synctex: ToolCapability
