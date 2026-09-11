"""MinerU executable discovery shared by direct and host-agent execution."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import shutil
from typing import Literal, Sequence


MINERU_EXECUTABLE_NAME = "mineru"
MINERU_RELATIVE_LAYOUTS = (
    PurePosixPath(".venv/bin/mineru"),
    PurePosixPath("venv/bin/mineru"),
    PurePosixPath("bin/mineru"),
)
MAX_MINERU_ATTEMPTS = len(MINERU_RELATIVE_LAYOUTS)
MAX_MINERU_PATH_LENGTH = 4096

type MineruDiscoverySource = Literal["configured", "path"]
type MineruProbeOutcome = Literal[
    "available",
    "missing",
    "not_regular_file",
    "not_executable",
    "probe_timed_out",
    "version_output_too_large",
    "launch_error",
    "probe_failed",
    "version_unrecognized",
]
type MineruTerminalDiagnostic = Literal[
    "path_not_found",
    "configured_path_missing",
    "configured_path_unsupported",
    "no_supported_candidate",
    "missing",
    "not_regular_file",
    "not_executable",
    "probe_timed_out",
    "version_output_too_large",
    "launch_error",
    "probe_failed",
    "version_unrecognized",
    "probe_budget_exhausted",
    "no_usable_candidate",
]

_DIAGNOSTIC_REASONS: dict[MineruTerminalDiagnostic, str] = {
    "path_not_found": "MinerU executable was not found on PATH.",
    "configured_path_missing": "Configured MinerU path does not exist.",
    "configured_path_unsupported": (
        "Configured MinerU path is neither a regular file nor a directory."
    ),
    "no_supported_candidate": (
        "Configured MinerU directory has no supported regular executable candidate."
    ),
    "missing": "MinerU executable candidate does not exist.",
    "not_regular_file": "MinerU executable candidate is not a regular file.",
    "not_executable": "MinerU executable candidate is not executable.",
    "probe_timed_out": "MinerU version probe timed out.",
    "version_output_too_large": "MinerU version output exceeded the capture limit.",
    "launch_error": "MinerU executable could not be launched.",
    "probe_failed": "MinerU version probe exited unsuccessfully.",
    "version_unrecognized": "MinerU version output was not recognized.",
    "probe_budget_exhausted": "MinerU boot probe budget was exhausted.",
    "no_usable_candidate": "No supported MinerU candidate is executable.",
}


@dataclass(frozen=True, slots=True)
class MineruCandidatePlan:
    configured_path: str | None
    discovery_source: MineruDiscoverySource
    candidates: tuple[str, ...]
    directory_input: bool
    exact_file_input: bool
    diagnostic: MineruTerminalDiagnostic | None = None


def candidate_plan(
    configured_path: str | None,
    *,
    path_executable: str | None = None,
    configured_exists: bool = False,
    configured_is_file: bool = False,
    configured_is_directory: bool = False,
) -> MineruCandidatePlan:
    """Select bounded candidates from filesystem facts supplied by one owner."""

    if configured_path is None:
        return MineruCandidatePlan(
            configured_path=None,
            discovery_source="path",
            candidates=(() if path_executable is None else (path_executable,)),
            directory_input=False,
            exact_file_input=False,
            diagnostic=("path_not_found" if path_executable is None else None),
        )
    if configured_is_file:
        return MineruCandidatePlan(
            configured_path=configured_path,
            discovery_source="configured",
            candidates=(configured_path,),
            directory_input=False,
            exact_file_input=True,
        )
    if configured_is_directory:
        root = PurePosixPath(configured_path)
        return MineruCandidatePlan(
            configured_path=configured_path,
            discovery_source="configured",
            candidates=tuple(str(root / layout) for layout in MINERU_RELATIVE_LAYOUTS),
            directory_input=True,
            exact_file_input=False,
        )
    return MineruCandidatePlan(
        configured_path=configured_path,
        discovery_source="configured",
        candidates=(),
        directory_input=False,
        exact_file_input=False,
        diagnostic=(
            "configured_path_unsupported"
            if configured_exists
            else "configured_path_missing"
        ),
    )


def classify_candidate(
    *, exists: bool, is_regular_file: bool, is_executable: bool
) -> MineruProbeOutcome | None:
    """Classify filesystem facts without performing filesystem access."""

    if not exists:
        return "missing"
    if not is_regular_file:
        return "not_regular_file"
    if not is_executable:
        return "not_executable"
    return None


def terminal_diagnostic(
    outcomes: Sequence[MineruProbeOutcome], *, directory_input: bool
) -> MineruTerminalDiagnostic:
    """Collapse bounded failed attempts into the public terminal diagnostic."""

    if not outcomes or (
        directory_input
        and all(outcome in {"missing", "not_regular_file"} for outcome in outcomes)
    ):
        return "no_supported_candidate"
    if len(outcomes) == 1:
        outcome = outcomes[0]
        if outcome == "available":
            raise ValueError("successful MinerU attempt has no terminal diagnostic")
        return outcome
    if "available" in outcomes:
        raise ValueError("successful MinerU attempt cannot precede terminal failure")
    return "no_usable_candidate"


def diagnostic_reason(diagnostic: MineruTerminalDiagnostic) -> str:
    return _DIAGNOSTIC_REASONS[diagnostic]


@dataclass(frozen=True, slots=True)
class MineruDiscoveryResult:
    configured_path: str | None
    executable: str | None
    discovery_source: MineruDiscoverySource
    attempts: tuple[tuple[str, MineruProbeOutcome], ...]
    diagnostic: MineruTerminalDiagnostic | None

    def failure_reason(self) -> str:
        if self.diagnostic is None:
            raise ValueError("Successful MinerU discovery has no failure reason")
        reason = diagnostic_reason(self.diagnostic)
        if self.configured_path is not None:
            reason += (
                f" Configured path: {self.configured_path[:MAX_MINERU_PATH_LENGTH]!r}."
            )
        if self.attempts:
            reason += (
                " Candidates: "
                + "; ".join(
                    f"{path[:MAX_MINERU_PATH_LENGTH]!r} ({outcome})"
                    for path, outcome in self.attempts
                )
                + "."
            )
        return reason


def discover_mineru(
    configured_path: str | None, *, search_path: str | None = None
) -> MineruDiscoveryResult:
    """Locate the first executable without launching it or caching availability.

    Execution remains authoritative: a selected command may fail to launch or
    process its input. Never try another candidate after submitting a job.
    """
    if configured_path is None:
        plan = candidate_plan(
            None, path_executable=shutil.which(MINERU_EXECUTABLE_NAME, path=search_path)
        )
    else:
        configured = Path(configured_path)
        plan = candidate_plan(
            configured_path,
            configured_exists=configured.exists(),
            configured_is_file=configured.is_file(),
            configured_is_directory=configured.is_dir(),
        )
    attempts: list[tuple[str, MineruProbeOutcome]] = []
    for spelling in plan.candidates:
        candidate = Path(spelling)
        outcome = classify_candidate(
            exists=candidate.exists(),
            is_regular_file=candidate.is_file(),
            is_executable=os.access(candidate, os.X_OK),
        )
        attempts.append((spelling, outcome or "available"))
        if outcome is None:
            return MineruDiscoveryResult(
                plan.configured_path,
                spelling,
                plan.discovery_source,
                tuple(attempts),
                None,
            )
    return MineruDiscoveryResult(
        plan.configured_path,
        None,
        plan.discovery_source,
        tuple(attempts),
        plan.diagnostic
        or terminal_diagnostic(
            [outcome for _, outcome in attempts], directory_input=plan.directory_input
        ),
    )
