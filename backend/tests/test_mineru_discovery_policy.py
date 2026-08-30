from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from host_tool_wire import MAX_VERSION_OUTPUT_BYTES
from host_tool_wire.mineru_discovery import (
    MINERU_RELATIVE_LAYOUTS,
    candidate_plan,
    classify_candidate,
    classify_probe_result,
    terminal_diagnostic,
    version_from_output,
)


def test_supported_directory_layouts_have_one_deterministic_authority() -> None:
    assert MINERU_RELATIVE_LAYOUTS == (
        PurePosixPath(".venv/bin/mineru"),
        PurePosixPath("venv/bin/mineru"),
        PurePosixPath("bin/mineru"),
    )


@pytest.mark.parametrize(
    (
        "configured_path",
        "facts",
        "expected_source",
        "expected_candidates",
        "directory_input",
        "exact_file_input",
        "diagnostic",
    ),
    [
        (None, {"path_executable": None}, "path", (), False, False, "path_not_found"),
        (
            None,
            {"path_executable": "/usr/bin/mineru"},
            "path",
            ("/usr/bin/mineru",),
            False,
            False,
            None,
        ),
        (
            "/opt/mineru",
            {"configured_exists": True, "configured_is_file": True},
            "configured",
            ("/opt/mineru",),
            False,
            True,
            None,
        ),
        (
            "/opt/project",
            {"configured_exists": True, "configured_is_directory": True},
            "configured",
            (
                "/opt/project/.venv/bin/mineru",
                "/opt/project/venv/bin/mineru",
                "/opt/project/bin/mineru",
            ),
            True,
            False,
            None,
        ),
        (
            "/opt/project/.venv",
            {"configured_exists": True, "configured_is_directory": True},
            "configured",
            (
                "/opt/project/.venv/.venv/bin/mineru",
                "/opt/project/.venv/venv/bin/mineru",
                "/opt/project/.venv/bin/mineru",
            ),
            True,
            False,
            None,
        ),
        (
            "/opt/missing",
            {"configured_exists": False},
            "configured",
            (),
            False,
            False,
            "configured_path_missing",
        ),
        (
            "/opt/mineru.fifo",
            {"configured_exists": True},
            "configured",
            (),
            False,
            False,
            "configured_path_unsupported",
        ),
    ],
)
def test_candidate_plan_covers_exact_directory_venv_and_path_modes(
    configured_path: str | None,
    facts: dict[str, object],
    expected_source: str,
    expected_candidates: tuple[str, ...],
    directory_input: bool,
    exact_file_input: bool,
    diagnostic: str | None,
) -> None:
    plan = candidate_plan(configured_path, **facts)

    assert plan.discovery_source == expected_source
    assert plan.candidates == expected_candidates
    assert plan.directory_input is directory_input
    assert plan.exact_file_input is exact_file_input
    assert plan.diagnostic == diagnostic


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (
            {"exists": False, "is_regular_file": False, "is_executable": False},
            "missing",
        ),
        (
            {"exists": True, "is_regular_file": False, "is_executable": False},
            "not_regular_file",
        ),
        (
            {"exists": True, "is_regular_file": True, "is_executable": False},
            "not_executable",
        ),
        ({"exists": True, "is_regular_file": True, "is_executable": True}, None),
    ],
)
def test_candidate_fact_classification_is_shared(
    facts: dict[str, bool], expected: str | None
) -> None:
    assert classify_candidate(**facts) == expected


@pytest.mark.parametrize(
    ("facts", "expected_outcome", "expected_version"),
    [
        (
            {"returncode": None, "output": b"", "timed_out": True},
            "probe_timed_out",
            None,
        ),
        (
            {"returncode": 0, "output": b"MinerU 1.2.3", "output_limited": True},
            "version_output_too_large",
            None,
        ),
        ({"returncode": None, "output": b""}, "launch_error", None),
        ({"returncode": 9, "output": b"MinerU 1.2.3"}, "probe_failed", None),
        (
            {"returncode": 0, "output": b"development build"},
            "version_unrecognized",
            None,
        ),
        ({"returncode": 0, "output": b"MinerU v3.4.2"}, "available", "3.4.2"),
    ],
)
def test_probe_result_classification_is_shared(
    facts: dict[str, object], expected_outcome: str, expected_version: str | None
) -> None:
    assert classify_probe_result(**facts) == (expected_outcome, expected_version)


def test_version_parser_rejects_oversized_output_instead_of_parsing_its_tail() -> None:
    oversized = b"x" * MAX_VERSION_OUTPUT_BYTES + b"\nMinerU 9.8.7"

    assert version_from_output(oversized) is None
    assert classify_probe_result(returncode=0, output=oversized) == (
        "version_output_too_large",
        None,
    )


@pytest.mark.parametrize(
    ("outcomes", "directory_input", "expected"),
    [
        ([], True, "no_supported_candidate"),
        (["missing", "not_regular_file", "missing"], True, "no_supported_candidate"),
        (["not_executable"], False, "not_executable"),
        (["probe_timed_out"], False, "probe_timed_out"),
        (
            ["probe_failed", "version_unrecognized", "missing"],
            True,
            "no_usable_candidate",
        ),
    ],
)
def test_terminal_attempt_classification_is_shared(
    outcomes: list[str], directory_input: bool, expected: str
) -> None:
    assert terminal_diagnostic(outcomes, directory_input=directory_input) == expected
