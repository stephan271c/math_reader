from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import textwrap

import pytest

from app.core.config import Settings
import app.ingestion.ocr_providers.mineru_runtime as runtime_module
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruExecutableResolver,
    MineruExecutionContext,
    MineruRawRunner,
    MineruRuntimeTimeoutError,
    UnavailableMineruRuntime,
)
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.mineru import MineruProvider
from app.ingestion.ocr_providers.mineru_runtime import MineruProcessState
from app.settings.application_preferences import MineruOcrPreference
from app.settings.application_preferences import (
    get_process_boot_ocr_preference,
    OCR_BOOT_PREFERENCE_ENV,
    serialize_ocr_boot_preference,
)
from tests.app.factories import default_ocr_source_pdf


pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process contract")


def _install_fake_mineru(
    tmp_path: Path,
    *,
    behavior: str = "success",
    relative_path: str | None = None,
    probe_behavior: str = "success",
) -> Path:
    """Install an executable fake that implements MinerU's observable CLI contract."""

    executable = (
        tmp_path / relative_path
        if relative_path is not None
        else tmp_path / f"mineru-{behavior}"
    )
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import argparse
            import json
            from pathlib import Path
            import subprocess
            import sys
            import time

            if sys.argv[1:] == ["--version"]:
                if {probe_behavior!r} == "hang":
                    time.sleep(60)
                if {probe_behavior!r} == "nonzero":
                    print("bounded probe failure")
                    raise SystemExit(9)
                if {probe_behavior!r} == "malformed":
                    print("MinerU development build")
                    raise SystemExit(0)
                print("mineru 3.4.2")
                raise SystemExit(0)

            parser = argparse.ArgumentParser()
            parser.add_argument("-p", required=True)
            parser.add_argument("-o", required=True)
            parser.add_argument("-m", required=True)
            parser.add_argument("-b", required=True)
            parser.add_argument("--effort", required=True)
            args = parser.parse_args()
            Path(__file__).with_suffix(".invocation.json").write_text(
                json.dumps({{
                    "pdf": Path(args.p).read_bytes().decode("ascii"),
                    "method": args.m,
                    "backend": args.b,
                    "effort": args.effort,
                }}),
                encoding="utf-8",
            )

            if {behavior!r} == "hang":
                child = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(60)"]
                )
                Path(__file__).with_suffix(".pids").write_text(
                    f"{{os.getpid() if False else __import__('os').getpid()}} {{child.pid}}",
                    encoding="utf-8",
                )
                time.sleep(60)

            artifact_root = Path(args.o) / Path(args.p).stem / "hybrid_auto"
            artifact_root.mkdir(parents=True)
            (artifact_root / "source.md").write_text(
                "# Executable fake\\n\\nCanonical output.", encoding="utf-8"
            )
            (artifact_root / "source_content_list_v2.json").write_text(
                json.dumps([[{{
                    "type": "paragraph",
                    "content": {{
                        "paragraph_content": [{{
                            "type": "text",
                            "content": "Canonical output."
                        }}]
                    }},
                    "bbox": [10, 20, 300, 60],
                }}]]),
                encoding="utf-8",
            )
            """
        ),
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_project_root_resolves_dot_venv_executable_and_preserves_spaces(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "MinerU Project With Spaces"
    executable = _install_fake_mineru(
        project_root,
        relative_path=".venv/bin/mineru",
    )

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(project_root))
    )

    assert readiness == AvailableMineruRuntime(
        configured_path=str(project_root),
        executable=str(executable),
        version="3.4.2",
        discovery_source="configured",
    )


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_virtual_environment_root_resolves_bin_executable(
    tmp_path: Path,
) -> None:
    environment_root = tmp_path / "mineru-environment"
    executable = _install_fake_mineru(
        environment_root,
        relative_path="bin/mineru",
    )

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(environment_root))
    )

    assert isinstance(readiness, AvailableMineruRuntime)
    assert readiness.configured_path == str(environment_root)
    assert readiness.executable == str(executable)
    assert readiness.candidate_diagnostics == (
        runtime_module.MineruCandidateDiagnostic(
            str(environment_root / ".venv/bin/mineru"), "missing"
        ),
        runtime_module.MineruCandidateDiagnostic(
            str(environment_root / "venv/bin/mineru"), "missing"
        ),
    )


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_project_layout_precedence_is_deterministic(tmp_path: Path) -> None:
    project_root = tmp_path / "mineru-project"
    preferred = _install_fake_mineru(
        project_root,
        relative_path=".venv/bin/mineru",
    )
    _install_fake_mineru(project_root, relative_path="venv/bin/mineru")
    _install_fake_mineru(project_root, relative_path="bin/mineru")

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(project_root))
    )

    assert isinstance(readiness, AvailableMineruRuntime)
    assert readiness.executable == str(preferred)
    assert readiness.candidate_diagnostics == ()


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_higher_precedence_probe_rejection_is_retained_on_success(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "mineru-project"
    rejected = _install_fake_mineru(
        project_root,
        relative_path=".venv/bin/mineru",
        probe_behavior="nonzero",
    )
    resolved = _install_fake_mineru(
        project_root,
        relative_path="venv/bin/mineru",
    )

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(project_root))
    )

    assert isinstance(readiness, AvailableMineruRuntime)
    assert readiness.executable == str(resolved)
    assert readiness.candidate_diagnostics == (
        runtime_module.MineruCandidateDiagnostic(
            str(rejected), "probe_nonzero", returncode=9
        ),
    )


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_exact_executable_does_not_derive_candidate_paths(tmp_path: Path) -> None:
    executable = _install_fake_mineru(tmp_path)

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(executable))
    )

    assert readiness == AvailableMineruRuntime(
        configured_path=str(executable),
        executable=str(executable),
        version="3.4.2",
        discovery_source="configured",
    )


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_directory_without_supported_candidate_has_bounded_diagnostics(
    tmp_path: Path,
) -> None:
    installation = tmp_path / "empty-installation"
    installation.mkdir()

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(installation))
    )

    assert isinstance(readiness, UnavailableMineruRuntime)
    assert readiness.failure == "no_supported_candidate"
    assert readiness.configured_path == str(installation)
    assert readiness.candidate_diagnostics == tuple(
        runtime_module.MineruCandidateDiagnostic(
            str(installation / relative), "missing"
        )
        for relative in (
            ".venv/bin/mineru",
            "venv/bin/mineru",
            "bin/mineru",
        )
    )
    assert "Candidates:" in readiness.reason


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_non_executable_supported_candidate_is_distinct(tmp_path: Path) -> None:
    installation = tmp_path / "installation"
    executable = _install_fake_mineru(
        installation,
        relative_path=".venv/bin/mineru",
    )
    executable.chmod(0o644)

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(installation))
    )

    assert isinstance(readiness, UnavailableMineruRuntime)
    assert readiness.failure == "candidate_not_executable"
    assert readiness.candidate_diagnostics[0] == (
        runtime_module.MineruCandidateDiagnostic(str(executable), "not_executable")
    )


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_missing_configured_path_is_distinct(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(missing))
    )

    assert isinstance(readiness, UnavailableMineruRuntime)
    assert readiness.failure == "configured_path_missing"
    assert readiness.configured_path == str(missing)
    assert readiness.candidate_diagnostics == ()
    assert repr(str(missing)) in readiness.reason


@pytest.mark.parametrize(
    ("probe_behavior", "expected_failure"),
    [
        pytest.param("hang", "probe_timeout", id="timeout"),
        pytest.param("nonzero", "probe_nonzero", id="nonzero"),
        pytest.param("malformed", "probe_malformed_output", id="malformed-output"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_probe_failures_have_distinct_typed_diagnostics(
    tmp_path: Path,
    probe_behavior: str,
    expected_failure: str,
) -> None:
    executable = _install_fake_mineru(tmp_path, probe_behavior=probe_behavior)

    readiness = await MineruExecutableResolver(version_timeout_seconds=0.1).resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(executable))
    )

    assert isinstance(readiness, UnavailableMineruRuntime)
    assert readiness.failure == expected_failure
    assert readiness.candidate_diagnostics[0].failure == expected_failure
    assert readiness.attempted_executables == (str(executable),)


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_os_launch_failure_after_preflight_is_distinct(tmp_path: Path) -> None:
    executable = tmp_path / "mineru"
    executable.write_text("#!/definitely/missing/interpreter\n", encoding="utf-8")
    executable.chmod(0o755)

    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(executable))
    )

    assert isinstance(readiness, UnavailableMineruRuntime)
    assert readiness.failure == "launch_error"
    assert readiness.candidate_diagnostics == (
        runtime_module.MineruCandidateDiagnostic(str(executable), "launch_error"),
    )


def _runner(executable: Path, *, timeout_seconds: int = 10) -> MineruRawRunner:
    return MineruRawRunner(
        MineruExecutionContext(
            runtime=AvailableMineruRuntime(
                executable=str(executable),
                version="3.4.2",
                discovery_source="configured",
            )
        ),
        settings=Settings(
            _env_file=None,
            ocr_task_soft_time_limit_seconds=timeout_seconds,
            ocr_task_time_limit_seconds=timeout_seconds + 2,
        ),
    )


async def _wait_for_path(path: Path) -> None:
    for _ in range(200):
        if path.exists():
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"Timed out waiting for fake MinerU marker: {path}")


async def _assert_process_not_running(pid: int) -> None:
    for _ in range(200):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            return
        if state == "Z":
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"MinerU process {pid} remained live after runner settlement")


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_executable_fake_contract_probes_invokes_and_reads_output_tree(
    tmp_path: Path,
) -> None:
    executable = _install_fake_mineru(tmp_path)
    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_path=str(executable))
    )

    assert isinstance(readiness, AvailableMineruRuntime)
    assert readiness.version == "3.4.2"
    output = await _runner(executable).run_pdf(b"%PDF executable contract")

    invocation = json.loads(
        executable.with_suffix(".invocation.json").read_text(encoding="utf-8")
    )
    assert invocation == {
        "pdf": "%PDF executable contract",
        "method": "auto",
        "backend": "hybrid-engine",
        "effort": "medium",
    }
    assert output.markdown == "# Executable fake\n\nCanonical output."
    assert output.content_list == [
        [
            {
                "type": "paragraph",
                "content": {
                    "paragraph_content": [
                        {"type": "text", "content": "Canonical output."}
                    ]
                },
                "bbox": [10, 20, 300, 60],
            }
        ]
    ]


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_executable_fake_runs_through_public_composition_to_canonical_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = _install_fake_mineru(tmp_path)
    preference = MineruOcrPreference(
        provider="mineru",
        mineru_path=str(executable),
    )
    readiness = await MineruExecutableResolver().resolve(preference)
    assert isinstance(readiness, AvailableMineruRuntime)
    process_state = MineruProcessState()
    process_state.capture(readiness)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()
    try:
        provider = build_boot_ocr_provider(
            Settings(_env_file=None),
            mineru_process_state=process_state,
        )
        assert isinstance(provider, MineruProvider)
        result = await provider.parse_pdf(b"%PDF executable contract")
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert result.content.markdown == "# Executable fake\n\nCanonical output."
    assert result.content.copy_blocks() == [
        [
            {
                "index": 0,
                "label": "text",
                "native_label": "paragraph",
                "content": "Canonical output.",
                "bbox_2d": [10.0, 20.0, 300.0, 60.0],
                "polygon": [
                    [10.0, 20.0],
                    [300.0, 20.0],
                    [300.0, 60.0],
                    [10.0, 60.0],
                ],
            }
        ]
    ]


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_timeout_terminates_and_reaps_the_fake_cli_process_group(
    tmp_path: Path,
) -> None:
    executable = _install_fake_mineru(tmp_path, behavior="hang")

    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded 1 seconds"):
        await _runner(executable, timeout_seconds=1).run_pdf(b"%PDF timeout")

    parent_pid, child_pid = map(
        int, executable.with_suffix(".pids").read_text(encoding="utf-8").split()
    )
    await _assert_process_not_running(parent_pid)
    await _assert_process_not_running(child_pid)


@pytest.mark.asyncio
@pytest.mark.toolchain
async def test_cancellation_settles_the_fake_cli_process_group_before_reraising(
    tmp_path: Path,
) -> None:
    executable = _install_fake_mineru(tmp_path, behavior="hang")
    task = asyncio.create_task(
        _runner(executable, timeout_seconds=10).run_pdf(b"%PDF cancellation")
    )
    await _wait_for_path(executable.with_suffix(".pids"))

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    parent_pid, child_pid = map(
        int, executable.with_suffix(".pids").read_text(encoding="utf-8").split()
    )
    await _assert_process_not_running(parent_pid)
    await _assert_process_not_running(child_pid)


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("MATH_READER_LIVE_MINERU_EXECUTABLE"),
    reason=(
        "set MATH_READER_LIVE_MINERU_EXECUTABLE to opt into the live MinerU "
        "provider compatibility contract"
    ),
)
@pytest.mark.asyncio
async def test_opt_in_live_mineru_provider_emits_reviewed_v2_boundary_shape() -> None:
    executable = Path(os.environ["MATH_READER_LIVE_MINERU_EXECUTABLE"])
    preference = MineruOcrPreference(
        provider="mineru",
        mineru_path=str(executable),
    )
    readiness = await MineruExecutableResolver().resolve(preference)
    assert isinstance(readiness, AvailableMineruRuntime)

    result = await MineruProvider(_runner(executable)).parse_pdf(
        default_ocr_source_pdf()
    )

    assert readiness.version is not None
    assert result.content.markdown.strip()
    pages = result.content.copy_blocks()
    assert isinstance(pages, list)
    assert pages
    assert all(isinstance(page, list) for page in pages)
    assert all(
        set(block) >= {"index", "label", "native_label", "content", "bbox_2d"}
        for page in pages
        for block in page
    )
