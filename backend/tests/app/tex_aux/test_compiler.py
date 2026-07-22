from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

import pytest

from doc_processing.tex_source import (
    AuxCompilationLimits,
    AuxOutputError,
    AuxProcessOutcome,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    compile_aux,
)
from doc_processing.tex_source.aux_compiler import _default_runner, _parse_aux_files
import doc_processing.tex_source.aux_compiler as aux_compiler_module


class FakeRunner:
    def __init__(
        self,
        outcomes: Sequence[AuxProcessOutcome],
        aux_by_call: Mapping[int, bytes] | None = None,
    ) -> None:
        self.outcomes = list(outcomes)
        self.aux_by_call = dict(aux_by_call or {})
        self.calls: list[dict[str, object]] = []
        self.workspaces: list[Path] = []
        self.source_files: list[tuple[str, ...]] = []

    def __call__(
        self,
        *,
        args: Sequence[str],
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
        termination_grace_seconds: float,
        max_output_bytes: int,
        cancellation_event: Event | None,
    ) -> AuxProcessOutcome:
        call_index = len(self.calls)
        self.calls.append(
            {
                "args": tuple(args),
                "cwd": cwd,
                "environment": dict(environment),
                "timeout_seconds": timeout_seconds,
                "termination_grace_seconds": termination_grace_seconds,
                "max_output_bytes": max_output_bytes,
                "cancellation_event": cancellation_event,
            }
        )
        workspace = Path(environment["HOME"])
        self.workspaces.append(workspace)
        source_workspace = workspace / "source"
        self.source_files.append(
            tuple(
                sorted(
                    path.relative_to(source_workspace).as_posix()
                    for path in source_workspace.rglob("*")
                    if path.is_file()
                )
            )
        )
        payload = self.aux_by_call.get(call_index)
        if payload is not None:
            (cwd / "main.aux").write_bytes(payload)
        return self.outcomes.pop(0)


def _source_tree(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "main.tex").write_text(
        r"\documentclass{article}\input{included}\begin{document}x\end{document}",
        encoding="utf-8",
    )
    (source / "included.tex").write_text("included", encoding="utf-8")
    (source / "alternative.tex").write_text(
        r"\documentclass{article}\begin{document}alternative\end{document}",
        encoding="utf-8",
    )
    (source / "local.sty").write_text("style", encoding="utf-8")
    (source / "figure.png").write_bytes(b"figure")
    return source


def test_selected_root_and_configured_engine_share_one_workspace_for_two_passes(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(return_code=0, timed_out=False),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {
            0: rb"\newlabel{first}{{1}{1}}",
            1: (
                b"\\relax\n"
                b"\\providecommand\\hyper@newdestlabel[2]{}\n"
                b"\\providecommand\\HyperFirstAtBeginDocument{\\AtBeginDocument}\n"
                b"\\HyperFirstAtBeginDocument{\\ifx\\hyper@anchor\\@undefined\n"
                b"\\global\\let\\oldnewlabel\\newlabel\n"
                b"\\gdef\\newlabel#1#2{\\newlabelxx{#1}#2}\n"
                b"\\gdef\\newlabelxx#1#2#3#4#5#6{\\oldnewlabel{#1}{{#2}{#3}}}\n"
                b"\\fi}\n"
                rb"\newlabel{Main:Result}{{A.1}{2}{A title with {nested {braces}}}"
                b"{theorem.1}{}}\n"
                rb"\newlabel@cref{Main:Result}{{[theorem][1][]A.1}{[1][2][]2}}"
                b"\n"
                rb"\bibcite{Smith24}{{7}{2024}{{Smith and {Jones}}}"
                rb"{{A note with {nested text}}}}"
            ),
        },
    )
    source = _source_tree(tmp_path)

    result = compile_aux(
        source,
        "main.tex",
        engine="xelatex",
        timeout_seconds=5,
        runner=runner,
    )

    assert result.status == "available"
    assert result.label_to_display_number == {"main:result": "A.1"}
    assert result.bibliography_key_to_marker == {"Smith24": "7"}
    assert result.metadata == {
        "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
        "runner_policy_version": "trusted-arxiv-local-v3",
        "aux_parser_version": "aux-parser-v3",
        "engine": "xelatex",
        "selected_root": "main.tex",
        "pass_count": 2,
        "return_codes": [0, 0],
        "duration_ms": result.metadata["duration_ms"],
    }
    assert len(runner.calls) == 2
    assert {call["args"][0] for call in runner.calls} == {"xelatex"}
    assert {call["args"][-1] for call in runner.calls} == {"main.tex"}
    assert len({call["cwd"] for call in runner.calls}) == 1
    assert all("alternative.tex" in files for files in runner.source_files)
    environment = runner.calls[0]["environment"]
    assert set(environment) == {
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "TZ",
        "SOURCE_DATE_EPOCH",
        "openin_any",
        "openout_any",
    }
    assert "API_KEY" not in environment
    assert all(not workspace.exists() for workspace in runner.workspaces)
    assert "cache_key" not in result.metadata
    assert "attempts" not in result.metadata


def test_nonzero_first_pass_uses_partial_mappings_without_fallback(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=1, timed_out=False, diagnostic="partial")],
        {0: rb"\newlabel{result}{{2.4}{3}}"},
    )

    result = compile_aux(
        _source_tree(tmp_path),
        "main.tex",
        engine="pdflatex",
        timeout_seconds=5,
        runner=runner,
    )

    assert result.status == "available"
    assert result.had_errors is True
    assert result.label_to_display_number == {"result": "2.4"}
    assert len(runner.calls) == 1


def test_failed_selected_root_does_not_try_another_root_or_engine(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=1, timed_out=False, diagnostic="bad root")]
    )

    result = compile_aux(
        _source_tree(tmp_path),
        "main.tex",
        engine="pdflatex",
        timeout_seconds=5,
        runner=runner,
    )

    assert result.status == "failed"
    assert [(call["args"][0], call["args"][-1]) for call in runner.calls] == [
        ("pdflatex", "main.tex")
    ]


@pytest.mark.parametrize(
    ("outcome", "status", "code"),
    [
        (
            AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                runtime_unavailable=True,
            ),
            "unavailable",
            "aux_compiler_unavailable",
        ),
        (
            AuxProcessOutcome(return_code=None, timed_out=False),
            "failed",
            "aux_compilation_failed",
        ),
        (
            AuxProcessOutcome(return_code=None, timed_out=True),
            "timed_out",
            "aux_compilation_timed_out",
        ),
    ],
)
def test_runtime_launch_and_timeout_statuses(
    tmp_path: Path,
    outcome: AuxProcessOutcome,
    status: str,
    code: str,
) -> None:
    result = compile_aux(
        _source_tree(tmp_path),
        "main.tex",
        engine="pdflatex",
        timeout_seconds=5,
        runner=FakeRunner([outcome]),
    )

    assert result.status == status
    assert result.diagnostics[0].code == code


def test_two_passes_share_one_overall_timeout(tmp_path: Path) -> None:
    class SleepingRunner(FakeRunner):
        def __call__(self, **kwargs) -> AuxProcessOutcome:
            outcome = super().__call__(**kwargs)
            time.sleep(0.01)
            return outcome

    runner = SleepingRunner(
        [
            AuxProcessOutcome(return_code=0, timed_out=False),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {1: rb"\newlabel{x}{{1}{1}}"},
    )

    result = compile_aux(
        _source_tree(tmp_path),
        "main.tex",
        engine="pdflatex",
        timeout_seconds=1,
        runner=runner,
    )

    assert result.status == "available"
    first_timeout = float(runner.calls[0]["timeout_seconds"])
    second_timeout = float(runner.calls[1]["timeout_seconds"])
    assert 0 < second_timeout < first_timeout <= 1


def test_malformed_aux_fails_closed(tmp_path: Path) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(return_code=0, timed_out=False),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {1: rb"\newlabel{broken}{{1}"},
    )

    result = compile_aux(
        _source_tree(tmp_path),
        "main.tex",
        engine="pdflatex",
        timeout_seconds=5,
        runner=runner,
    )

    assert result.status == "failed"
    assert result.diagnostics[0].code == "aux_output_invalid"


def test_stale_aux_is_not_copied_into_clean_workspace(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    (source / "main.aux").write_bytes(rb"\newlabel{stale}{{9.9}{1}}")
    runner = FakeRunner([AuxProcessOutcome(return_code=1, timed_out=False)])

    result = compile_aux(
        source,
        "main.tex",
        engine="pdflatex",
        timeout_seconds=5,
        runner=runner,
    )

    assert result.status == "failed"
    assert "main.aux" not in runner.source_files[0]


def test_invalid_or_symlinked_source_never_reaches_runner(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    (source / "unsafe").symlink_to(source / "included.tex")
    runner = FakeRunner([])

    result = compile_aux(
        source,
        "../main.tex",
        engine="pdflatex",
        timeout_seconds=5,
        runner=runner,
    )

    assert result.status == "failed"
    assert result.diagnostics[0].code == "aux_input_invalid"
    assert runner.calls == []


def test_aux_parser_limits_are_cumulative_and_fail_closed(tmp_path: Path) -> None:
    file_workspace = tmp_path / "files"
    file_workspace.mkdir()
    (file_workspace / "a.aux").write_bytes(b"")
    (file_workspace / "b.aux").write_bytes(b"")
    with pytest.raises(AuxOutputError, match="file-count"):
        _parse_aux_files(file_workspace, AuxCompilationLimits(max_aux_files=1))

    per_file_workspace = tmp_path / "per-file"
    per_file_workspace.mkdir()
    (per_file_workspace / "a.aux").write_bytes(b"1234")
    with pytest.raises(AuxOutputError, match="per-file"):
        _parse_aux_files(
            per_file_workspace,
            AuxCompilationLimits(max_aux_file_bytes=3),
        )

    total_workspace = tmp_path / "total"
    total_workspace.mkdir()
    (total_workspace / "a.aux").write_bytes(b"12")
    (total_workspace / "b.aux").write_bytes(b"34")
    with pytest.raises(AuxOutputError, match="total-byte"):
        _parse_aux_files(
            total_workspace,
            AuxCompilationLimits(max_aux_total_bytes=3),
        )

    mapping_workspace = tmp_path / "mappings"
    mapping_workspace.mkdir()
    (mapping_workspace / "a.aux").write_bytes(
        b"\\newlabel{a}{{1}{1}}\n\\bibcite{b}{2}\n"
    )
    with pytest.raises(AuxOutputError, match="mapping-count"):
        _parse_aux_files(
            mapping_workspace,
            AuxCompilationLimits(max_recovered_mappings=1),
        )

    depth_workspace = tmp_path / "depth"
    deep = depth_workspace / "a" / "b"
    deep.mkdir(parents=True)
    (deep / "a.aux").write_bytes(b"")
    with pytest.raises(AuxOutputError, match="path-depth"):
        _parse_aux_files(
            depth_workspace,
            AuxCompilationLimits(max_aux_path_depth=1),
        )

    unrelated_workspace = tmp_path / "unrelated-depth"
    unrelated_deep = unrelated_workspace / "a" / "b" / "c"
    unrelated_deep.mkdir(parents=True)
    (unrelated_deep / "notes.txt").write_text("not compiler output")
    (unrelated_workspace / "main.aux").write_bytes(rb"\newlabel{x}{{1}{1}}")
    assert _parse_aux_files(
        unrelated_workspace,
        AuxCompilationLimits(max_aux_path_depth=1),
    ) == ({"x": "1"}, {})


def test_overall_deadline_includes_aux_parsing(tmp_path: Path, monkeypatch) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(return_code=0, timed_out=False),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {1: rb"\newlabel{x}{{1}{1}}"},
    )
    original_parser = aux_compiler_module._parse_aux_files

    def slow_parser(workspace: Path, limits: AuxCompilationLimits):
        result = original_parser(workspace, limits)
        time.sleep(0.06)
        return result

    monkeypatch.setattr(aux_compiler_module, "_parse_aux_files", slow_parser)

    result = compile_aux(
        _source_tree(tmp_path),
        "main.tex",
        engine="pdflatex",
        timeout_seconds=0.04,
        runner=runner,
    )

    assert result.status == "timed_out"
    assert result.diagnostics[0].code == "aux_compilation_timed_out"


def test_default_runner_bounds_output_from_fast_exiting_process(tmp_path: Path) -> None:
    outcome = _default_runner(
        args=(
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('x' * 200000)",
        ),
        cwd=tmp_path,
        environment=dict(os.environ),
        timeout_seconds=2,
        termination_grace_seconds=0.05,
        max_output_bytes=1024,
        cancellation_event=None,
    )

    assert outcome.resource_limit == "diagnostic_output_bytes"
    assert outcome.diagnostic.endswith("[output truncated]")
    assert len(outcome.diagnostic) < 1100


def test_default_runner_cleans_up_when_post_spawn_setup_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    real_popen = aux_compiler_module.subprocess.Popen
    spawned = []

    def tracking_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        spawned.append(process)
        return process

    def fail_set_blocking(_fd: int, _blocking: bool) -> None:
        raise RuntimeError("simulated post-spawn setup failure")

    monkeypatch.setattr(aux_compiler_module.subprocess, "Popen", tracking_popen)
    monkeypatch.setattr(aux_compiler_module.os, "set_blocking", fail_set_blocking)

    with pytest.raises(RuntimeError, match="post-spawn setup failure"):
        _default_runner(
            args=(sys.executable, "-c", "import time; time.sleep(60)"),
            cwd=tmp_path,
            environment=dict(os.environ),
            timeout_seconds=1,
            termination_grace_seconds=0.05,
            max_output_bytes=4096,
            cancellation_event=None,
        )

    assert len(spawned) == 1
    assert spawned[0].poll() is not None
    assert spawned[0].stdout is not None
    assert spawned[0].stdout.closed


def test_default_runner_times_out_and_cleans_process_group(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "child.pid"
    script = (
        "import pathlib,signal,subprocess,sys,time;"
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)']);"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid));"
        "time.sleep(60)"
    )

    outcome = _default_runner(
        args=(sys.executable, "-c", script, str(child_pid_path)),
        cwd=tmp_path,
        environment=dict(os.environ),
        timeout_seconds=0.2,
        termination_grace_seconds=0.05,
        max_output_bytes=4096,
        cancellation_event=None,
    )

    assert outcome.timed_out is True
    child_pid = int(child_pid_path.read_text())
    deadline = time.monotonic() + 2
    while Path(f"/proc/{child_pid}").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    if Path(f"/proc/{child_pid}").exists():
        state_line = next(
            line
            for line in Path(f"/proc/{child_pid}/status").read_text().splitlines()
            if line.startswith("State:")
        )
        assert "Z (zombie)" in state_line


def test_default_runner_cancellation_stops_real_process_group(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "cancelled-child.pid"
    script = (
        "import pathlib,signal,subprocess,sys,time;"
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)']);"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid));"
        "time.sleep(60)"
    )
    cancellation_event = Event()
    outcomes: list[AuxProcessOutcome] = []

    def run() -> None:
        outcomes.append(
            _default_runner(
                args=(sys.executable, "-c", script, str(child_pid_path)),
                cwd=tmp_path,
                environment=dict(os.environ),
                timeout_seconds=5,
                termination_grace_seconds=0.05,
                max_output_bytes=4096,
                cancellation_event=cancellation_event,
            )
        )

    worker = Thread(target=run)
    worker.start()
    deadline = time.monotonic() + 2
    while not child_pid_path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert child_pid_path.exists()

    cancellation_event.set()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert outcomes[0].cancelled is True
    child_pid = int(child_pid_path.read_text())
    deadline = time.monotonic() + 2
    while Path(f"/proc/{child_pid}").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    if Path(f"/proc/{child_pid}").exists():
        state_line = next(
            line
            for line in Path(f"/proc/{child_pid}/status").read_text().splitlines()
            if line.startswith("State:")
        )
        assert "Z (zombie)" in state_line


def test_runner_exception_propagates_after_private_workspace_cleanup(
    tmp_path: Path,
) -> None:
    workspaces: list[Path] = []

    def crashing_runner(**kwargs):
        workspaces.append(Path(kwargs["environment"]["HOME"]))
        raise RuntimeError("simulated cancellation")

    with pytest.raises(RuntimeError, match="simulated cancellation"):
        compile_aux(
            _source_tree(tmp_path),
            "main.tex",
            engine="pdflatex",
            timeout_seconds=5,
            runner=crashing_runner,
        )

    assert workspaces
    assert all(not workspace.exists() for workspace in workspaces)
