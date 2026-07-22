from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import resource
import shutil
import sys

import pytest

from app.tex_aux.compiler import persisted_aux_cache
from core.digests import canonical_json_sha256
from doc_processing.tex_source import (
    AuxCompilationInput,
    AuxRootCandidate,
    extract_tex_directory,
)
from doc_processing.tex_source.aux_compiler import (
    AuxProcessOutcome,
    RestrictedAuxCompiler,
    RestrictedAuxCompilerPolicy,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    AuxOutputLimitError,
    aux_cache_key,
    AuxResourceLimits,
    default_aux_process_runner,
    parse_aux_outputs,
)


TEST_COMPILER_IDENTITY = "texlive-test-runtime-2026.1"


def _compiler(**kwargs) -> RestrictedAuxCompiler:
    compiler_identity = kwargs.pop("compiler_identity", TEST_COMPILER_IDENTITY)
    return RestrictedAuxCompiler(compiler_identity=compiler_identity, **kwargs)


class FakeRunner:
    def __init__(self, outcomes: list[AuxProcessOutcome], aux_by_call=None) -> None:
        self.outcomes = list(outcomes)
        self.aux_by_call = aux_by_call or {}
        self.calls: list[dict[str, object]] = []
        self.workspaces: list[Path] = []

    def __call__(
        self,
        *,
        args: Sequence[str],
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
        termination_grace_seconds: float,
        limits,
        max_output_bytes: int,
    ) -> AuxProcessOutcome:
        call_index = len(self.calls)
        self.calls.append(
            {
                "args": tuple(args),
                "cwd": cwd,
                "environment": dict(environment),
                "timeout_seconds": timeout_seconds,
                "termination_grace_seconds": termination_grace_seconds,
                "limits": limits,
                "max_output_bytes": max_output_bytes,
                "copied_files": tuple(
                    path.relative_to(Path(environment["HOME"]) / "source").as_posix()
                    for path in sorted(
                        path
                        for path in (Path(environment["HOME"]) / "source").rglob("*")
                        if path.is_file()
                    )
                ),
            }
        )
        self.workspaces.append(cwd.parents[0])
        aux = self.aux_by_call.get(call_index)
        if aux is not None:
            (cwd / "paper.aux").write_bytes(aux)
        return self.outcomes.pop(0)


def _source_input(tmp_path: Path, *, source_hash: str = "a" * 64):
    source = tmp_path / f"source-{len(list(tmp_path.iterdir()))}"
    source.mkdir()
    (source / "main.tex").write_text(
        r"\documentclass{article}\begin{document}x\end{document}",
        encoding="utf-8",
    )
    (source / "included.tex").write_text("included", encoding="utf-8")
    return AuxCompilationInput(
        source_root=source,
        selected_root="main.tex",
        reachable_files=("main.tex", "included.tex"),
        source_tree_hash=source_hash,
    )


def test_first_engine_success_is_bounded_scrubbed_and_cached(tmp_path: Path) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False)],
        {0: rb"\newlabel{main}{{4.2}{7}}\bibcite{smith}{12}"},
    )
    cache = {}
    compiler = _compiler(
        runner=runner,
        compiler_identity="texlive-2025",
        require_unprivileged=False,
        cache=cache,
    )
    compilation_input = _source_input(tmp_path)

    result = compiler.compile(compilation_input)
    cached = compiler.compile(compilation_input)

    assert result.status == "available"
    assert result.label_to_display_number == {"main": "4.2"}
    assert result.bibliography_key_to_marker == {"smith": "12"}
    assert result.metadata["engine"] == "pdflatex"
    assert result.metadata["runner_profile"] == TRUSTED_ARXIV_LOCAL_PROFILE
    assert result.metadata["runner_policy_version"] == "trusted-arxiv-local-v2"
    assert result.metadata["attempt_count"] == 1
    assert cached.metadata["cache_hit"] is True
    assert len(runner.calls) == 1
    args = runner.calls[0]["args"]
    assert args == (
        "pdflatex",
        "-interaction=nonstopmode",
        "-file-line-error",
        "-draftmode",
        "-no-shell-escape",
        "main.tex",
    )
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


def test_nonzero_first_engine_falls_back_to_lualatex(tmp_path: Path) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(return_code=1, timed_out=False, diagnostic="bad"),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {1: rb"\newlabel{theorem}{{2.1}{1}}"},
    )
    result = _compiler(
        runner=runner,
        require_unprivileged=False,
    ).compile(_source_input(tmp_path))

    assert result.status == "available"
    assert result.label_to_display_number == {"theorem": "2.1"}
    assert [call["args"][0] for call in runner.calls] == [
        "pdflatex",
        "lualatex",
    ]


def test_nonzero_exit_with_mappings_is_available_with_errors(tmp_path: Path) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=1, timed_out=False, diagnostic="partial")],
        {0: rb"\newlabel{asc}{{4.2}{3}}"},
    )
    result = _compiler(
        runner=runner,
        require_unprivileged=False,
    ).compile(_source_input(tmp_path))

    assert result.status == "available"
    assert result.had_errors is True
    assert result.label_to_display_number["asc"] == "4.2"


def test_missing_compilers_are_stably_cached_as_unavailable(tmp_path: Path) -> None:
    outcomes = [
        AuxProcessOutcome(
            return_code=None,
            timed_out=False,
            runtime_unavailable=True,
        )
        for _ in range(2)
    ]
    runner = FakeRunner(outcomes)
    compiler = _compiler(
        runner=runner,
        require_unprivileged=False,
    )
    compilation_input = _source_input(tmp_path)

    first = compiler.compile(compilation_input)
    second = compiler.compile(compilation_input)

    assert first.status == "unavailable"
    assert second.metadata["cache_hit"] is True
    assert len(runner.calls) == 2


def test_timeout_is_retryable_and_diagnostics_are_bounded(tmp_path: Path) -> None:
    long_diagnostic = "/tmp/private/source.tex\n" + "x" * 500
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=None,
                timed_out=True,
                diagnostic=long_diagnostic,
            )
            for _ in range(4)
        ]
    )
    policy = RestrictedAuxCompilerPolicy(max_diagnostic_chars=40)
    compiler = _compiler(
        runner=runner,
        policy=policy,
        require_unprivileged=False,
    )
    compilation_input = _source_input(tmp_path)

    first = compiler.compile(compilation_input)
    second = compiler.compile(compilation_input)

    assert first.status == second.status == "timed_out"
    assert len(runner.calls) == 4
    attempt = first.metadata["attempts"][0]
    assert len(attempt["diagnostic_excerpt"]) <= 40


def test_oversized_aux_output_is_rejected_without_losing_fallback(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False) for _ in range(2)],
        {0: b"x" * 65, 1: b"x" * 65},
    )
    policy = RestrictedAuxCompilerPolicy(max_aux_file_bytes=64)
    result = _compiler(
        runner=runner,
        policy=policy,
        require_unprivileged=False,
    ).compile(_source_input(tmp_path))

    assert result.status == "failed"
    assert result.had_errors is True


def test_invalid_source_path_never_reaches_runner(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "main.tex").write_text("x", encoding="utf-8")
    runner = FakeRunner([])
    result = _compiler(
        runner=runner,
        require_unprivileged=False,
    ).compile(
        AuxCompilationInput(
            source_root=source,
            selected_root="main.tex",
            reachable_files=("../main.tex",),
            source_tree_hash="a" * 64,
        )
    )

    assert result.status == "failed"
    assert result.diagnostics[0].code == "aux_input_invalid"
    assert runner.calls == []


def test_cache_identity_includes_source_compiler_and_policy(tmp_path: Path) -> None:
    shared_cache = {}

    def run_once(source_hash: str, compiler_identity: str, policy_version: str):
        runner = FakeRunner(
            [
                AuxProcessOutcome(
                    return_code=None,
                    timed_out=False,
                    runtime_unavailable=True,
                )
                for _ in range(2)
            ]
        )
        result = _compiler(
            runner=runner,
            require_unprivileged=False,
            cache=shared_cache,
            compiler_identity=compiler_identity,
            policy=RestrictedAuxCompilerPolicy(policy_version=policy_version),
        ).compile(_source_input(tmp_path, source_hash=source_hash))
        return result, len(runner.calls)

    assert run_once("a" * 64, "texlive-a", "policy-a")[1] == 2
    assert run_once("a" * 64, "texlive-a", "policy-a")[1] == 0
    assert run_once("b" * 64, "texlive-a", "policy-a")[1] == 2
    assert run_once("a" * 64, "texlive-b", "policy-a")[1] == 2
    assert run_once("a" * 64, "texlive-a", "policy-b")[1] == 2


def test_compiler_identity_is_explicit_and_immutable() -> None:
    with pytest.raises(ValueError, match="immutable"):
        RestrictedAuxCompiler(compiler_identity="texlive-unpinned")

    compiler = _compiler()
    with pytest.raises(AttributeError):
        compiler.compiler_identity = "changed"  # type: ignore[misc]


def test_cache_identity_includes_roots_parser_and_graph_contract(
    tmp_path: Path,
) -> None:
    compilation_input = _source_input(tmp_path)
    base_policy = RestrictedAuxCompilerPolicy(aux_parser_version="parser-a")
    base = aux_cache_key(
        compilation_input,
        compiler_identity="texlive-a",
        policy=base_policy,
    )
    candidate_changed = AuxCompilationInput(
        source_root=compilation_input.source_root,
        selected_root="main.tex",
        reachable_files=compilation_input.reachable_files,
        source_tree_hash=compilation_input.source_tree_hash,
        candidate_roots=(
            AuxRootCandidate("main.tex", ("main.tex",)),
            AuxRootCandidate("included.tex", ("included.tex",)),
        ),
    )
    selected_root_changed = AuxCompilationInput(
        source_root=compilation_input.source_root,
        selected_root="included.tex",
        reachable_files=("included.tex",),
        source_tree_hash=compilation_input.source_tree_hash,
    )
    graph_changed = AuxCompilationInput(
        source_root=compilation_input.source_root,
        selected_root="main.tex",
        reachable_files=compilation_input.reachable_files,
        source_tree_hash=compilation_input.source_tree_hash,
        source_graph_contract_version="source-graph-v3",
    )
    artifact_changed = AuxCompilationInput(
        source_root=compilation_input.source_root,
        selected_root="main.tex",
        reachable_files=compilation_input.reachable_files,
        source_tree_hash=compilation_input.source_tree_hash,
        source_artifact_hash="artifact-b",
    )

    assert base != aux_cache_key(
        candidate_changed,
        compiler_identity="texlive-a",
        policy=base_policy,
    )
    assert base != aux_cache_key(
        selected_root_changed,
        compiler_identity="texlive-a",
        policy=base_policy,
    )
    assert base != aux_cache_key(
        compilation_input,
        compiler_identity="texlive-a",
        policy=RestrictedAuxCompilerPolicy(aux_parser_version="parser-b"),
    )
    assert base != aux_cache_key(
        graph_changed,
        compiler_identity="texlive-a",
        policy=base_policy,
    )
    assert base != aux_cache_key(
        artifact_changed,
        compiler_identity="texlive-a",
        policy=base_policy,
    )


@pytest.mark.parametrize(
    "changed_policy",
    [
        replace(RestrictedAuxCompilerPolicy(), policy_version="policy-changed"),
        replace(RestrictedAuxCompilerPolicy(), aux_parser_version="parser-changed"),
        replace(RestrictedAuxCompilerPolicy(), engines=("lualatex", "pdflatex")),
        replace(RestrictedAuxCompilerPolicy(), max_roots=2),
        replace(RestrictedAuxCompilerPolicy(), timeout_seconds=12.5),
        replace(RestrictedAuxCompilerPolicy(), termination_grace_seconds=0.25),
        replace(RestrictedAuxCompilerPolicy(), max_aux_files=7),
        replace(RestrictedAuxCompilerPolicy(), max_aux_file_bytes=123_456),
        replace(RestrictedAuxCompilerPolicy(), max_aux_total_bytes=234_567),
        replace(RestrictedAuxCompilerPolicy(), max_aux_path_depth=7),
        replace(RestrictedAuxCompilerPolicy(), max_recovered_mappings=321),
        replace(RestrictedAuxCompilerPolicy(), max_diagnostic_chars=123),
        replace(
            RestrictedAuxCompilerPolicy(),
            resources=replace(
                AuxResourceLimits(),
                cpu_seconds=12,
            ),
        ),
        replace(
            RestrictedAuxCompilerPolicy(),
            resources=replace(
                AuxResourceLimits(),
                address_space_bytes=512 * 1024 * 1024,
            ),
        ),
        replace(
            RestrictedAuxCompilerPolicy(),
            resources=replace(
                AuxResourceLimits(),
                output_file_bytes=8 * 1024 * 1024,
            ),
        ),
        replace(
            RestrictedAuxCompilerPolicy(),
            resources=replace(
                AuxResourceLimits(),
                process_count=16,
            ),
        ),
    ],
)
def test_cache_identity_includes_every_effective_policy_field(
    tmp_path: Path,
    changed_policy: RestrictedAuxCompilerPolicy,
) -> None:
    compilation_input = _source_input(tmp_path)
    default_key = aux_cache_key(
        compilation_input,
        compiler_identity="texlive-a",
        policy=RestrictedAuxCompilerPolicy(),
    )

    assert default_key != aux_cache_key(
        compilation_input,
        compiler_identity="texlive-a",
        policy=changed_policy,
    )


def test_persisted_success_and_matcher_only_change_reuse_without_runner_call(
    tmp_path: Path,
) -> None:
    compilation_input = _source_input(tmp_path)
    first_runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False)],
        {0: rb"\newlabel{main}{{4.2}{1}}"},
    )
    first = _compiler(
        runner=first_runner,
        require_unprivileged=False,
    ).compile(compilation_input)
    payload = json.loads(json.dumps(asdict(first)))
    cache = persisted_aux_cache(payload, canonical_json_sha256(payload))
    second_runner = FakeRunner([])

    # Reconciliation/matcher policy is deliberately absent from AUX identity.
    second = _compiler(
        runner=second_runner,
        require_unprivileged=False,
        cache=cache,
    ).compile(compilation_input)

    assert second.label_to_display_number == {"main": "4.2"}
    assert second.metadata["cache_hit"] is True
    assert second_runner.calls == []


def test_runner_crash_propagates_after_private_workspace_cleanup(
    tmp_path: Path,
) -> None:
    workspaces: list[Path] = []

    def crashing_runner(**kwargs):
        workspaces.append(kwargs["cwd"].parents[0])
        raise RuntimeError("simulated runner crash")

    compiler = _compiler(
        runner=crashing_runner,
        require_unprivileged=False,
    )

    result = compiler.compile(_source_input(tmp_path))

    assert result.status == "failed"
    assert result.metadata["attempts"][0]["resource_limit"] == "runner_exception"
    assert workspaces
    assert all(not workspace.exists() for workspace in workspaces)


def test_selected_root_failure_reaches_typed_alternative_closure(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source-candidates"
    source.mkdir()
    for name in (
        "main.tex",
        "main-part.tex",
        "main.sty",
        "alternative.tex",
        "alternative-part.tex",
        "alternative.bib",
        "unrelated.sty",
    ):
        (source / name).write_text(name, encoding="utf-8")
    compilation_input = AuxCompilationInput(
        source_root=source,
        selected_root="main.tex",
        reachable_files=("main.tex", "main-part.tex"),
        source_tree_hash="c" * 64,
        candidate_roots=(
            AuxRootCandidate(
                "main.tex",
                ("main.tex", "main-part.tex", "main.sty"),
            ),
            AuxRootCandidate(
                "alternative.tex",
                (
                    "alternative.tex",
                    "alternative-part.tex",
                    "alternative.bib",
                ),
            ),
        ),
    )
    runner = FakeRunner(
        [
            AuxProcessOutcome(return_code=1, timed_out=False),
            AuxProcessOutcome(return_code=1, timed_out=False),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {2: rb"\newlabel{alternative}{{7}{1}}"},
    )

    result = _compiler(runner=runner, require_unprivileged=False).compile(
        compilation_input
    )

    assert result.label_to_display_number == {"alternative": "7"}
    assert [attempt["root"] for attempt in result.metadata["attempts"]] == [
        "main.tex",
        "main.tex",
        "alternative.tex",
    ]
    assert [call["args"][0] for call in runner.calls] == [
        "pdflatex",
        "lualatex",
        "pdflatex",
    ]
    assert runner.calls[0]["copied_files"] == (
        "main-part.tex",
        "main.sty",
        "main.tex",
    )
    assert runner.calls[2]["copied_files"] == (
        "alternative-part.tex",
        "alternative.bib",
        "alternative.tex",
    )


def test_exact_three_root_maximum_and_engine_order(tmp_path: Path) -> None:
    source = tmp_path / "source-root-limit"
    source.mkdir()
    candidates = tuple(
        AuxRootCandidate(f"root-{index}.tex", (f"root-{index}.tex",))
        for index in range(4)
    )
    for candidate in candidates:
        (source / candidate.root).write_text("root", encoding="utf-8")
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=1, timed_out=False) for _ in range(6)]
    )

    result = _compiler(runner=runner, require_unprivileged=False).compile(
        AuxCompilationInput(
            source_root=source,
            selected_root="root-0.tex",
            reachable_files=("root-0.tex",),
            source_tree_hash="d" * 64,
            candidate_roots=candidates,
        )
    )

    assert result.status == "failed"
    assert [
        (attempt["root"], attempt["engine"]) for attempt in result.metadata["attempts"]
    ] == [
        ("root-0.tex", "pdflatex"),
        ("root-0.tex", "lualatex"),
        ("root-1.tex", "pdflatex"),
        ("root-1.tex", "lualatex"),
        ("root-2.tex", "pdflatex"),
        ("root-2.tex", "lualatex"),
    ]


def test_aux_parser_enforces_total_bytes_mapping_count_and_depth(
    tmp_path: Path,
) -> None:
    byte_workspace = tmp_path / "bytes"
    byte_workspace.mkdir()
    (byte_workspace / "a.aux").write_bytes(b"x" * 20)
    (byte_workspace / "b.aux").write_bytes(b"x" * 20)
    with pytest.raises(AuxOutputLimitError, match="total-byte"):
        parse_aux_outputs(
            byte_workspace,
            RestrictedAuxCompilerPolicy(
                max_aux_file_bytes=30,
                max_aux_total_bytes=30,
            ),
        )

    mapping_workspace = tmp_path / "mappings"
    mapping_workspace.mkdir()
    (mapping_workspace / "paper.aux").write_bytes(
        rb"\newlabel{a}{{1}{1}}\newlabel{b}{{2}{1}}"
    )
    with pytest.raises(AuxOutputLimitError, match="mapping-count"):
        parse_aux_outputs(
            mapping_workspace,
            RestrictedAuxCompilerPolicy(max_recovered_mappings=1),
        )

    depth_workspace = tmp_path / "depth"
    deep = depth_workspace / "one" / "two"
    deep.mkdir(parents=True)
    (deep / "paper.aux").write_bytes(rb"\newlabel{a}{{1}{1}}")
    with pytest.raises(AuxOutputLimitError, match="path-depth"):
        parse_aux_outputs(
            depth_workspace,
            RestrictedAuxCompilerPolicy(max_aux_path_depth=2),
        )


def test_default_runner_cleans_signal_ignoring_child_after_leader_exit(
    tmp_path: Path,
) -> None:
    child_pid_path = tmp_path / "child.pid"
    script = (
        "import pathlib,signal,subprocess,sys,time;"
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)']);"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid));"
        "time.sleep(0.1)"
    )

    _, hard_process_limit = resource.getrlimit(resource.RLIMIT_NPROC)
    process_limit = (
        1_000_000
        if hard_process_limit == resource.RLIM_INFINITY
        else hard_process_limit
    )
    outcome = default_aux_process_runner(
        args=(sys.executable, "-c", script, str(child_pid_path)),
        cwd=tmp_path,
        environment=dict(os.environ),
        timeout_seconds=5,
        termination_grace_seconds=0.1,
        limits=AuxResourceLimits(process_count=process_limit),
        max_output_bytes=4096,
    )

    assert outcome.return_code == 0
    child_pid = int(child_pid_path.read_text())
    status_path = Path(f"/proc/{child_pid}/status")
    if status_path.exists():
        state_line = next(
            line
            for line in status_path.read_text().splitlines()
            if line.startswith("State:")
        )
        assert "Z (zombie)" in state_line


def test_cancellation_propagates_after_private_workspace_cleanup(
    tmp_path: Path,
) -> None:
    workspaces: list[Path] = []

    def cancelling_runner(**kwargs):
        workspaces.append(kwargs["cwd"].parents[0])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _compiler(
            runner=cancelling_runner,
            require_unprivileged=False,
        ).compile(_source_input(tmp_path))

    assert workspaces
    assert all(not workspace.exists() for workspace in workspaces)


@pytest.mark.skipif(
    os.environ.get("RUN_TEX_AUX_SMOKE") != "1",
    reason="installed-compiler smoke is opt-in and recorded as manual evidence",
)
def test_installed_compiler_smoke_recovers_1607_03437_asc_mapping(
    tmp_path: Path,
) -> None:
    if shutil.which("pdflatex") is None:
        pytest.skip("pdflatex is not installed")
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{theorem}{Theorem}[section]
\begin{document}
\setcounter{section}{4}\setcounter{theorem}{1}
\begin{theorem}\label{asc}Smoke mapping.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=_compiler(require_unprivileged=False),
    )

    assert result.aux.label_to_display_number["asc"] == "4.2"
