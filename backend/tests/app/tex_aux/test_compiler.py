from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from app.tex_aux.compiler import (
    AuxProcessOutcome,
    RestrictedAuxCompiler,
    RestrictedAuxCompilerPolicy,
    TRUSTED_ARXIV_LOCAL_PROFILE,
)
from doc_processing.tex_source import AuxCompilationInput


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
    compiler = RestrictedAuxCompiler(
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
    assert result.metadata["runner_policy_version"] == "trusted-arxiv-local-v1"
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
    result = RestrictedAuxCompiler(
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
    result = RestrictedAuxCompiler(
        runner=runner,
        require_unprivileged=False,
    ).compile(_source_input(tmp_path))

    assert result.status == "available"
    assert result.had_errors is True
    assert result.label_to_display_number["asc"] == "4.2"


def test_missing_compilers_are_stably_cached_as_unavailable(tmp_path: Path) -> None:
    outcomes = [AuxProcessOutcome(return_code=None, timed_out=False) for _ in range(2)]
    runner = FakeRunner(outcomes)
    compiler = RestrictedAuxCompiler(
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
    compiler = RestrictedAuxCompiler(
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
    result = RestrictedAuxCompiler(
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
    result = RestrictedAuxCompiler(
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
            [AuxProcessOutcome(return_code=None, timed_out=False) for _ in range(2)]
        )
        result = RestrictedAuxCompiler(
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


def test_runner_crash_propagates_after_private_workspace_cleanup(
    tmp_path: Path,
) -> None:
    workspaces: list[Path] = []

    def crashing_runner(**kwargs):
        workspaces.append(kwargs["cwd"].parents[0])
        raise RuntimeError("simulated runner crash")

    compiler = RestrictedAuxCompiler(
        runner=crashing_runner,
        require_unprivileged=False,
    )

    with pytest.raises(RuntimeError, match="simulated runner crash"):
        compiler.compile(_source_input(tmp_path))

    assert workspaces
    assert all(not workspace.exists() for workspace in workspaces)
