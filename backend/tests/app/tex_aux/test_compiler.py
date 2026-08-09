from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

import pytest

import doc_processing.tex_source as tex_source_package
from doc_processing.tex_source import (
    AuxCompilationLimits,
    AuxOutputError,
    AuxProcessOutcome,
    TexCompilationArtifacts,
    compile_aux,
    extract_tex_directory,
)
from doc_processing.tex_source.aux_compiler import (
    _default_runner,
    _parse_aux_files,
    _rank_compile_targets,
)
from doc_processing.tex_source.compiler_session import _TexCompilerCancelled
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
        outcome = self.outcomes.pop(0)
        payload = self.aux_by_call.get(call_index)
        if payload is not None:
            (cwd / Path(str(args[-1])).with_suffix(".aux").name).write_bytes(payload)
        if outcome.return_code == 0:
            target = Path(str(args[-1]))
            (cwd / target.with_suffix(".fls").name).write_text(
                f"PWD {cwd}\nINPUT {target.name}\n",
                encoding="utf-8",
            )
        return outcome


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


def _failed_outcomes(count: int) -> list[AuxProcessOutcome]:
    return [AuxProcessOutcome(return_code=1, timed_out=False) for _ in range(count)]


def _call_sequence(runner: FakeRunner) -> list[tuple[object, object]]:
    return [(call["args"][0], call["args"][-1]) for call in runner.calls]


def test_first_pdflatex_attempt_recovers_exact_mappings(tmp_path: Path) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False)],
        {
            0: (
                rb"\newlabel{Main:Result}{{A.1}{2}}"
                b"\n"
                rb"\newlabel{Thm(a)}{{A.2}{2}}"
                b"\n"
                rb"\bibcite{Smith24}{7}"
            )
        },
    )

    result = compile_aux(_source_tree(tmp_path), timeout_seconds=5, runner=runner)

    assert result.label_to_display_number == {
        "Main:Result": "A.1",
        "Thm(a)": "A.2",
    }
    assert result.bibliography_key_to_marker == {"Smith24": "7"}
    assert result.traced_root == "main.tex"
    assert result.traced_inputs == ("main.tex",)
    assert result.warning_codes == ()
    assert _call_sequence(runner) == [("pdflatex", "main.tex")]
    assert runner.calls[0]["args"] == (
        "pdflatex",
        "-interaction=nonstopmode",
        "-file-line-error",
        "-draftmode",
        "-recorder",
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
    assert all(not workspace.exists() for workspace in runner.workspaces)


def test_process_output_and_termination_limits_reach_the_runner(tmp_path: Path) -> None:
    runner = FakeRunner([AuxProcessOutcome(return_code=0, timed_out=False)])

    compile_aux(
        _source_tree(tmp_path),
        runner=runner,
        limits=AuxCompilationLimits(
            max_process_output_bytes=1_234,
            termination_grace_seconds=0.25,
        ),
    )

    assert runner.calls[0]["max_output_bytes"] == 1_234
    assert runner.calls[0]["termination_grace_seconds"] == 0.25


def test_lualatex_fallback_preserves_prior_failure_warning(tmp_path: Path) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=1,
                timed_out=False,
                diagnostic="first compiler failure",
            ),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {1: rb"\newlabel{result}{{2.4}{3}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {"result": "2.4"}
    assert result.traced_root == "main.tex"
    assert result.warning_codes == ("latex_compile_failed",)
    assert _call_sequence(runner) == [
        ("pdflatex", "main.tex"),
        ("lualatex", "main.tex"),
    ]


def test_second_ranked_root_pdflatex_succeeds_on_third_attempt(tmp_path: Path) -> None:
    runner = FakeRunner(
        _failed_outcomes(2) + [AuxProcessOutcome(return_code=0, timed_out=False)],
        {2: rb"\newlabel{alternative}{{3}{1}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {"alternative": "3"}
    assert result.traced_root == "alternative.tex"
    assert result.warning_codes == ("latex_compile_failed",)
    assert _call_sequence(runner) == [
        ("pdflatex", "main.tex"),
        ("lualatex", "main.tex"),
        ("pdflatex", "alternative.tex"),
    ]


def test_three_roots_exhaust_at_exactly_six_runner_calls(tmp_path: Path) -> None:
    runner = FakeRunner(_failed_outcomes(6))

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {}
    assert result.traced_root is None
    assert result.warning_codes == (
        "latex_compile_failed",
        "latex_static_graph_fallback",
    )
    assert len(runner.calls) == 6


def test_more_than_three_ranked_roots_never_cause_seventh_attempt(
    tmp_path: Path,
) -> None:
    source = _source_tree(tmp_path)
    (source / "fourth.tex").write_text("fourth", encoding="utf-8")
    runner = FakeRunner(_failed_outcomes(6))

    result = compile_aux(source, runner=runner)

    assert len(runner.calls) == 6
    assert result.warning_codes == (
        "latex_compile_failed",
        "latex_static_graph_fallback",
    )


def test_missing_pdflatex_continues_to_successful_lualatex(tmp_path: Path) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=None, timed_out=False, runtime_unavailable=True
            ),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {1: rb"\newlabel{x}{{1}{1}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {"x": "1"}
    assert result.traced_root == "main.tex"
    assert result.warning_codes == ("latex_compile_unavailable",)


def test_missing_engine_is_not_relaunched_for_later_roots(tmp_path: Path) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                runtime_unavailable=True,
            ),
            *_failed_outcomes(3),
        ]
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert _call_sequence(runner) == [
        ("pdflatex", "main.tex"),
        ("lualatex", "main.tex"),
        ("lualatex", "alternative.tex"),
        ("lualatex", "included.tex"),
    ]
    assert result.warning_codes == (
        "latex_compile_unavailable",
        "latex_compile_failed",
        "latex_static_graph_fallback",
    )


def test_successful_trace_without_mappings_is_available_compiler_evidence(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                runtime_unavailable=True,
            ),
            *[AuxProcessOutcome(return_code=0, timed_out=False) for _ in range(3)],
        ]
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.traced_root == "main.tex"
    assert result.traced_inputs == ("main.tex",)
    assert result.mappings_available is False
    assert result.warning_codes == ("latex_compile_unavailable",)
    assert _call_sequence(runner) == [
        ("pdflatex", "main.tex"),
        ("lualatex", "main.tex"),
    ]


def test_nonzero_completed_process_can_recover_partial_mappings(tmp_path: Path) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(return_code=1, timed_out=False, diagnostic="partial"),
            *_failed_outcomes(5),
        ],
        {0: rb"\newlabel{result}{{2.4}{3}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {"result": "2.4"}
    assert result.traced_root is None
    assert result.warning_codes == (
        "latex_compile_failed",
        "latex_static_graph_fallback",
    )


def test_failed_fingerprint_scan_warns_while_preserving_recovered_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                runtime_unavailable=True,
            ),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {0: b"\\newlabel{result}{{1}{1}}"},
    )
    original = aux_compiler_module._aux_file_fingerprints
    call_count = 0

    def intermittently_unavailable(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("snapshot unavailable")
        return original(*args, **kwargs)

    monkeypatch.setattr(
        aux_compiler_module,
        "_aux_file_fingerprints",
        intermittently_unavailable,
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {"result": "1"}
    assert result.traced_root == "main.tex"
    assert result.warning_codes == (
        "latex_compile_failed",
        "latex_compile_unavailable",
    )


def test_conflicting_aux_definitions_are_omitted_with_ambiguity_warning(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False)],
        {0: b"\\newlabel{shared}{{1}{1}}\n\\newlabel{shared}{{2}{2}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {}
    assert result.traced_root == "main.tex"
    assert result.warning_codes == ("latex_mapping_ambiguous",)


def test_aux_parser_omits_conflicting_labels_and_bibliography_markers(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "aux"
    workspace.mkdir()
    (workspace / "main.aux").write_bytes(
        rb"\newlabel{stable}{{3}{1}}"
        b"\n"
        rb"\newlabel{shared}{{1}{1}}"
        b"\n"
        rb"\newlabel{shared}{{2}{2}}"
        b"\n"
        rb"\bibcite{stable-key}{S}"
        b"\n"
        rb"\bibcite{shared-key}{A}"
        b"\n"
        rb"\bibcite{shared-key}{B}"
    )

    labels, bibliography, ambiguous = _parse_aux_files(
        workspace, AuxCompilationLimits()
    )

    assert labels == {"stable": "3"}
    assert bibliography == {"stable-key": "S"}
    assert ambiguous is True


def test_synthetic_empty_number_boundary_preserves_surrounding_evidence(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "aux"
    workspace.mkdir()
    (workspace / "main.aux").write_bytes(
        rb"\newlabel{before}{{1}{1}}"
        b"\n"
        rb"\bibcite{CP}{CP}"
        b"\n"
        rb"\newlabel{fig:8}{{}{2}{}{}{}}"
        b"\n"
        rb"\newlabel{after}{{3}{3}}"
        b"\n"
        rb"\bibcite{FHS21}{FHS21}"
    )

    labels, bibliography, ambiguous = _parse_aux_files(
        workspace, AuxCompilationLimits()
    )

    assert labels == {"before": "1", "after": "3"}
    assert "fig:8" not in labels
    assert bibliography == {"CP": "CP", "FHS21": "FHS21"}
    assert ambiguous is False


def test_labels_before_and_after_empty_number_label_remain_available(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False)],
        {
            0: (
                rb"\newlabel{before}{{1}{1}}"
                b"\n"
                rb"\newlabel{fig:8}{{}{2}{}{}{}}"
                b"\n"
                rb"\newlabel{after}{{3}{3}}"
            )
        },
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {"before": "1", "after": "3"}
    assert "fig:8" not in result.label_to_display_number
    assert all(
        value not in {"fig:8", "2", "{}{2}{}{}{}"}
        for value in result.label_to_display_number.values()
    )
    assert result.warning_codes == ()


def test_successful_trace_with_only_empty_number_labels_has_no_mappings(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False), *_failed_outcomes(5)],
        {0: rb"\newlabel{fig:8}{{}{1}{}{}{}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.traced_root == "main.tex"
    assert result.traced_inputs == ("main.tex",)
    assert result.mappings_available is False
    assert result.label_to_display_number == {}
    assert result.bibliography_key_to_marker == {}


@pytest.mark.parametrize(
    "first",
    [
        AuxProcessOutcome(return_code=None, timed_out=True),
        AuxProcessOutcome(return_code=None, timed_out=False),
        AuxProcessOutcome(
            return_code=None,
            timed_out=False,
            resource_limit="diagnostic_output_bytes",
        ),
    ],
)
def test_attempt_failures_continue_to_next_engine(
    tmp_path: Path, first: AuxProcessOutcome
) -> None:
    runner = FakeRunner(
        [first, AuxProcessOutcome(return_code=0, timed_out=False)],
        {1: rb"\newlabel{x}{{1}{1}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    expected_warning = (
        "latex_compile_timed_out" if first.timed_out else "latex_compile_failed"
    )
    assert result.label_to_display_number == {"x": "1"}
    assert result.traced_root == "main.tex"
    assert result.warning_codes == (expected_warning,)
    assert all(call["timeout_seconds"] == 45.0 for call in runner.calls)


def test_later_attempt_observes_generated_files_in_shared_workspace(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(return_code=None, timed_out=True),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {0: rb"\newlabel{shared}{{1}{1}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert "main.aux" not in runner.source_files[0]
    assert "main.aux" in runner.source_files[1]
    assert result.label_to_display_number == {}
    assert result.traced_root == "main.tex"
    assert result.warning_codes == ("latex_compile_timed_out",)


def test_source_supplied_aux_is_recovered_by_final_parse_without_engine(
    tmp_path: Path,
) -> None:
    source = _source_tree(tmp_path)
    (source / "main.aux").write_bytes(rb"\newlabel{stale}{{9.9}{1}}")
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=None, timed_out=False, runtime_unavailable=True
            )
            for _ in range(2)
        ]
    )

    result = compile_aux(source, runner=runner)

    assert result.label_to_display_number == {"stale": "9.9"}
    assert result.traced_root is None
    assert result.warning_codes == (
        "latex_compile_unavailable",
        "latex_static_graph_fallback",
    )


def test_cancellation_between_attempts_stops_fallbacks(
    tmp_path: Path,
) -> None:
    cancellation = Event()

    class CancellingRunner(FakeRunner):
        def __call__(self, **kwargs) -> AuxProcessOutcome:
            outcome = super().__call__(**kwargs)
            cancellation.set()
            return outcome

    runner = CancellingRunner(_failed_outcomes(1))

    with pytest.raises(_TexCompilerCancelled):
        compile_aux(
            _source_tree(tmp_path), runner=runner, cancellation_event=cancellation
        )
    assert len(runner.calls) == 1


def test_no_candidates_and_prelaunch_cancellation_never_call_runner(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert compile_aux(empty, runner=FakeRunner([])) == TexCompilationArtifacts(
        warning_codes=("latex_static_graph_fallback",)
    )
    cancellation = Event()
    cancellation.set()
    runner = FakeRunner([])
    with pytest.raises(_TexCompilerCancelled):
        compile_aux(
            _source_tree(tmp_path),
            runner=runner,
            cancellation_event=cancellation,
        )
    assert runner.calls == []


def test_runner_returned_cancellation_stops_fallbacks(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=None, timed_out=False, cancelled=True)]
    )

    with pytest.raises(_TexCompilerCancelled):
        compile_aux(_source_tree(tmp_path), runner=runner)
    assert len(runner.calls) == 1


def test_invalid_or_symlinked_source_never_reaches_runner(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    (source / "unsafe").symlink_to(source / "included.tex")
    runner = FakeRunner([])

    result = compile_aux(source, runner=runner)

    assert result == TexCompilationArtifacts(
        warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
    )
    assert runner.calls == []


def test_all_resource_limited_attempts_degrade_to_bounded_warning(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [
            AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                resource_limit="diagnostic_output_bytes",
            )
            for _ in range(6)
        ]
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.warning_codes == (
        "latex_compile_failed",
        "latex_static_graph_fallback",
    )
    assert len(runner.calls) == 6


@pytest.mark.parametrize(
    "limits",
    [
        AuxCompilationLimits(max_tex_candidates=1),
        AuxCompilationLimits(max_tex_total_bytes=1),
    ],
)
def test_compile_target_enumeration_limits_fail_before_launch(
    tmp_path: Path,
    limits: AuxCompilationLimits,
) -> None:
    runner = FakeRunner([])

    result = compile_aux(_source_tree(tmp_path), limits=limits, runner=runner)

    assert result == TexCompilationArtifacts(
        warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
    )
    assert runner.calls == []


def test_root_ranking_is_score_then_depth_then_lexical_and_skips_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "ranked"
    nested = source / "nested"
    nested.mkdir(parents=True)
    for relative in ("b.tex", "a.tex", "unreadable.tex", "nested/z.tex"):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r"\documentclass{article}", encoding="utf-8")
    real_read_text = Path.read_text

    def selective_read_text(path: Path, *args, **kwargs) -> str:
        if path.name == "unreadable.tex":
            raise OSError("simulated unreadable source")
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", selective_read_text)

    assert _rank_compile_targets(source, AuxCompilationLimits()) == (
        Path("a.tex"),
        Path("b.tex"),
        Path("nested/z.tex"),
    )


def test_root_ranking_excludes_editor_and_backup_generated_sources(
    tmp_path: Path,
) -> None:
    source = tmp_path / "ranked"
    source.mkdir()
    for relative in (
        "main.tex",
        "chapter.tex",
        "__latexindent_temp.tex",
        "paper-backup.tex",
    ):
        (source / relative).write_text(r"\documentclass{article}", encoding="utf-8")

    assert _rank_compile_targets(source, AuxCompilationLimits()) == (
        Path("main.tex"),
        Path("chapter.tex"),
    )


@pytest.mark.parametrize("timeout_seconds", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_timeout_is_rejected_before_launch(
    tmp_path: Path,
    timeout_seconds: float,
) -> None:
    runner = FakeRunner([])

    result = compile_aux(
        _source_tree(tmp_path), timeout_seconds=timeout_seconds, runner=runner
    )

    assert result == TexCompilationArtifacts(
        warning_codes=("latex_compile_failed", "latex_static_graph_fallback")
    )
    assert runner.calls == []


@pytest.mark.parametrize(
    ("labels", "bibliography"),
    [
        ({"result": ""}, {}),
        ({}, {"": "1"}),
        ({}, {"key": ""}),
    ],
)
def test_compilation_artifacts_reject_mapping_entries_without_usable_values(
    labels: dict[str, str],
    bibliography: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        TexCompilationArtifacts(
            label_to_display_number=labels,
            bibliography_key_to_marker=bibliography,
        )


@pytest.mark.parametrize(
    ("labels", "bibliography"),
    [
        ({"result": " 1"}, {}),
        ({"result": "1 "}, {}),
        ({}, {" source": "7"}),
        ({}, {"source ": "7"}),
        ({}, {"source": " 7"}),
        ({}, {"source": "7 "}),
    ],
)
def test_compilation_artifacts_reject_noncanonical_mapping_whitespace(
    labels: dict[str, str],
    bibliography: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="canonical"):
        TexCompilationArtifacts(
            label_to_display_number=labels,
            bibliography_key_to_marker=bibliography,
        )


def test_package_exports_no_historical_compiler_profile_constants() -> None:
    assert not hasattr(tex_source_package, "HISTORICAL_AUX_COMPILATION_PROFILE")
    assert not hasattr(tex_source_package, "TRUSTED_ARXIV_LOCAL_PROFILE")
    assert not hasattr(aux_compiler_module, "HISTORICAL_AUX_COMPILATION_PROFILE")
    assert not hasattr(aux_compiler_module, "TRUSTED_ARXIV_LOCAL_PROFILE")
    limits = AuxCompilationLimits()
    assert not hasattr(limits, "max_diagnostic_chars")
    assert not hasattr(limits, "max_synctex_file_bytes")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"traced_root": "main.tex"},
        {"traced_inputs": ("main.tex",)},
        {"traced_root": "/main.tex", "traced_inputs": ("/main.tex",)},
        {"traced_root": "main.tex", "traced_inputs": ("chapter.tex",)},
        {"warning_codes": ("Not-A-Token",)},
        {"warning_codes": ("duplicate", "duplicate")},
        {"warning_codes": tuple(f"warning_{index}" for index in range(9))},
    ],
)
def test_compilation_artifacts_reject_invalid_trace_and_warning_facts(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        TexCompilationArtifacts(**kwargs)  # type: ignore[arg-type]


def test_compilation_artifacts_own_immutable_mapping_snapshots() -> None:
    labels = {"result": "1"}
    bibliography = {"source": "7"}
    result = TexCompilationArtifacts(
        label_to_display_number=labels,
        bibliography_key_to_marker=bibliography,
        traced_root="main.tex",
        traced_inputs=("main.tex", "chapter.tex"),
        warning_codes=("latex_compile_failed",),
    )

    labels["result"] = "changed"
    labels["later"] = "2"
    bibliography.clear()

    assert dict(result.label_to_display_number) == {"result": "1"}
    assert dict(result.bibliography_key_to_marker) == {"source": "7"}
    assert result.mappings_available is True
    assert result.traced is True
    with pytest.raises(TypeError):
        result.label_to_display_number["new"] = "2"  # type: ignore[index]
    with pytest.raises(TypeError):
        result.bibliography_key_to_marker["new"] = "8"  # type: ignore[index]


def test_failed_attempt_artifacts_do_not_leak_into_successful_attempt(
    tmp_path: Path,
) -> None:
    class IsolatedAttemptRunner(FakeRunner):
        def __call__(self, **kwargs) -> AuxProcessOutcome:
            outcome = super().__call__(**kwargs)
            if len(self.calls) == 1:
                (Path(kwargs["cwd"]) / "failed-only.aux").write_bytes(
                    rb"\newlabel{failed-only}{{9}{1}}"
                )
            return outcome

    runner = IsolatedAttemptRunner(
        [
            AuxProcessOutcome(return_code=1, timed_out=False),
            AuxProcessOutcome(return_code=0, timed_out=False),
        ],
        {1: rb"\newlabel{selected}{{2}{1}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.label_to_display_number == {"selected": "2"}
    assert "failed-only" not in result.label_to_display_number
    assert result.traced_root == "main.tex"
    assert result.warning_codes == ("latex_compile_failed",)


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
    ) == ({"x": "1"}, {}, False)


@pytest.mark.parametrize(
    "payload",
    [
        rb"\newlabel{broken}{{1}{2}",
        rb"\newlabel{}{{}{1}}",
        rb"\bibcite{}{1}",
        b"\\newlabel{valid}{{" + b"1" * 129 + b"}{1}}",
    ],
)
def test_empty_number_recovery_does_not_weaken_invalid_mapping_failures(
    tmp_path: Path,
    payload: bytes,
) -> None:
    workspace = tmp_path / "invalid"
    workspace.mkdir()
    (workspace / "main.aux").write_bytes(payload)

    with pytest.raises(AuxOutputError):
        _parse_aux_files(workspace, AuxCompilationLimits())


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


def test_runner_exception_propagates_after_workspace_cleanup(
    tmp_path: Path,
) -> None:
    workspaces: list[Path] = []

    def crashing_runner(**kwargs):
        workspaces.append(Path(kwargs["environment"]["HOME"]))
        raise RuntimeError("simulated cancellation")

    with pytest.raises(RuntimeError, match="simulated cancellation"):
        extract_tex_directory(
            _source_tree(tmp_path),
            aux_compiler=partial(
                compile_aux,
                timeout_seconds=5,
                runner=crashing_runner,
            ),
        )

    assert len(workspaces) == 1
    assert all(not workspace.exists() for workspace in workspaces)
