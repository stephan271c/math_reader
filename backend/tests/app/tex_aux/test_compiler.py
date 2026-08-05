from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
import json
import operator
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

import pytest

from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxCompilationLimits,
    AuxCompilationSummary,
    AuxLabelMappingEvidence,
    AuxOutputError,
    AuxProcessOutcome,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    compile_aux,
    extract_tex_directory,
)
from doc_processing.tex_source.aux_compiler import (
    _default_runner,
    _parse_aux_files,
    _rank_compile_targets,
)
import doc_processing.tex_source.aux_compiler as aux_compiler_module


POSTURE_FIXTURES = (
    Path(__file__).resolve().parents[2] / "fixtures" / "tex_aux_historical_postures"
)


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
            (cwd / Path(str(args[-1])).with_suffix(".aux").name).write_bytes(payload)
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

    assert result.status == "available"
    assert result.attempt_count == 1
    assert result.engine == "pdflatex"
    assert result.label_to_display_number == {
        "Main:Result": "A.1",
        "Thm(a)": "A.2",
    }
    assert result.bibliography_key_to_marker == {"Smith24": "7"}
    evidence = result.label_mapping_evidence["Main:Result"]
    assert evidence.origin == "fresh_success"
    assert evidence.aux_file == "main.aux"
    assert evidence.compile_target == "main.tex"
    assert evidence.engine == "pdflatex"
    assert evidence.attempt_ordinal == 1
    assert result.had_errors is False
    assert _call_sequence(runner) == [("pdflatex", "main.tex")]
    assert runner.calls[0]["args"] == (
        "pdflatex",
        "-interaction=nonstopmode",
        "-file-line-error",
        "-draftmode",
        "-no-shell-escape",
        "main.tex",
    )
    assert result.metadata["compilation_profile"] == (
        "historical-aux-v1-timeout-override"
    )
    assert result.metadata["runner_profile"] == TRUSTED_ARXIV_LOCAL_PROFILE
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


def test_lualatex_fallback_counts_both_attempts_and_prior_error(tmp_path: Path) -> None:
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

    assert result.status == "available"
    assert result.attempt_count == 2
    assert result.engine == "lualatex"
    assert result.had_errors is True
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0].code == "aux_compilation_partial"
    assert result.diagnostics[0].message == (
        "attempt 1 (engine=pdflatex, target=main.tex): first compiler failure"
    )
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

    assert result.attempt_count == 3
    assert result.engine == "pdflatex"
    assert _call_sequence(runner) == [
        ("pdflatex", "main.tex"),
        ("lualatex", "main.tex"),
        ("pdflatex", "alternative.tex"),
    ]


def test_three_roots_exhaust_at_exactly_six_attempts(tmp_path: Path) -> None:
    runner = FakeRunner(_failed_outcomes(6))

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.status == "failed"
    assert result.attempt_count == 6
    assert result.engine is None
    assert result.had_errors is True
    assert len(runner.calls) == 6
    assert len(result.diagnostics) == 6
    for ordinal, (diagnostic, (engine, target)) in enumerate(
        zip(result.diagnostics, _call_sequence(runner), strict=True),
        start=1,
    ):
        assert diagnostic.message.startswith(
            f"attempt {ordinal} (engine={engine}, target={target}):"
        )


def test_more_than_three_ranked_roots_never_cause_seventh_attempt(
    tmp_path: Path,
) -> None:
    source = _source_tree(tmp_path)
    (source / "fourth.tex").write_text("fourth", encoding="utf-8")
    runner = FakeRunner(_failed_outcomes(6))

    result = compile_aux(source, runner=runner)

    assert result.attempt_count == 6
    assert len(runner.calls) == 6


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

    assert result.attempt_count == 2
    assert result.engine == "lualatex"
    assert result.had_errors is True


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

    assert result.status == "failed"
    assert result.attempt_count == 4
    assert _call_sequence(runner) == [
        ("pdflatex", "main.tex"),
        ("lualatex", "main.tex"),
        ("lualatex", "alternative.tex"),
        ("lualatex", "included.tex"),
    ]


def test_available_engine_without_mappings_is_failed_not_unavailable(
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

    assert result.status == "failed"
    assert result.attempt_count == 4
    assert _call_sequence(runner) == [
        ("pdflatex", "main.tex"),
        ("lualatex", "main.tex"),
        ("lualatex", "alternative.tex"),
        ("lualatex", "included.tex"),
    ]


def test_nonzero_completed_process_can_recover_partial_mappings(tmp_path: Path) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=1, timed_out=False, diagnostic="partial")],
        {0: rb"\newlabel{result}{{2.4}{3}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.status == "available"
    assert result.attempt_count == 1
    assert result.engine == "pdflatex"
    assert result.had_errors is True
    assert result.label_mapping_evidence["result"].origin == "degraded_attempt"
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0].message == (
        "attempt 1 (engine=pdflatex, target=main.tex): partial"
    )


def test_failed_fingerprint_scan_cannot_later_reestablish_freshness(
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

    assert result.status == "available"
    assert result.engine == "lualatex"
    assert result.label_mapping_evidence["result"].origin == "degraded_attempt"


def test_conflicting_aux_definitions_preserve_mapping_but_reject_consistency(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False)],
        {0: b"\\newlabel{shared}{{1}{1}}\n\\newlabel{shared}{{2}{2}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.status == "available"
    assert result.label_to_display_number == {"shared": "1"}
    evidence = result.label_mapping_evidence["shared"]
    assert evidence.definition_count == 2
    assert evidence.internally_consistent is False


def test_attempt_diagnostic_sanitizes_workspace_and_bounds_compiler_text(
    tmp_path: Path,
) -> None:
    class WorkspaceDiagnosticRunner(FakeRunner):
        def __call__(self, **kwargs) -> AuxProcessOutcome:
            outcome = super().__call__(**kwargs)
            if len(self.calls) == 1:
                workspace = self.workspaces[-1]
                return AuxProcessOutcome(
                    return_code=outcome.return_code,
                    timed_out=outcome.timed_out,
                    diagnostic=f"{workspace}/compiler.log " + "x" * 500,
                )
            return outcome

    runner = WorkspaceDiagnosticRunner(
        _failed_outcomes(1) + [AuxProcessOutcome(return_code=0, timed_out=False)],
        {1: rb"\newlabel{result}{{2.4}{3}}"},
    )

    result = compile_aux(
        _source_tree(tmp_path),
        limits=AuxCompilationLimits(max_diagnostic_chars=80),
        runner=runner,
    )

    message = result.diagnostics[0].message
    assert result.status == "available"
    assert result.engine == "lualatex"
    assert "<workspace>/compiler.log" in message
    assert all(str(workspace) not in message for workspace in runner.workspaces)
    prefix = "attempt 1 (engine=pdflatex, target=main.tex): "
    assert message.startswith(prefix)
    assert len(message) <= len(prefix) + 80


def test_attempt_diagnostic_escapes_target_control_characters() -> None:
    message = aux_compiler_module._attempt_diagnostic_message(
        ordinal=1,
        engine="pdflatex",
        relative_target=Path("nested/line\ncolumn\ttab\x1b.tex"),
        message="compiler failed",
    )

    context = message.removesuffix(": compiler failed")
    assert "\n" not in context
    assert "\t" not in context
    assert "\x1b" not in context
    assert r"\n" in context
    assert r"\t" in context
    assert r"\x1b" in context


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

    labels, bibliography = _parse_aux_files(workspace, AuxCompilationLimits())

    assert labels == {"before": "1", "after": "3"}
    assert "fig:8" not in labels
    assert bibliography == {"CP": "CP", "FHS21": "FHS21"}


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

    assert result.status == "available"
    assert result.engine == "pdflatex"
    assert result.attempt_count == 1
    assert result.label_to_display_number == {"before": "1", "after": "3"}
    assert "fig:8" not in result.label_to_display_number
    assert all(
        value not in {"fig:8", "2", "{}{2}{}{}{}"}
        for value in result.label_to_display_number.values()
    )


def test_successful_process_with_only_empty_number_labels_is_not_available(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(
        [AuxProcessOutcome(return_code=0, timed_out=False), *_failed_outcomes(5)],
        {0: rb"\newlabel{fig:8}{{}{1}{}{}{}}"},
    )

    result = compile_aux(_source_tree(tmp_path), runner=runner)

    assert result.status == "failed"
    assert result.attempt_count == 6
    assert result.engine is None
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

    assert result.attempt_count == 2
    assert result.engine == "lualatex"
    assert result.had_errors is True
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
    assert result.engine == "lualatex"
    assert result.label_to_display_number == {"shared": "1"}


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

    assert result.status == "available"
    assert result.attempt_count == 2
    assert result.engine is None
    assert result.label_to_display_number == {"stale": "9.9"}
    evidence = result.label_mapping_evidence["stale"]
    assert evidence.origin == "retained_source"
    assert evidence.engine is None
    assert evidence.attempt_ordinal is None
    assert result.had_errors is True


def test_cancellation_after_first_attempt_stops_fallbacks(tmp_path: Path) -> None:
    cancellation = Event()

    class CancellingRunner(FakeRunner):
        def __call__(self, **kwargs) -> AuxProcessOutcome:
            outcome = super().__call__(**kwargs)
            cancellation.set()
            return outcome

    runner = CancellingRunner(_failed_outcomes(1))

    result = compile_aux(
        _source_tree(tmp_path), runner=runner, cancellation_event=cancellation
    )

    assert result.status == "cancelled"
    assert result.attempt_count == 1
    assert len(runner.calls) == 1


def test_no_candidates_and_prelaunch_cancellation_have_zero_attempts(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert compile_aux(empty, runner=FakeRunner([])).attempt_count == 0
    cancellation = Event()
    cancellation.set()
    result = compile_aux(
        _source_tree(tmp_path),
        runner=FakeRunner([]),
        cancellation_event=cancellation,
    )
    assert result.attempt_count == 0
    assert result.status == "cancelled"
    assert result.engine is None


def test_invalid_or_symlinked_source_never_reaches_runner(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    (source / "unsafe").symlink_to(source / "included.tex")
    runner = FakeRunner([])

    result = compile_aux(source, runner=runner)

    assert result.status == "failed"
    assert result.diagnostics[0].code == "aux_input_invalid"
    assert result.attempt_count == 0
    assert result.engine is None
    assert runner.calls == []


def test_all_resource_limited_attempts_have_typed_terminal_status(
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

    assert result.status == "resource_limited"
    assert result.attempt_count == 6
    assert result.had_errors is True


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

    assert result.status == "resource_limited"
    assert result.attempt_count == 0
    assert result.diagnostics[0].code == "aux_compile_targets_resource_limited"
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

    assert result.status == "failed"
    assert result.attempt_count == 0
    assert result.diagnostics[0].code == "aux_configuration_invalid"
    assert runner.calls == []


@pytest.mark.parametrize("attempt_count", [True, -1, 1.5])
def test_aux_result_rejects_non_strict_attempt_counts(attempt_count: object) -> None:
    with pytest.raises((TypeError, ValueError), match="attempt count"):
        AuxCompilationResult(status="failed", attempt_count=attempt_count)  # type: ignore[arg-type]


def test_aux_result_rejects_engine_without_available_attempt() -> None:
    with pytest.raises(ValueError, match="engine"):
        AuxCompilationResult(status="failed", attempt_count=1, engine="pdflatex")


def test_aux_result_rejects_available_status_without_mappings() -> None:
    with pytest.raises(ValueError, match="available AUX status"):
        AuxCompilationResult(status="available", attempt_count=1)


def test_aux_result_rejects_engine_with_available_empty_mappings() -> None:
    with pytest.raises(ValueError, match="available AUX status"):
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="pdflatex",
        )


def test_aux_result_rejects_mappings_without_available_status() -> None:
    with pytest.raises(ValueError, match="available AUX status"):
        AuxCompilationResult(
            status="failed",
            attempt_count=1,
            label_to_display_number={"result": "1"},
        )


@pytest.mark.parametrize(
    ("labels", "bibliography"),
    [
        ({"result": ""}, {}),
        ({}, {"": "1"}),
        ({}, {"key": ""}),
    ],
)
def test_aux_result_rejects_mapping_entries_without_usable_values(
    labels: dict[str, str],
    bibliography: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            label_to_display_number=labels,
            bibliography_key_to_marker=bibliography,
        )


def test_aux_result_owns_immutable_mapping_and_metadata_snapshots() -> None:
    labels = {"result": "1"}
    label_evidence = {
        "result": AuxLabelMappingEvidence(
            source_label="result",
            display_number="1",
            origin="fresh_success",
            aux_file="main.aux",
            compile_target="main.tex",
            engine="pdflatex",
            attempt_ordinal=1,
        )
    }
    bibliography = {"source": "7"}
    metadata: dict[str, object] = {"profile": "original"}
    result = AuxCompilationResult(
        status="available",
        attempt_count=1,
        label_to_display_number=labels,
        label_mapping_evidence=label_evidence,
        bibliography_key_to_marker=bibliography,
        metadata=metadata,
    )

    labels["result"] = "changed"
    labels["later"] = "2"
    label_evidence.clear()
    bibliography.clear()
    metadata["profile"] = "changed"
    metadata["later"] = True

    assert dict(result.label_to_display_number) == {"result": "1"}
    assert set(result.label_mapping_evidence) == {"result"}
    assert dict(result.bibliography_key_to_marker) == {"source": "7"}
    assert dict(result.metadata) == {"profile": "original"}
    assert result.mappings_available is True
    assert AuxCompilationSummary.from_result(result).available is True
    for mapping in (
        result.label_to_display_number,
        result.label_mapping_evidence,
        result.bibliography_key_to_marker,
        result.metadata,
    ):
        with pytest.raises(TypeError):
            operator.setitem(mapping, "new", "value")


@pytest.mark.parametrize(
    "fixture_name",
    [
        "all-engines-fail",
        "three-root-failure",
        "bibliography-fallback",
        "second-engine-success",
        "second-root-success",
    ],
)
def test_tracked_synthetic_historical_attempt_postures(fixture_name: str) -> None:
    fixture = POSTURE_FIXTURES / fixture_name
    expected = json.loads((fixture / "expected.json").read_text(encoding="utf-8"))
    attempt_count = int(expected["attempts"])
    success_index = attempt_count - 1 if expected["available"] else None
    outcomes = [
        AuxProcessOutcome(
            return_code=0 if index == success_index else 1,
            timed_out=False,
        )
        for index in range(attempt_count)
    ]
    aux_by_call = (
        {success_index: rb"\bibcite{SYNTHETIC_SOURCE}{1}"}
        if success_index is not None
        else None
    )

    result = compile_aux(
        fixture / "source",
        runner=FakeRunner(outcomes, aux_by_call),
    )

    assert {
        "available": result.mappings_available,
        "engine": result.engine,
        "attempts": result.attempt_count,
        "had_errors": result.had_errors,
    } == expected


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


def test_runner_exception_is_contained_once_by_outer_extractor(
    tmp_path: Path,
) -> None:
    workspaces: list[Path] = []

    def crashing_runner(**kwargs):
        workspaces.append(Path(kwargs["environment"]["HOME"]))
        raise RuntimeError("simulated cancellation")

    result = extract_tex_directory(
        _source_tree(tmp_path),
        aux_compiler=partial(
            compile_aux,
            timeout_seconds=5,
            runner=crashing_runner,
        ),
    )

    assert result.status == "available"
    assert result.aux.status == "failed"
    assert result.aux.attempt_count == 0
    assert result.aux.had_errors is True
    assert result.aux.diagnostics[0].code == "aux_compiler_contract_failure"
    assert len(workspaces) == 1
    assert all(not workspace.exists() for workspace in workspaces)
