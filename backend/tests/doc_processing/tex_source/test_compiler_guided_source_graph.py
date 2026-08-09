from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Event

import pytest

from doc_processing.tex_source import (
    AuxCompilationLimits,
    AuxProcessOutcome,
    compile_aux,
    extract_tex_directory,
)


class ArtifactRunner:
    def __init__(
        self,
        plans: Sequence[
            tuple[AuxProcessOutcome, str | None, bytes | None, bytes | None]
        ],
    ):
        self.plans = list(plans)
        self.calls: list[tuple[str, str]] = []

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
        del (
            environment,
            timeout_seconds,
            termination_grace_seconds,
            max_output_bytes,
            cancellation_event,
        )
        outcome, recorder, aux, synctex = self.plans.pop(0)
        target = Path(str(args[-1]))
        self.calls.append((str(args[0]), target.as_posix()))
        if recorder is not None:
            (cwd / target.with_suffix(".fls").name).write_text(
                recorder.format(cwd=cwd),
                encoding="utf-8",
            )
        if aux is not None:
            (cwd / target.with_suffix(".aux").name).write_bytes(aux)
        if synctex is not None:
            (cwd / target.with_suffix(".synctex.gz").name).write_bytes(synctex)
        return outcome


def _success(
    recorder: str,
    aux: bytes | None = None,
    synctex: bytes | None = None,
):
    return AuxProcessOutcome(return_code=0, timed_out=False), recorder, aux, synctex


def _failure(recorder: str | None = None, aux: bytes | None = None):
    return AuxProcessOutcome(return_code=1, timed_out=False), recorder, aux, None


def test_successful_attempt_returns_root_ordered_inputs_and_mappings(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{shared}\input{shared}", encoding="utf-8"
    )
    (tmp_path / "shared.tex").write_text("shared", encoding="utf-8")
    runner = ArtifactRunner(
        [
            _success(
                "PWD {cwd}\n"
                "INPUT /usr/share/texlive/texmf-dist/tex/latex/base/article.cls\n"
                "INPUT /usr/share/fonts/system.ttf\n"
                "INPUT main.tex\nINPUT main.aux\n"
                "INPUT ./shared.tex\nINPUT ./shared.tex\n"
                "INPUT shared.tex\nINPUT shared.tex\n",
                rb"\newlabel{result}{{1}{1}}",
                b"bounded synctex fixture",
            )
        ]
    )

    result = compile_aux(tmp_path, runner=runner)

    assert result.traced_root == "main.tex"
    assert result.traced_inputs == ("main.tex", "shared.tex", "shared.tex")
    assert result.label_to_display_number == {"result": "1"}


def test_failed_attempt_cannot_lend_trace_or_mappings_to_success(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(r"\documentclass{article}", encoding="utf-8")
    (tmp_path / "failed.tex").write_text("failed attempt only", encoding="utf-8")
    runner = ArtifactRunner(
        [
            _failure(
                "PWD {cwd}\nINPUT main.tex\nINPUT failed.tex\n",
                rb"\newlabel{failed-only}{{9}{1}}",
            ),
            _success(
                "PWD {cwd}\nINPUT main.tex\n",
                rb"\newlabel{selected}{{2}{1}}",
            ),
        ]
    )

    result = compile_aux(tmp_path, runner=runner)

    assert result.label_to_display_number == {"selected": "2"}
    assert "failed-only" not in result.label_to_display_number
    assert result.traced_root == "main.tex"
    assert result.traced_inputs == ("main.tex",)


def test_pdflatex_dot_prefixed_lookup_rows_preserve_execution_multiplicity(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{./shared}\input{./shared}",
        encoding="utf-8",
    )
    (tmp_path / "shared.tex").write_text("shared", encoding="utf-8")
    runner = ArtifactRunner(
        [_success("PWD {cwd}\nINPUT main.tex\n" + "INPUT ./shared.tex\n" * 6)]
    )

    result = compile_aux(tmp_path, runner=runner)

    assert result.traced_inputs == (
        "main.tex",
        "shared.tex",
        "shared.tex",
    )


@pytest.mark.parametrize(
    "recorder",
    [
        "PWD {cwd}\nINPUT ../escape.tex\n",
        "PWD {cwd}\nINPUT main.tex",
        "PWD /tmp\nINPUT main.tex\n",
        "PWD {cwd}\nINPUT main.tex\nINPUT /tmp/host.tex\n",
        "PWD {cwd}\nINPUT\n",
    ],
)
def test_unsafe_malformed_or_truncated_recorder_never_returns_trace(
    tmp_path: Path,
    recorder: str,
) -> None:
    (tmp_path / "main.tex").write_text(r"\documentclass{article}", encoding="utf-8")
    runner = ArtifactRunner([_success(recorder), *[_failure() for _ in range(5)]])

    result = compile_aux(tmp_path, runner=runner)

    assert result.traced_root is None
    assert result.traced_inputs == ()
    assert set(result.warning_codes) >= {
        "latex_trace_unusable",
        "latex_static_graph_fallback",
    }


def test_oversized_recorder_falls_back_without_a_trace(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(r"\documentclass{article}", encoding="utf-8")
    runner = ArtifactRunner(
        [_success("PWD {cwd}\nINPUT main.tex\n"), *[_failure() for _ in range(5)]]
    )

    result = compile_aux(
        tmp_path,
        runner=runner,
        limits=AuxCompilationLimits(max_recorder_file_bytes=8),
    )

    assert result.traced_root is None
    assert result.traced_inputs == ()
    assert set(result.warning_codes) >= {
        "latex_trace_unusable",
        "latex_static_graph_fallback",
    }


@pytest.mark.parametrize(
    ("limit", "value", "recorder"),
    [
        (
            "max_recorder_events",
            1,
            "PWD {cwd}\nINPUT main.tex\nINPUT nested/deep.tex\n",
        ),
        ("max_recorder_line_bytes", 8, "PWD {cwd}\nINPUT main.tex\n"),
        (
            "max_recorder_path_length",
            8,
            "INPUT main.tex\nINPUT nested/deep.tex\n",
        ),
        (
            "max_recorder_path_depth",
            1,
            "PWD {cwd}\nINPUT main.tex\nINPUT nested/deep.tex\n",
        ),
    ],
)
def test_recorder_limit_families_reject_trace(
    tmp_path: Path,
    limit: str,
    value: int,
    recorder: str,
) -> None:
    (tmp_path / "main.tex").write_text(r"\documentclass{article}", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "deep.tex").write_text("deep", encoding="utf-8")
    runner = ArtifactRunner([_success(recorder), *[_failure() for _ in range(5)]])

    result = compile_aux(
        tmp_path,
        runner=runner,
        limits=AuxCompilationLimits(**{limit: value}),
    )

    assert result.traced_root is None
    assert result.traced_inputs == ()
    assert set(result.warning_codes) >= {
        "latex_trace_unusable",
        "latex_static_graph_fallback",
    }


def test_oversized_synctex_does_not_weaken_traced_source_inputs(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(r"\documentclass{article}", encoding="utf-8")
    result = compile_aux(
        tmp_path,
        runner=ArtifactRunner(
            [_success("PWD {cwd}\nINPUT main.tex\n", synctex=b"0123456789")]
        ),
        limits=AuxCompilationLimits(max_synctex_file_bytes=8),
    )

    assert result.traced_root == "main.tex"
    assert result.traced_inputs == ("main.tex",)


def test_symlinked_recorder_output_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(r"\documentclass{article}", encoding="utf-8")
    calls = 0

    def runner(**kwargs) -> AuxProcessOutcome:
        nonlocal calls
        calls += 1
        if calls == 1:
            cwd = kwargs["cwd"]
            host_recorder = cwd.parent / "host.fls"
            host_recorder.write_text(
                f"PWD {cwd}\nINPUT main.tex\n",
                encoding="utf-8",
            )
            (cwd / "main.fls").symlink_to(host_recorder)
            return AuxProcessOutcome(return_code=0, timed_out=False)
        return AuxProcessOutcome(return_code=1, timed_out=False)

    result = compile_aux(tmp_path, runner=runner)

    assert result.traced_root is None
    assert result.traced_inputs == ()
    assert set(result.warning_codes) >= {
        "latex_trace_unusable",
        "latex_static_graph_fallback",
    }


def test_compiler_selected_main_outranks_documentclass_preamble_and_excludes_backup(
    tmp_path: Path,
) -> None:
    (tmp_path / "preamble.tex").write_text(
        r"\documentclass{article}\newtheorem{result}{Result}", encoding="utf-8"
    )
    (tmp_path / "main.tex").write_text(
        r"\input{preamble}\input{body}", encoding="utf-8"
    )
    (tmp_path / "body.tex").write_text(
        r"\begin{result}Executed.\end{result}", encoding="utf-8"
    )
    (tmp_path / "paper-backup.tex").write_text(
        r"\documentclass{article}\begin{theorem}Backup.\end{theorem}",
        encoding="utf-8",
    )
    runner = ArtifactRunner(
        [_success("PWD {cwd}\nINPUT main.tex\nINPUT preamble.tex\nINPUT body.tex\n")]
    )

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda root: compile_aux(root, runner=runner),
    )

    assert result.selected_root == "main.tex"
    assert result.source_occurrences == ("main.tex", "preamble.tex", "body.tex")
    assert result.reachable_files == ("main.tex", "preamble.tex", "body.tex")
    assert [statement.raw_tex for statement in result.statements] == ["Executed."]


def test_manuscript_candidate_outranks_sample_and_template_roots(
    tmp_path: Path,
) -> None:
    for name, statement in (
        ("aos_sample.tex", "Sample contaminant."),
        ("aos_submission.tex", "Executed submission."),
        ("template.tex", "Template contaminant."),
    ):
        (tmp_path / name).write_text(
            rf"\documentclass{{article}}\begin{{theorem}}{statement}\end{{theorem}}",
            encoding="utf-8",
        )
    runner = ArtifactRunner([_success("PWD {cwd}\nINPUT aos_submission.tex\n")])

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda root: compile_aux(root, runner=runner),
    )

    assert result.compilation.traced_root == "aos_submission.tex"
    assert result.compilation.traced_inputs == ("aos_submission.tex",)
    assert result.selected_root == "aos_submission.tex"
    assert result.reachable_files == ("aos_submission.tex",)
    assert [statement.raw_tex for statement in result.statements] == [
        "Executed submission."
    ]
    assert runner.calls == [("pdflatex", "aos_submission.tex")]


def test_repeated_compiler_inputs_retain_distinct_document_occurrences(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{shared}\input{shared}", encoding="utf-8"
    )
    (tmp_path / "shared.tex").write_text(
        r"\begin{theorem}Repeated.\end{theorem}", encoding="utf-8"
    )
    runner = ArtifactRunner(
        [_success("PWD {cwd}\nINPUT main.tex\nINPUT shared.tex\nINPUT shared.tex\n")]
    )

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda root: compile_aux(root, runner=runner),
    )

    assert result.source_occurrences == ("main.tex", "shared.tex", "shared.tex")
    assert [item.raw_tex for item in result.statements] == ["Repeated.", "Repeated."]
    assert [item.document_position.source_occurrence for item in result.statements] == [
        0,
        1,
    ]


def test_unrepresentable_trace_keeps_reachability_but_withholds_positions(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\dynamicinput", encoding="utf-8"
    )
    (tmp_path / "dynamic.tex").write_text(
        r"\begin{theorem}\label{dynamic}Dynamic.\end{theorem}"
        r"\begin{proof}See \ref{dynamic}.\end{proof}",
        encoding="utf-8",
    )
    runner = ArtifactRunner(
        [_success("PWD {cwd}\nINPUT main.tex\nINPUT dynamic.tex\n")]
    )

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda root: compile_aux(root, runner=runner),
    )

    assert result.reachable_files == ("main.tex", "dynamic.tex")
    assert [statement.raw_tex for statement in result.statements] == [
        r"\label{dynamic}Dynamic."
    ]
    assert result.statements[0].document_position is None
    assert result.proof_candidates
    assert all(proof.document_position is None for proof in result.proof_candidates)
    assert result.reference_mentions
    assert all(
        mention.document_position is None for mention in result.reference_mentions
    )
    assert all(target.document_position is None for target in result.reference_targets)


@pytest.mark.parametrize("macro", ["ifstr", "ifentrytype", "iftoggle", "ifff"])
def test_if_prefixed_macros_do_not_suppress_later_static_inputs(
    tmp_path: Path,
    macro: str,
) -> None:
    (tmp_path / "main.tex").write_text(
        rf"\documentclass{{article}}\{macro}\input{{body}}", encoding="utf-8"
    )
    (tmp_path / "body.tex").write_text(
        r"\begin{theorem}Visible.\end{theorem}", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)

    assert [statement.raw_tex for statement in result.statements] == ["Visible."]


def test_literal_false_branch_is_pruned_but_dynamic_primitive_only_warns(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}"
        r"\iffalse\input{hidden}\fi"
        r"\ifnum\count0=0\input{visible}",
        encoding="utf-8",
    )
    (tmp_path / "hidden.tex").write_text(
        r"\begin{theorem}Hidden.\end{theorem}", encoding="utf-8"
    )
    (tmp_path / "visible.tex").write_text(
        r"\begin{theorem}Visible.\end{theorem}", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)

    assert result.reachable_files == ("main.tex", "visible.tex")
    assert [statement.raw_tex for statement in result.statements] == ["Visible."]
    assert {diagnostic.code for diagnostic in result.diagnostics} >= {
        "dependency_conditional_path",
        "dependency_conditional_uncertain",
    }


def test_newif_declared_conditional_warns_without_pruning(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\newif\ifdraft\ifdraft\input{body}\fi",
        encoding="utf-8",
    )
    (tmp_path / "body.tex").write_text(
        r"\begin{theorem}Uncertain but retained.\end{theorem}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)

    assert [statement.raw_tex for statement in result.statements] == [
        "Uncertain but retained."
    ]
    assert {diagnostic.code for diagnostic in result.diagnostics} >= {
        "dependency_conditional_uncertain"
    }


def test_compiler_confirmed_input_overrides_literal_inactive_claim(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\iffalse\input{body}\fi", encoding="utf-8"
    )
    (tmp_path / "body.tex").write_text(
        r"\begin{theorem}Executed.\end{theorem}", encoding="utf-8"
    )
    runner = ArtifactRunner([_success("PWD {cwd}\nINPUT main.tex\nINPUT body.tex\n")])

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda root: compile_aux(root, runner=runner),
    )

    assert result.source_occurrences == ("main.tex", "body.tex")
    assert [statement.raw_tex for statement in result.statements] == ["Executed."]
    assert {diagnostic.code for diagnostic in result.diagnostics} >= {
        "compiler_overrode_inactive_dependency"
    }
