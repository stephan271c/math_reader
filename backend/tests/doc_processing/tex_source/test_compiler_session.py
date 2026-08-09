from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Event
from typing import Literal

import pytest

from doc_processing.layout.artifacts.bbox_index import OcrPageMarkdownSpan
from doc_processing.reconciliation import reconcile_statements
from doc_processing.tex_source import TexExtractionResult, extract_tex_directory
from doc_processing.tex_source import compiler_session as compiler_session_module
from doc_processing.tex_source.aux_compiler import AuxProcessOutcome
from doc_processing.tex_source.compiler_session import (
    _TexCompilerCancelled,
    open_tex_compiler_session,
)
from doc_processing.tex_source.contracts import TexSourceSpan
from doc_processing.tex_source.synctex import SynctexSourceQuery


_INTEGRATED_STATEMENT_SOURCE = (
    r"Every retained compiler theorem has enough stable visible matching words; "
    r"see Theorem~\ref{thm:session}."
)
_INTEGRATED_STATEMENT_MARKDOWN = (
    "Every retained compiler theorem has enough stable visible matching words; "
    "see Theorem 7."
)
_INTEGRATED_PROOF = (
    "The retained compiler proof has enough stable visible matching words for "
    "reconciliation."
)
_IntegratedFailure = Literal[
    "synctex_unavailable",
    "malformed_query",
    "query_timeout",
    "query_resource_limit",
    "unusable_artifacts",
]


def _span(source_file: str) -> TexSourceSpan:
    return TexSourceSpan(
        source_file=source_file,
        char_start=0,
        char_end=1,
        line_start=1,
        line_end=1,
    )


class _SessionRunner:
    def __init__(
        self,
        *,
        warm_return_codes: Mapping[str, int] | None = None,
        warm_recorders: Mapping[str, str | None] | None = None,
        final_return_codes: Mapping[str, int] | None = None,
        final_recorders: Mapping[str, str | None] | None = None,
        write_final_artifacts: bool = True,
        cancel_query: bool = False,
    ) -> None:
        self.warm_return_codes = dict(warm_return_codes or {})
        self.warm_recorders = dict(warm_recorders or {})
        self.final_return_codes = dict(final_return_codes or {})
        self.final_recorders = dict(final_recorders or {})
        self.write_final_artifacts = write_final_artifacts
        self.cancel_query = cancel_query
        self.calls: list[tuple[tuple[str, ...], Path, Path]] = []
        self.warm_engines: list[str] = []
        self.final_engines: list[str] = []
        self.workspaces: list[Path] = []

    @staticmethod
    def _write_recorder(
        recorder: Path,
        *,
        cwd: Path,
        engine: str,
        overrides: Mapping[str, str | None],
    ) -> None:
        text = overrides.get(
            engine, f"PWD {cwd}\nINPUT {recorder.with_suffix('.tex').name}\n"
        )
        if text is not None:
            recorder.write_text(text.format(cwd=cwd), encoding="utf-8")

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
        del timeout_seconds, termination_grace_seconds, max_output_bytes
        call = tuple(args)
        workspace = Path(environment["HOME"])
        self.calls.append((call, cwd, workspace))
        self.workspaces.append(workspace)
        if call[0] == "synctex":
            if self.cancel_query:
                assert cancellation_event is not None
                cancellation_event.set()
                return AuxProcessOutcome(
                    return_code=None,
                    timed_out=False,
                    cancelled=True,
                )
            return AuxProcessOutcome(
                return_code=0,
                timed_out=False,
                diagnostic="Page:3\n",
            )

        target = cwd / call[-1]
        recorder = target.with_suffix(".fls")
        if "-draftmode" in call:
            engine = call[0]
            self.warm_engines.append(engine)
            target.with_suffix(".aux").write_text(
                r"\newlabel{thm:one}{{7}{1}}" + "\n",
                encoding="utf-8",
            )
            self._write_recorder(
                recorder,
                cwd=cwd,
                engine=engine,
                overrides=self.warm_recorders,
            )
            return AuxProcessOutcome(
                return_code=self.warm_return_codes.get(engine, 0),
                timed_out=False,
            )

        assert target.with_suffix(".aux").exists()
        engine = call[0]
        self.final_engines.append(engine)
        if self.write_final_artifacts:
            target.with_suffix(".pdf").write_bytes(f"pdf-{engine}".encode())
            target.with_suffix(".synctex.gz").write_bytes(f"synctex-{engine}".encode())
        self._write_recorder(
            recorder,
            cwd=cwd,
            engine=engine,
            overrides=self.final_recorders,
        )
        return AuxProcessOutcome(
            return_code=self.final_return_codes.get(engine, 0),
            timed_out=False,
        )


class _IntegratedCompilerRunner:
    """Tiny runner for one integration-path synthetic extraction fixture."""

    def __init__(self, failure: _IntegratedFailure | None = None) -> None:
        self.failure = failure
        self.calls: list[
            tuple[tuple[str, ...], Path, Path | None, int | None, int | None]
        ] = []
        self.warm_engines: list[str] = []
        self.final_engines: list[str] = []
        self.final_aux_seen: list[bool] = []
        self.query_inputs: list[str] = []

    @staticmethod
    def _write_recorder(target: Path, *, final: bool) -> None:
        nested_spelling = "./sections/body.tex" if final else "sections/body.tex"
        target.with_suffix(".fls").write_text(
            f"PWD {target.parent}\nINPUT {target.name}\nINPUT {nested_spelling}\n",
            encoding="utf-8",
        )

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
        workspace_limit_root: Path | None = None,
        max_workspace_bytes: int | None = None,
        max_workspace_files: int | None = None,
    ) -> AuxProcessOutcome:
        del (
            timeout_seconds,
            termination_grace_seconds,
            max_output_bytes,
            cancellation_event,
        )
        call = tuple(args)
        self.calls.append(
            (
                call,
                Path(environment["HOME"]),
                workspace_limit_root,
                max_workspace_bytes,
                max_workspace_files,
            )
        )
        if call[0] == "synctex":
            query_input = call[3]
            self.query_inputs.append(query_input)
            if self.failure == "synctex_unavailable":
                return AuxProcessOutcome(
                    return_code=None,
                    timed_out=False,
                    runtime_unavailable=True,
                )
            if self.failure == "query_timeout":
                return AuxProcessOutcome(return_code=None, timed_out=True)
            if self.failure == "query_resource_limit":
                return AuxProcessOutcome(
                    return_code=None,
                    timed_out=False,
                    resource_limit="diagnostic_output_bytes",
                )
            if self.failure == "malformed_query":
                return AuxProcessOutcome(
                    return_code=0,
                    timed_out=False,
                    diagnostic="malformed SyncTeX output",
                )
            line = int(query_input.split(":", 1)[0])
            return AuxProcessOutcome(
                return_code=0,
                timed_out=False,
                diagnostic="Page:2\n" if line <= 3 else "Page:3\n",
            )

        target = cwd / call[-1]
        engine = call[0]
        if "-draftmode" in call:
            self.warm_engines.append(engine)
            if engine == "pdflatex":
                return AuxProcessOutcome(return_code=1, timed_out=False)
            target.with_suffix(".aux").write_text(
                r"\newlabel{thm:session}{{7}{2}}" + "\n",
                encoding="utf-8",
            )
            self._write_recorder(target, final=False)
            return AuxProcessOutcome(return_code=0, timed_out=False)

        self.final_engines.append(engine)
        self.final_aux_seen.append(
            r"\newlabel{thm:session}{{7}{2}}"
            in target.with_suffix(".aux").read_text(encoding="utf-8")
        )
        self._write_recorder(target, final=True)
        artifact_bytes = b"" if self.failure == "unusable_artifacts" else b"bounded"
        target.with_suffix(".pdf").write_bytes(artifact_bytes)
        target.with_suffix(".synctex.gz").write_bytes(artifact_bytes)
        return AuxProcessOutcome(return_code=0, timed_out=False)


def _source_tree(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "main.tex").write_text(
        r"\documentclass{article}\begin{document}x\end{document}",
        encoding="utf-8",
    )
    return source


def _nested_source_tree(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "doc").mkdir(parents=True)
    (source / "sections").mkdir()
    (source / "doc" / "main.tex").write_text(
        r"\documentclass{article}\input{../sections/body}", encoding="utf-8"
    )
    (source / "sections" / "body.tex").write_text("x", encoding="utf-8")
    return source


def _integrated_source_tree(tmp_path: Path) -> Path:
    source = tmp_path / "integrated-source"
    (source / "sections").mkdir(parents=True)
    (source / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\newtheorem{theorem}{Theorem}\n"
        "\\begin{document}\n"
        "\\input{sections/body}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (source / "sections" / "body.tex").write_text(
        "\\begin{theorem}\n"
        f"\\label{{thm:session}}{_INTEGRATED_STATEMENT_SOURCE}\n"
        "\\end{theorem}\n"
        "\\begin{proof}\n"
        f"{_INTEGRATED_PROOF}\n"
        "\\end{proof}\n",
        encoding="utf-8",
    )
    return source


def _extract_integrated_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    failure: _IntegratedFailure | None = None,
) -> tuple[TexExtractionResult, _IntegratedCompilerRunner]:
    runner = _IntegratedCompilerRunner(failure)
    monkeypatch.setattr(compiler_session_module, "_default_runner", runner)
    extraction = extract_tex_directory(
        _integrated_source_tree(tmp_path),
        compiler_session_enabled=True,
    )
    return extraction, runner


def _paged_markdown(*pages: str) -> tuple[str, tuple[OcrPageMarkdownSpan, ...]]:
    parts: list[str] = []
    spans: list[OcrPageMarkdownSpan] = []
    cursor = 0
    for page_index, page in enumerate(pages):
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(page)
        cursor += len(page)
        spans.append(OcrPageMarkdownSpan(page_index, start, cursor))
    return "".join(parts), tuple(spans)


def _assert_integrated_semantics_and_reconciliation(
    extraction: TexExtractionResult,
    *,
    expect_page_hints: bool,
) -> None:
    [statement] = extraction.statements
    [proof] = extraction.proof_candidates
    assert extraction.selected_root == "main.tex"
    assert extraction.reachable_files == ("main.tex", "sections/body.tex")
    assert extraction.compilation.label_to_display_number == {"thm:session": "7"}
    assert extraction.compilation.traced_root == "main.tex"
    assert extraction.compilation.traced_inputs == (
        "main.tex",
        "sections/body.tex",
    )
    assert statement.display_number == "7"
    assert statement.document_position is not None
    assert proof.document_position is not None
    assert statement.document_position < proof.document_position
    assert proof.ownership.owner_statement_id == statement.tex_id

    [mention] = extraction.reference_mentions
    assert mention.raw_tex == r"\ref{thm:session}"
    assert mention.resolution_status == "linked"
    [target] = [
        row
        for row in extraction.reference_targets
        if row.target_id in mention.target_ids
    ]
    assert target.target_kind == "statement"
    assert target.statement_id == statement.tex_id
    assert target.display_number == "7"

    statement_projection = extraction.statement_display_projections[statement.tex_id]
    proof_projection = extraction.proof_display_projections[proof.proof_id]
    assert statement_projection.status == proof_projection.status == "rendered"
    assert statement_projection.markdown == _INTEGRATED_STATEMENT_MARKDOWN
    assert proof_projection.markdown == _INTEGRATED_PROOF
    matching = extraction.rendered_matching_projection
    assert matching is not None
    matching_statement = matching.statement_text(statement)
    matching_proof = matching.proof_text(proof)
    assert matching_statement.startswith(r"\label{thm:session}Every retained")
    assert matching_statement.endswith("see Theorem~7.")
    assert r"\ref" not in matching_statement
    assert _INTEGRATED_PROOF in matching_proof

    expected_statement_pages = (1,) if expect_page_hints else ()
    expected_proof_pages = (2,) if expect_page_hints else ()
    assert statement.compiled_page_indices == expected_statement_pages
    assert proof.compiled_page_indices == expected_proof_pages
    markdown, page_spans = _paged_markdown(
        "Front matter with unrelated text.",
        _INTEGRATED_STATEMENT_MARKDOWN,
        _INTEGRATED_PROOF,
    )
    reconciliation = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=extraction,
        page_markdown_spans=page_spans,
        collect_matcher_diagnostics=True,
    )

    assert reconciliation.tex_to_final_index == ((0, 0),)
    assert reconciliation.render_admission_decisions[0].status == "usable"
    assert reconciliation.proof_admission_decisions[0].status == "usable"
    assert reconciliation.statements[0]["statement"] == _INTEGRATED_STATEMENT_MARKDOWN
    assert reconciliation.statements[0]["proof"] == _INTEGRATED_PROOF
    assert reconciliation.canonical_proof_decisions[0].origin == "ocr_from_tex"
    assert all(row.accepted for row in reconciliation.source_order_search_decisions)
    if expect_page_hints:
        assert reconciliation.page_hint_search_counts.hinted_searches == 2
        assert reconciliation.page_hint_search_counts.page_window_matches == 2
    else:
        assert reconciliation.page_hint_search_counts.hinted_searches == 0


def test_integrated_compiler_session_reaches_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, runner = _extract_integrated_session(tmp_path, monkeypatch)

    _assert_integrated_semantics_and_reconciliation(
        extraction,
        expect_page_hints=True,
    )
    assert runner.warm_engines == ["pdflatex", "lualatex"]
    assert runner.final_engines == ["lualatex"]
    assert runner.final_aux_seen == [True]
    assert runner.query_inputs
    assert all(value.endswith(":./sections/body.tex") for value in runner.query_inputs)
    [workspace] = {workspace for _, workspace, _, _, _ in runner.calls}
    assert not workspace.exists()

    draft_calls = [row for row in runner.calls if "-draftmode" in row[0]]
    final_calls = [
        row
        for row in runner.calls
        if row[0][0] != "synctex" and "-draftmode" not in row[0]
    ]
    query_calls = [row for row in runner.calls if row[0][0] == "synctex"]
    assert draft_calls and final_calls and query_calls
    assert all("-synctex=1" not in row[0] for row in draft_calls)
    assert all(
        row[2] is not None and row[3] is not None and row[4] is not None
        for row in final_calls
    )
    assert all(row[2:] == (None, None, None) for row in query_calls)


@pytest.mark.parametrize(
    "failure",
    [
        "synctex_unavailable",
        "malformed_query",
        "query_timeout",
        "query_resource_limit",
        "unusable_artifacts",
    ],
)
def test_integrated_page_hint_failures_preserve_semantic_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: _IntegratedFailure,
) -> None:
    extraction, runner = _extract_integrated_session(
        tmp_path,
        monkeypatch,
        failure=failure,
    )

    _assert_integrated_semantics_and_reconciliation(
        extraction,
        expect_page_hints=False,
    )
    assert runner.final_aux_seen and all(runner.final_aux_seen)
    if failure == "unusable_artifacts":
        assert runner.query_inputs == []
    else:
        assert runner.query_inputs
    [workspace] = {workspace for _, workspace, _, _, _ in runner.calls}
    assert not workspace.exists()


def test_prelaunch_cancellation_creates_no_workspace_or_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = Event()
    cancelled.set()
    runner = _SessionRunner()

    def forbidden_temporary_directory(*args, **kwargs):
        raise AssertionError("pre-cancelled session created a workspace")

    monkeypatch.setattr(
        compiler_session_module.tempfile,
        "TemporaryDirectory",
        forbidden_temporary_directory,
    )

    with pytest.raises(_TexCompilerCancelled):
        with open_tex_compiler_session(
            _source_tree(tmp_path),
            runner=runner,
            cancellation_event=cancelled,
        ):
            pass

    assert runner.calls == []


def test_last_candidate_cancellation_does_not_fall_through_to_static_artifacts(
    tmp_path: Path,
) -> None:
    source = _source_tree(tmp_path)
    (source / "main.aux").write_text(
        r"\newlabel{static:label}{{99}{1}}" + "\n",
        encoding="utf-8",
    )
    runner = _SessionRunner(warm_return_codes={"pdflatex": 1})
    original_call = runner.__call__

    def cancel_last_candidate(**kwargs):
        outcome = original_call(**kwargs)
        args = tuple(kwargs["args"])
        if args[0] == "lualatex" and "-draftmode" in args:
            return AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                cancelled=True,
            )
        return outcome

    with pytest.raises(_TexCompilerCancelled):
        with open_tex_compiler_session(source, runner=cancel_last_candidate):
            pass

    assert runner.warm_engines == ["pdflatex", "lualatex"]
    assert runner.workspaces
    assert all(not workspace.exists() for workspace in runner.workspaces)


def test_retained_session_keeps_aux_state_for_final_pass_and_cleans_once(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner()

    with open_tex_compiler_session(_source_tree(tmp_path), runner=runner) as session:
        assert session.compilation_artifacts.label_to_display_number == {"thm:one": "7"}
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )
        [workspace] = set(runner.workspaces)
        assert workspace.exists()

    assert hints.statement_page_indices == {"statement-1": (2,)}
    assert not workspace.exists()
    assert all(
        "-synctex=1" not in call for call, _, _ in runner.calls if "-draftmode" in call
    )


def test_successful_second_engine_beats_first_engine_partial_artifacts(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner(final_return_codes={"pdflatex": 1, "lualatex": 0})

    with open_tex_compiler_session(_source_tree(tmp_path), runner=runner) as session:
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )

    assert runner.final_engines == ["pdflatex", "lualatex"]
    assert hints.statement_page_indices == {"statement-1": (2,)}


def test_first_bounded_partial_is_restored_when_both_engines_fail(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner(final_return_codes={"pdflatex": 1, "lualatex": 1})

    with open_tex_compiler_session(_source_tree(tmp_path), runner=runner) as session:
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )

    assert runner.final_engines == ["pdflatex", "lualatex"]
    assert hints.statement_page_indices == {"statement-1": (2,)}


def test_successful_warm_engine_is_preferred_without_usable_recorder(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner(
        warm_return_codes={"pdflatex": 1, "lualatex": 0},
        warm_recorders={"lualatex": "malformed recorder"},
    )

    with open_tex_compiler_session(_source_tree(tmp_path), runner=runner) as session:
        assert session.compilation_artifacts.label_to_display_number == {"thm:one": "7"}
        assert session.compilation_artifacts.traced_root is None
        assert session.compilation_artifacts.traced_inputs == ()
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )

    assert runner.warm_engines == ["pdflatex", "lualatex"]
    assert runner.final_engines == ["lualatex"]
    assert hints.statement_page_indices == {"statement-1": (2,)}


def test_preferred_engine_keeps_its_final_deadline_opportunity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(compiler_session_module.time, "monotonic", lambda: clock[0])
    runner = _SessionRunner(
        warm_return_codes={"pdflatex": 1, "lualatex": 0},
        warm_recorders={"lualatex": None},
        final_return_codes={"pdflatex": 1, "lualatex": 0},
    )

    with open_tex_compiler_session(_source_tree(tmp_path), runner=runner) as session:
        original_call = runner.__call__

        def deadline_consuming_call(**kwargs):
            outcome = original_call(**kwargs)
            args = tuple(kwargs["args"])
            if args[0] == "pdflatex" and "-draftmode" not in args:
                clock[0] = 21.0
            return outcome

        session._runner = deadline_consuming_call
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )

    assert runner.final_engines == ["lualatex"]
    assert hints.statement_page_indices == {"statement-1": (2,)}


def test_only_successful_final_attempt_spelling_reaches_synctex(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner(
        final_return_codes={"pdflatex": 1, "lualatex": 0},
        warm_recorders={
            "pdflatex": (
                "PWD {cwd}\nINPUT main.tex\nINPUT ../sections/../sections/body.tex\n"
            )
        },
        final_recorders={
            "pdflatex": ("PWD {cwd}\nINPUT main.tex\nINPUT ../sections/body.tex\n"),
            "lualatex": ("PWD {cwd}\nINPUT main.tex\nINPUT ../sections/./body.tex\n"),
        },
    )

    with open_tex_compiler_session(
        _nested_source_tree(tmp_path), runner=runner
    ) as session:
        hints = session.query_page_hints(
            selected_root="doc/main.tex",
            statement_queries=(
                SynctexSourceQuery("statement-1", _span("sections/body.tex")),
            ),
            proof_queries=(),
        )

    query_calls = [call for call, _, _ in runner.calls if call[0] == "synctex"]
    assert [call[3] for call in query_calls] == ["1:1:../sections/./body.tex"]
    assert hints.statement_page_indices == {"statement-1": (2,)}


def test_successful_final_attempt_does_not_reuse_warm_spelling(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner(
        warm_recorders={
            "pdflatex": ("PWD {cwd}\nINPUT main.tex\nINPUT ../sections/body.tex\n")
        },
        final_recorders={"pdflatex": "malformed recorder"},
    )

    with open_tex_compiler_session(
        _nested_source_tree(tmp_path), runner=runner
    ) as session:
        hints = session.query_page_hints(
            selected_root="doc/main.tex",
            statement_queries=(
                SynctexSourceQuery("statement-1", _span("sections/body.tex")),
            ),
            proof_queries=(),
        )

    assert [call for call, _, _ in runner.calls if call[0] == "synctex"] == []
    assert hints == hints.empty()


def test_retained_partial_preserves_its_own_attempt_spelling(tmp_path: Path) -> None:
    runner = _SessionRunner(
        final_return_codes={"pdflatex": 1, "lualatex": 1},
        final_recorders={
            "pdflatex": ("PWD {cwd}\nINPUT main.tex\nINPUT ../sections/body.tex\n"),
            "lualatex": ("PWD {cwd}\nINPUT main.tex\nINPUT ../sections/./body.tex\n"),
        },
    )

    with open_tex_compiler_session(
        _nested_source_tree(tmp_path), runner=runner
    ) as session:
        hints = session.query_page_hints(
            selected_root="doc/main.tex",
            statement_queries=(
                SynctexSourceQuery("statement-1", _span("sections/body.tex")),
            ),
            proof_queries=(),
        )

    query_calls = [call for call, _, _ in runner.calls if call[0] == "synctex"]
    assert [call[3] for call in query_calls] == ["1:1:../sections/body.tex"]
    assert hints.statement_page_indices == {"statement-1": (2,)}


def test_partial_directory_creation_failure_is_best_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source_tree(tmp_path)
    real_mkdir = Path.mkdir

    def fail_partial_directory(path: Path, *args, **kwargs) -> None:
        if path.name == "partial-final":
            raise OSError("simulated partial directory failure")
        real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_partial_directory)
    runner = _SessionRunner(
        final_return_codes={"pdflatex": 1, "lualatex": 1},
    )

    with open_tex_compiler_session(source, runner=runner) as session:
        assert session.compilation_artifacts.label_to_display_number == {"thm:one": "7"}
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )

    assert runner.final_engines == ["pdflatex", "lualatex"]
    assert hints == hints.empty()


@pytest.mark.parametrize("failed_suffix", [".pdf", ".gz"])
def test_partial_artifact_copy_failure_is_best_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_suffix: str,
) -> None:
    real_copy2 = compiler_session_module.shutil.copy2

    def fail_partial_copy(source, destination, *args, **kwargs):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            destination_path.parent.name == "partial-final"
            and source_path.suffix == failed_suffix
        ):
            raise OSError("simulated partial artifact copy failure")
        return real_copy2(source, destination, *args, **kwargs)

    monkeypatch.setattr(compiler_session_module.shutil, "copy2", fail_partial_copy)
    runner = _SessionRunner(
        final_return_codes={"pdflatex": 1, "lualatex": 1},
    )

    with open_tex_compiler_session(_source_tree(tmp_path), runner=runner) as session:
        assert session.compilation_artifacts.label_to_display_number == {"thm:one": "7"}
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )

    assert runner.final_engines == ["pdflatex", "lualatex"]
    assert hints == hints.empty()


@pytest.mark.parametrize(
    ("final_return_codes", "write_final_artifacts"),
    [
        ({}, True),
        ({"pdflatex": 1, "lualatex": 1}, True),
        ({"pdflatex": 1, "lualatex": 1}, False),
    ],
    ids=("successful", "partial", "degraded"),
)
def test_workspace_cleanup_runs_once_for_every_final_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    final_return_codes: Mapping[str, int],
    write_final_artifacts: bool,
) -> None:
    source = _source_tree(tmp_path)
    real_temporary_directory = compiler_session_module.tempfile.TemporaryDirectory
    cleanup_calls: list[Path] = []

    class TrackedTemporaryDirectory:
        def __init__(self, *args, **kwargs) -> None:
            self._directory = real_temporary_directory(*args, **kwargs)
            self.name = self._directory.name

        def cleanup(self) -> None:
            cleanup_calls.append(Path(self.name))
            self._directory.cleanup()

    monkeypatch.setattr(
        compiler_session_module.tempfile,
        "TemporaryDirectory",
        TrackedTemporaryDirectory,
    )
    runner = _SessionRunner(
        final_return_codes=final_return_codes,
        write_final_artifacts=write_final_artifacts,
    )

    with open_tex_compiler_session(source, runner=runner) as session:
        session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(SynctexSourceQuery("statement-1", _span("main.tex")),),
            proof_queries=(),
        )

    assert len(cleanup_calls) == 1
    assert not cleanup_calls[0].exists()


def test_exact_nested_recorder_spelling_reaches_synctex(tmp_path: Path) -> None:
    source = _nested_source_tree(tmp_path)
    runner = _SessionRunner()

    with open_tex_compiler_session(source, runner=runner) as session:
        # Replace the final recorder behavior with the nested spelling understood
        # by the selected root's compiler cwd.
        original_call = runner.__call__

        def nested_call(**kwargs):
            outcome = original_call(**kwargs)
            args = tuple(kwargs["args"])
            if args[0] != "synctex" and "-draftmode" not in args:
                cwd = Path(kwargs["cwd"])
                (cwd / "main.fls").write_text(
                    f"PWD {cwd}\nINPUT main.tex\nINPUT ../sections/body.tex\n",
                    encoding="utf-8",
                )
            return outcome

        session._runner = nested_call
        hints = session.query_page_hints(
            selected_root="doc/main.tex",
            statement_queries=(
                SynctexSourceQuery("statement-1", _span("sections/body.tex")),
            ),
            proof_queries=(),
        )

    query_calls = [call for call, _, _ in runner.calls if call[0] == "synctex"]
    assert [call[3] for call in query_calls] == ["1:1:../sections/body.tex"]
    assert hints.statement_page_indices == {"statement-1": (2,)}


def test_query_cancellation_discards_hints_and_cleans_workspace(
    tmp_path: Path,
) -> None:
    cancelled = Event()
    runner = _SessionRunner(cancel_query=True)

    with pytest.raises(_TexCompilerCancelled):
        with open_tex_compiler_session(
            _source_tree(tmp_path),
            runner=runner,
            cancellation_event=cancelled,
        ) as session:
            session.query_page_hints(
                selected_root="main.tex",
                statement_queries=(
                    SynctexSourceQuery("statement-1", _span("main.tex")),
                ),
                proof_queries=(),
            )

    assert len([call for call, _, _ in runner.calls if call[0] == "synctex"]) == 1
    assert runner.workspaces
    assert all(not workspace.exists() for workspace in runner.workspaces)


def test_last_final_engine_cancellation_does_not_restore_partial_artifacts(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner(final_return_codes={"pdflatex": 1})

    with pytest.raises(_TexCompilerCancelled):
        with open_tex_compiler_session(
            _source_tree(tmp_path), runner=runner
        ) as session:
            original_call = runner.__call__

            def cancel_last_final_engine(**kwargs):
                outcome = original_call(**kwargs)
                args = tuple(kwargs["args"])
                if args[0] == "lualatex" and "-draftmode" not in args:
                    return AuxProcessOutcome(
                        return_code=None,
                        timed_out=False,
                        cancelled=True,
                    )
                return outcome

            session._runner = cancel_last_final_engine
            session.query_page_hints(
                selected_root="main.tex",
                statement_queries=(
                    SynctexSourceQuery("statement-1", _span("main.tex")),
                ),
                proof_queries=(),
            )

    assert runner.final_engines == ["pdflatex", "lualatex"]
    assert [call for call, _, _ in runner.calls if call[0] == "synctex"] == []
    assert all(not workspace.exists() for workspace in runner.workspaces)


def test_last_synctex_query_cancellation_discards_prior_hints(
    tmp_path: Path,
) -> None:
    runner = _SessionRunner()
    query_count = 0

    with pytest.raises(_TexCompilerCancelled):
        with open_tex_compiler_session(
            _source_tree(tmp_path), runner=runner
        ) as session:
            original_call = runner.__call__

            def cancel_second_query(**kwargs):
                nonlocal query_count
                outcome = original_call(**kwargs)
                if tuple(kwargs["args"])[0] == "synctex":
                    query_count += 1
                    if query_count == 2:
                        return AuxProcessOutcome(
                            return_code=None,
                            timed_out=False,
                            cancelled=True,
                        )
                return outcome

            session._runner = cancel_second_query
            session.query_page_hints(
                selected_root="main.tex",
                statement_queries=(
                    SynctexSourceQuery("statement-1", _span("main.tex")),
                    SynctexSourceQuery("statement-2", _span("main.tex")),
                ),
                proof_queries=(),
            )

    assert query_count == 2
    assert all(not workspace.exists() for workspace in runner.workspaces)
