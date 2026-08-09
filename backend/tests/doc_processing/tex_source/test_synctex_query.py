from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import sys
from threading import Event

import pytest

from doc_processing.tex_source.contracts import TexSourceSpan
from doc_processing.tex_source.compiler_session import _TexCompilerCancelled
from doc_processing.tex_source.synctex import (
    MAX_COMPILED_PAGE_HINTS,
    SynctexLimits,
    SynctexProcessOutcome,
    SynctexSourceQuery,
    _default_runner,
    query_synctex_page_hints,
)


def _span(source_file: str, line_start: int, line_end: int) -> TexSourceSpan:
    return TexSourceSpan(
        source_file=source_file,
        char_start=0,
        char_end=1,
        line_start=line_start,
        line_end=line_end,
    )


class _Runner:
    def __init__(
        self,
        *,
        pages_by_line: Mapping[int, str] | None = None,
        failed_engines: set[str] | None = None,
        pdf_bytes: int = 3,
        synctex_bytes: int = 3,
        cancellation_event: Event | None = None,
        cancel_after_queries: int | None = None,
        query_unavailable: bool = False,
        compile_return_code: int = 0,
        cancel_during_compile: bool = False,
        query_timed_out: bool = False,
        query_resource_limit: str | None = None,
    ) -> None:
        self.pages_by_line = pages_by_line or {}
        self.failed_engines = failed_engines or set()
        self.pdf_bytes = pdf_bytes
        self.synctex_bytes = synctex_bytes
        self.cancellation_event = cancellation_event
        self.cancel_after_queries = cancel_after_queries
        self.query_unavailable = query_unavailable
        self.compile_return_code = compile_return_code
        self.cancel_during_compile = cancel_during_compile
        self.query_timed_out = query_timed_out
        self.query_resource_limit = query_resource_limit
        self.calls: list[tuple[tuple[str, ...], Path, int]] = []
        self.workspaces: list[Path] = []
        self.query_count = 0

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
    ) -> SynctexProcessOutcome:
        del timeout_seconds, termination_grace_seconds, cancellation_event
        args_tuple = tuple(args)
        self.calls.append((args_tuple, cwd, max_output_bytes))
        self.workspaces.append(Path(environment["HOME"]))
        if args_tuple[0] in {"pdflatex", "lualatex"}:
            target = cwd / args_tuple[-1]
            if "-draftmode" in args_tuple:
                recorder_lines = [f"PWD {cwd}", f"INPUT {target.name}"]
                nested = cwd / "sections" / "results.tex"
                if nested.is_file():
                    recorder_lines.append("INPUT sections/results.tex")
                target.with_suffix(".fls").write_text(
                    "\n".join(recorder_lines) + "\n", encoding="utf-8"
                )
                return SynctexProcessOutcome(return_code=0, timed_out=False)
            if self.cancel_during_compile:
                if self.cancellation_event is not None:
                    self.cancellation_event.set()
                return SynctexProcessOutcome(
                    return_code=None,
                    timed_out=False,
                    cancelled=True,
                )
            if args_tuple[0] in self.failed_engines:
                return SynctexProcessOutcome(return_code=1, timed_out=False)
            target.with_suffix(".pdf").write_bytes(b"p" * self.pdf_bytes)
            target.with_suffix(".synctex.gz").write_bytes(b"s" * self.synctex_bytes)
            recorder_lines = [f"PWD {cwd}", f"INPUT {target.name}"]
            nested = cwd / "sections" / "results.tex"
            if nested.is_file():
                recorder_lines.append("INPUT sections/results.tex")
            target.with_suffix(".fls").write_text(
                "\n".join(recorder_lines) + "\n", encoding="utf-8"
            )
            return SynctexProcessOutcome(
                return_code=self.compile_return_code,
                timed_out=False,
            )

        self.query_count += 1
        if (
            self.cancel_after_queries is not None
            and self.query_count >= self.cancel_after_queries
            and self.cancellation_event is not None
        ):
            self.cancellation_event.set()
        if self.query_unavailable:
            return SynctexProcessOutcome(
                return_code=None,
                timed_out=False,
                runtime_unavailable=True,
            )
        if self.query_timed_out or self.query_resource_limit is not None:
            return SynctexProcessOutcome(
                return_code=None,
                timed_out=self.query_timed_out,
                resource_limit=self.query_resource_limit,
            )
        line = int(args_tuple[3].split(":", 1)[0])
        return SynctexProcessOutcome(
            return_code=0,
            timed_out=False,
            output=self.pages_by_line.get(line, ""),
        )


def _source_tree(tmp_path: Path) -> Path:
    source_root = tmp_path / "input"
    (source_root / "sections").mkdir(parents=True)
    (source_root / "paper.tex").write_text(
        "\\input{sections/results}\n", encoding="utf-8"
    )
    (source_root / "sections" / "results.tex").write_text(
        "statement\nproof\n", encoding="utf-8"
    )
    return source_root


def test_queries_statement_and_proof_spans_into_zero_based_pages(
    tmp_path: Path,
) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(
        pages_by_line={
            10: "SyncTeX result begin\nPage:2\nSyncTeX result end\n",
            12: "Page:4\n",
            14: "Page:3\nPage:2\n",
            20: "Page:7\n",
        }
    )

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("sections/results.tex", 10, 14)),
        ),
        proof_queries=(
            SynctexSourceQuery("proof-1", _span("sections/results.tex", 20, 20)),
        ),
        runner=runner,
    )

    assert hints.statement_page_indices == {"statement-1": (1, 2, 3)}
    assert hints.proof_page_indices == {"proof-1": (6,)}
    query_inputs = [call[0][3] for call in runner.calls if call[0][0] == "synctex"]
    assert query_inputs == [
        "10:1:sections/results.tex",
        "12:1:sections/results.tex",
        "14:1:sections/results.tex",
        "20:1:sections/results.tex",
    ]


def test_page_records_are_malformed_filtered_sorted_unique_and_bounded(
    tmp_path: Path,
) -> None:
    source_root = _source_tree(tmp_path)
    records = ["Page:0", "Page:-3", "Page:not-a-number", "Page:100001"]
    records.append(f"Page:{'9' * 10_000}")
    records.extend(f"Page:{page}" for page in range(12, 0, -1))
    records.extend(("Page:3", "Page:3"))
    runner = _Runner(pages_by_line={1: "\n".join(records)})

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 1)),
        ),
        runner=runner,
    )

    pages = hints.statement_page_indices["statement-1"]
    assert pages == tuple(range(MAX_COMPILED_PAGE_HINTS))


def test_final_pass_is_non_draft_and_falls_back_to_lualatex(tmp_path: Path) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(pages_by_line={1: "Page:1\n"}, failed_engines={"pdflatex"})

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 1)),
        ),
        runner=runner,
    )

    compiler_calls = [
        call[0]
        for call in runner.calls
        if call[0][0] != "synctex" and "-draftmode" not in call[0]
    ]
    assert [call[0] for call in compiler_calls] == ["pdflatex", "lualatex"]
    assert all("-draftmode" not in call for call in compiler_calls)
    assert hints.statement_page_indices == {"statement-1": (0,)}


def test_useful_nonzero_final_pass_artifacts_remain_queryable(tmp_path: Path) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(pages_by_line={1: "Page:2\n"}, compile_return_code=1)

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 1)),
        ),
        runner=runner,
    )

    assert hints.statement_page_indices == {"statement-1": (1,)}
    assert (
        len(
            [
                call
                for call in runner.calls
                if call[0][0] != "synctex" and "-draftmode" not in call[0]
            ]
        )
        == 2
    )


def test_oversized_artifacts_skip_queries_and_workspace_is_removed(
    tmp_path: Path,
) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(pdf_bytes=5)

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 1)),
        ),
        runner=runner,
        limits=SynctexLimits(max_pdf_bytes=4),
    )

    assert hints.statement_page_indices == {}
    assert runner.query_count == 0
    assert (
        len(
            [
                call
                for call in runner.calls
                if call[0][0] != "synctex" and "-draftmode" not in call[0]
            ]
        )
        == 2
    )
    assert runner.workspaces
    assert all(not workspace.exists() for workspace in runner.workspaces)
    assert not (source_root / "paper.pdf").exists()
    assert not (source_root / "paper.synctex.gz").exists()


def test_cancellation_discards_partial_hints_and_launches_no_later_queries(
    tmp_path: Path,
) -> None:
    source_root = _source_tree(tmp_path)
    cancelled = Event()
    runner = _Runner(
        pages_by_line={1: "Page:2\n", 2: "Page:3\n"},
        cancellation_event=cancelled,
        cancel_after_queries=1,
    )

    with pytest.raises(_TexCompilerCancelled):
        query_synctex_page_hints(
            source_root=source_root,
            selected_root="paper.tex",
            statement_queries=(
                SynctexSourceQuery("statement-1", _span("paper.tex", 1, 2)),
            ),
            runner=runner,
            cancellation_event=cancelled,
        )

    assert runner.query_count == 1
    assert all(not workspace.exists() for workspace in runner.workspaces)


def test_preobserved_cancellation_raises_without_launching_compiler(
    tmp_path: Path,
) -> None:
    cancelled = Event()
    cancelled.set()
    runner = _Runner()

    with pytest.raises(_TexCompilerCancelled):
        query_synctex_page_hints(
            source_root=_source_tree(tmp_path),
            selected_root="paper.tex",
            statement_queries=(
                SynctexSourceQuery("statement-1", _span("paper.tex", 1, 1)),
            ),
            runner=runner,
            cancellation_event=cancelled,
        )

    assert runner.calls == []
    assert runner.workspaces == []


def test_cancellation_during_final_compile_cleans_up_and_stops_later_work(
    tmp_path: Path,
) -> None:
    source_root = _source_tree(tmp_path)
    cancelled = Event()
    runner = _Runner(
        cancellation_event=cancelled,
        cancel_during_compile=True,
    )

    with pytest.raises(_TexCompilerCancelled):
        query_synctex_page_hints(
            source_root=source_root,
            selected_root="paper.tex",
            statement_queries=(
                SynctexSourceQuery("statement-1", _span("paper.tex", 1, 1)),
            ),
            runner=runner,
            cancellation_event=cancelled,
        )

    assert [call[0][0] for call in runner.calls if "-draftmode" not in call[0]] == [
        "pdflatex"
    ]
    assert runner.query_count == 0
    assert runner.workspaces
    assert all(not workspace.exists() for workspace in runner.workspaces)


def test_total_query_count_is_bounded(tmp_path: Path) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(pages_by_line={1: "Page:1\n", 2: "Page:2\n", 3: "Page:3\n"})

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 3)),
        ),
        runner=runner,
        limits=SynctexLimits(max_queries=2),
    )

    assert runner.query_count == 2
    assert hints.statement_page_indices == {"statement-1": (0, 1)}


def test_unavailable_synctex_cli_is_an_empty_optional_result(tmp_path: Path) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(query_unavailable=True)

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 1)),
        ),
        runner=runner,
    )

    assert hints.statement_page_indices == {}
    assert hints.proof_page_indices == {}
    assert runner.query_count == 1
    assert all(not workspace.exists() for workspace in runner.workspaces)


def test_query_timeout_aborts_the_optional_document_pass(tmp_path: Path) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(query_timed_out=True)

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 3)),
        ),
        runner=runner,
    )

    assert hints.statement_page_indices == {}
    assert runner.query_count == 1


def test_query_resource_limit_aborts_the_optional_document_pass(
    tmp_path: Path,
) -> None:
    source_root = _source_tree(tmp_path)
    runner = _Runner(query_resource_limit="diagnostic_output_bytes")

    hints = query_synctex_page_hints(
        source_root=source_root,
        selected_root="paper.tex",
        statement_queries=(
            SynctexSourceQuery("statement-1", _span("paper.tex", 1, 3)),
        ),
        runner=runner,
    )

    assert hints.statement_page_indices == {}
    assert runner.query_count == 1


def test_default_runner_stops_a_compile_that_exceeds_workspace_quota(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    outcome = _default_runner(
        args=(
            sys.executable,
            "-c",
            "from pathlib import Path; import time; "
            "Path('large.bin').write_bytes(b'x' * 4096); time.sleep(2)",
        ),
        cwd=workspace,
        environment=os.environ,
        timeout_seconds=5.0,
        termination_grace_seconds=0.1,
        max_output_bytes=1024,
        cancellation_event=None,
        workspace_limit_root=workspace,
        max_workspace_bytes=1024,
        max_workspace_files=10,
    )

    assert outcome.resource_limit == "workspace_bytes"
    assert not outcome.timed_out


def test_no_source_queries_does_not_copy_or_compile(tmp_path: Path) -> None:
    runner = _Runner()

    hints = query_synctex_page_hints(
        source_root=tmp_path / "missing",
        selected_root="paper.tex",
        runner=runner,
    )

    assert hints.statement_page_indices == {}
    assert hints.proof_page_indices == {}
    assert runner.calls == []


@pytest.mark.parametrize("timeout_seconds", [float("nan"), float("inf")])
def test_nonfinite_document_timeout_is_rejected(
    tmp_path: Path,
    timeout_seconds: float,
) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        query_synctex_page_hints(
            source_root=tmp_path,
            selected_root="paper.tex",
            timeout_seconds=timeout_seconds,
        )
