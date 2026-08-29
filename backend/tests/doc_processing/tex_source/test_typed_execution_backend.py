from __future__ import annotations

from pathlib import Path
from threading import Event

import pytest

from doc_processing.tex_source.aux_compiler import AuxProcessOutcome
from doc_processing.tex_source.compiler_execution import (
    TexSynctexArtifact,
    TexSynctexCompilationOutcome,
)
from doc_processing.tex_source.compiler_session import (
    _TexCompilerCancelled,
    open_tex_compiler_session,
)
from doc_processing.tex_source.contracts import TexSourceSpan
from doc_processing.tex_source.synctex import SynctexPageHints, SynctexSourceQuery
from app.host_tools.tex_execution import UnavailableHostTexExecutionBackend


class _TypedBackend:
    def __init__(self) -> None:
        self.aux_calls = []
        self.synctex_calls = []

    def run_aux(self, **kwargs):
        self.aux_calls.append(kwargs)
        workspace = kwargs["source_workspace"]
        target = workspace / kwargs["target_member"]
        target.with_suffix(".aux").write_text(
            r"\newlabel{thm:typed}{{9}{1}}" + "\n",
            encoding="utf-8",
        )
        target.with_suffix(".fls").write_text(
            f"PWD {target.parent}\nINPUT {target.name}\n",
            encoding="utf-8",
        )
        return AuxProcessOutcome(return_code=0, timed_out=False)

    def compile_synctex(self, **kwargs):
        self.synctex_calls.append(kwargs)
        workspace = kwargs["source_workspace"]
        target = workspace / kwargs["target_member"]
        target.with_suffix(".pdf").write_bytes(b"pdf")
        target.with_suffix(".synctex.gz").write_bytes(b"synctex")
        target.with_suffix(".fls").write_text(
            f"PWD {target.parent}\nINPUT {target.name}\n", encoding="utf-8"
        )
        return TexSynctexCompilationOutcome(
            process=AuxProcessOutcome(return_code=0, timed_out=False),
            artifact=TexSynctexArtifact("f" * 32, str(workspace), None),
        )

    def query_synctex(self, **kwargs):
        self.synctex_calls.append(kwargs)
        return {query.query_id: "Page:4\n" for query in kwargs["queries"]}

    def release_synctex(self, _artifact):
        return None


class _AttemptBackend(_TypedBackend):
    def __init__(
        self,
        *,
        return_codes: dict[str, int],
        recorder_spellings: dict[str, str],
    ) -> None:
        super().__init__()
        self.return_codes = return_codes
        self.recorder_spellings = recorder_spellings
        self.events: list[str] = []
        self.queried: list[tuple[str, tuple[str, ...]]] = []
        self.released: list[str] = []

    def compile_synctex(self, **kwargs):
        engine = kwargs["engine"]
        self.events.append(f"compile:{engine}")
        workspace = kwargs["source_workspace"]
        target = workspace / kwargs["target_member"]
        execution_root = f"/host/jobs/{engine}/source"
        target.with_suffix(".pdf").write_bytes(f"pdf-{engine}".encode())
        target.with_suffix(".synctex.gz").write_bytes(f"synctex-{engine}".encode())
        target.with_suffix(".fls").write_text(
            f"PWD {execution_root}\nINPUT {self.recorder_spellings[engine]}\n",
            encoding="utf-8",
        )
        artifact_id = ("1" if engine == "pdflatex" else "2") * 32
        return TexSynctexCompilationOutcome(
            process=AuxProcessOutcome(
                return_code=self.return_codes[engine],
                timed_out=False,
            ),
            artifact=TexSynctexArtifact(artifact_id, execution_root, engine),
        )

    def query_synctex(self, **kwargs):
        engine = kwargs["artifact"].backend_state
        queries = kwargs["queries"]
        self.events.append(f"query:{engine}")
        self.queried.append(
            (engine, tuple(query.recorder_spelling for query in queries))
        )
        page = 4 if engine == "pdflatex" else 9
        return {query.query_id: f"Page:{page}\n" for query in queries}

    def release_synctex(self, artifact):
        engine = artifact.backend_state
        self.events.append(f"release:{engine}")
        self.released.append(artifact.artifact_id)


def _main_query() -> SynctexSourceQuery:
    return SynctexSourceQuery(
        "statement-1",
        TexSourceSpan(
            source_file="main.tex",
            char_start=0,
            char_end=1,
            line_start=1,
            line_end=1,
        ),
    )


def test_typed_backend_keeps_aux_and_synctex_parsing_in_container(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\begin{document}x\end{document}",
        encoding="utf-8",
    )
    backend = _TypedBackend()

    with open_tex_compiler_session(tmp_path, execution_backend=backend) as session:
        assert session.compilation_artifacts.label_to_display_number == {
            "thm:typed": "9"
        }
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(
                SynctexSourceQuery(
                    "statement-1",
                    TexSourceSpan(
                        source_file="main.tex",
                        char_start=0,
                        char_end=1,
                        line_start=1,
                        line_end=1,
                    ),
                ),
            ),
            proof_queries=(),
        )

    assert hints.statement_page_indices == {"statement-1": (3,)}
    assert len(backend.aux_calls) == 1
    assert len(backend.synctex_calls) == 2
    assert backend.synctex_calls[1]["queries"][0].recorder_spelling == "main.tex"
    assert set(backend.aux_calls[0]) == {
        "source_workspace",
        "target_member",
        "engine",
        "timeout_seconds",
        "cancellation_event",
    }


def test_unavailable_typed_backend_preserves_static_compiler_fallback(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\begin{document}x\end{document}",
        encoding="utf-8",
    )

    with open_tex_compiler_session(
        tmp_path,
        execution_backend=UnavailableHostTexExecutionBackend(),
    ) as session:
        assert session.compilation_artifacts.warning_codes == (
            "latex_compile_unavailable",
            "latex_static_graph_fallback",
        )


def test_typed_backend_queries_exact_final_recorder_spelling(tmp_path: Path) -> None:
    (tmp_path / "doc").mkdir()
    (tmp_path / "sections").mkdir()
    (tmp_path / "doc" / "main.tex").write_text(
        r"\input{../sections/body}", encoding="utf-8"
    )
    (tmp_path / "sections" / "body.tex").write_text("body", encoding="utf-8")

    class AliasedBackend(_TypedBackend):
        def compile_synctex(self, **kwargs):
            workspace = kwargs["source_workspace"]
            target = workspace / kwargs["target_member"]
            execution_root = "/host/jobs/.work-" + "e" * 32 + "-suffix/source"
            target.with_suffix(".pdf").write_bytes(b"pdf")
            target.with_suffix(".synctex").write_bytes(b"synctex")
            target.with_suffix(".fls").write_text(
                f"PWD {execution_root}/doc\n"
                f"INPUT {target.name}\n"
                "INPUT ../sections/./body.tex\n",
                encoding="utf-8",
            )
            return TexSynctexCompilationOutcome(
                process=AuxProcessOutcome(return_code=0, timed_out=False),
                artifact=TexSynctexArtifact("e" * 32, execution_root, None),
            )

    backend = AliasedBackend()
    with open_tex_compiler_session(tmp_path, execution_backend=backend) as session:
        session.query_page_hints(
            selected_root="doc/main.tex",
            statement_queries=(
                SynctexSourceQuery(
                    "statement-1",
                    TexSourceSpan(
                        source_file="sections/body.tex",
                        char_start=0,
                        char_end=1,
                        line_start=1,
                        line_end=1,
                    ),
                ),
            ),
            proof_queries=(),
        )

    query = backend.synctex_calls[-1]["queries"][0]
    assert query.source_member == "sections/body.tex"
    assert query.recorder_spelling == "../sections/./body.tex"


def test_typed_backend_releases_artifact_when_cancelled_after_compile(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\begin{document}x\end{document}",
        encoding="utf-8",
    )
    cancellation = Event()

    class CancellingBackend(_TypedBackend):
        def __init__(self) -> None:
            super().__init__()
            self.released: list[TexSynctexArtifact] = []

        def compile_synctex(self, **kwargs):
            outcome = super().compile_synctex(**kwargs)
            cancellation.set()
            return outcome

        def release_synctex(self, artifact):
            self.released.append(artifact)

    backend = CancellingBackend()
    with open_tex_compiler_session(
        tmp_path,
        execution_backend=backend,
        cancellation_event=cancellation,
    ) as session:
        with pytest.raises(RuntimeError):
            session.query_page_hints(
                selected_root="main.tex",
                statement_queries=(
                    SynctexSourceQuery(
                        "statement-1",
                        TexSourceSpan(
                            source_file="main.tex",
                            char_start=0,
                            char_end=1,
                            line_start=1,
                            line_end=1,
                        ),
                    ),
                ),
                proof_queries=(),
            )

    assert len(backend.released) == 1
    assert backend.released[0].artifact_id == "f" * 32


def test_typed_backend_defers_partial_query_and_selects_later_success(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text("source", encoding="utf-8")
    backend = _AttemptBackend(
        return_codes={"pdflatex": 1, "lualatex": 0},
        recorder_spellings={
            "pdflatex": "./main.tex",
            "lualatex": "main.tex",
        },
    )

    with open_tex_compiler_session(tmp_path, execution_backend=backend) as session:
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(_main_query(),),
            proof_queries=(),
        )

    assert backend.events[:3] == [
        "compile:pdflatex",
        "compile:lualatex",
        "query:lualatex",
    ]
    assert backend.queried == [("lualatex", ("main.tex",))]
    assert hints.statement_page_indices == {"statement-1": (8,)}
    assert sorted(backend.released) == ["1" * 32, "2" * 32]


def test_typed_backend_queries_first_partial_once_after_attempts_end(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text("source", encoding="utf-8")
    backend = _AttemptBackend(
        return_codes={"pdflatex": 1, "lualatex": 1},
        recorder_spellings={
            "pdflatex": "./main.tex",
            "lualatex": "main.tex",
        },
    )

    with open_tex_compiler_session(tmp_path, execution_backend=backend) as session:
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(_main_query(),),
            proof_queries=(),
        )

    assert backend.events[:4] == [
        "compile:pdflatex",
        "compile:lualatex",
        "release:lualatex",
        "query:pdflatex",
    ]
    assert backend.queried == [("pdflatex", ("./main.tex",))]
    assert hints.statement_page_indices == {"statement-1": (3,)}
    assert sorted(backend.released) == ["1" * 32, "2" * 32]


def test_typed_backend_query_cancellation_propagates_and_releases_artifact(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text("source", encoding="utf-8")
    cancellation = Event()

    class CancellingQueryBackend(_AttemptBackend):
        def query_synctex(self, **kwargs):
            output = super().query_synctex(**kwargs)
            cancellation.set()
            return output

    backend = CancellingQueryBackend(
        return_codes={"pdflatex": 0, "lualatex": 0},
        recorder_spellings={"pdflatex": "main.tex", "lualatex": "main.tex"},
    )

    with open_tex_compiler_session(
        tmp_path,
        execution_backend=backend,
        cancellation_event=cancellation,
    ) as session:
        with pytest.raises(_TexCompilerCancelled):
            session.query_page_hints(
                selected_root="main.tex",
                statement_queries=(_main_query(),),
                proof_queries=(),
            )

    assert backend.queried == [("pdflatex", ("main.tex",))]
    assert backend.released == ["1" * 32]


def test_typed_backend_optional_query_failure_returns_empty_hints(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text("source", encoding="utf-8")

    class FailingQueryBackend(_AttemptBackend):
        def query_synctex(self, **kwargs):
            super().query_synctex(**kwargs)
            return {}

    backend = FailingQueryBackend(
        return_codes={"pdflatex": 0, "lualatex": 0},
        recorder_spellings={"pdflatex": "main.tex", "lualatex": "main.tex"},
    )

    with open_tex_compiler_session(tmp_path, execution_backend=backend) as session:
        hints = session.query_page_hints(
            selected_root="main.tex",
            statement_queries=(_main_query(),),
            proof_queries=(),
        )

    assert hints == SynctexPageHints.empty()
    assert backend.queried == [("pdflatex", ("main.tex",))]
    assert backend.released == ["1" * 32]
