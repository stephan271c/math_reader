from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from doc_processing.tex_source import compile_aux
from doc_processing.tex_source.aux_compiler import AuxProcessOutcome
from doc_processing.tex_source.compile_plan import plan_compile_target
from doc_processing.tex_source.source_graph import select_source_graph
from doc_processing.tex_source.compiler_session import open_tex_compiler_session
from doc_processing.tex_source.contracts import TexSourceSpan
from doc_processing.tex_source.synctex import SynctexProcessOutcome, SynctexSourceQuery


DOCUMENT = r"\documentclass{article}\begin{document}Text.\end{document}"


def test_explicit_root_overrides_conventional_filename_in_both_paths(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(DOCUMENT)
    (tmp_path / "actual.tex").write_text(DOCUMENT)
    (tmp_path / "00README.json").write_text(
        json.dumps(
            {
                "process": {"compiler": "xelatex"},
                "sources": [
                    {"filename": "main.tex", "usage": "ignore"},
                    {"filename": "actual.tex", "usage": "toplevel"},
                ],
            }
        )
    )
    calls = []

    def run(**kwargs):
        calls.append(kwargs["args"])
        cwd = kwargs["cwd"]
        (cwd / "actual.aux").write_text(r"\newlabel{chosen}{{3}{1}}")
        (cwd / "actual.fls").write_text(f"PWD {cwd}\nINPUT actual.tex\n")
        return AuxProcessOutcome(return_code=0, timed_out=False)

    result = compile_aux(tmp_path, runner=run)
    assert (
        select_source_graph(tmp_path).selected_root
        == result.traced_root
        == "actual.tex"
    )
    assert result.label_to_display_number == {"chosen": "3"}
    assert len(calls) == 1 and calls[0][0] == "xelatex"
    assert "-no-pdf" in calls[0] and "-draftmode" not in calls[0]


@pytest.mark.parametrize(
    ("preamble", "engines"),
    [
        (r"\usepackage{fontspec}", ("lualatex", "xelatex")),
        ("% !TeX program = xelatex\n", ("xelatex",)),
        ("% \\usepackage{fontspec}\n", ("pdflatex", "lualatex")),
        (r"\pdfoutput=1\usepackage{pstricks-add}", ("pdflatex", "lualatex")),
    ],
)
def test_engine_requirements_are_selected_before_compilation(
    tmp_path: Path, preamble: str, engines: tuple[str, ...]
) -> None:
    (tmp_path / "main.tex").write_text(preamble + DOCUMENT)
    assert plan_compile_target(tmp_path, Path("main.tex"), None).engines == engines
    assert plan_compile_target(tmp_path, Path("main.tex"), "pdflatex").engines == (
        "pdflatex",
    )


@pytest.mark.parametrize(
    "outcome",
    [
        AuxProcessOutcome(
            return_code=1,
            timed_out=False,
            diagnostic="! LaTeX Error: File `missing.sty' not found.",
        ),
        SynctexProcessOutcome(
            return_code=1,
            timed_out=False,
            output="! LaTeX Error: File `missing.sty' not found.",
        ),
    ],
)
def test_missing_package_does_not_trigger_another_engine(
    tmp_path: Path, outcome: AuxProcessOutcome | SynctexProcessOutcome
) -> None:
    (tmp_path / "main.tex").write_text(DOCUMENT)
    calls = []

    def run(**kwargs):
        calls.append(kwargs["args"])
        return outcome

    with open_tex_compiler_session(tmp_path, runner=run) as session:
        result = session.compilation_artifacts
    assert len(calls) == 1
    assert not result.mappings_available


def test_declared_engine_can_consume_changed_aux_without_switching_engines(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(DOCUMENT)
    (tmp_path / "00README.json").write_text(
        json.dumps(
            {
                "process": {"compiler": "pdflatex"},
                "sources": [{"filename": "main.tex"}],
            }
        )
    )
    engines = []

    def run(**kwargs):
        engines.append(kwargs["args"][0])
        cwd = kwargs["cwd"]
        (cwd / "main.aux").write_text(
            r"\newlabel{result}{{3}{1}}" + "\n" * len(engines)
        )
        (cwd / "main.fls").write_text(f"PWD {cwd}\nINPUT main.tex\n")
        return AuxProcessOutcome(
            return_code=1 if len(engines) == 1 else 0,
            timed_out=False,
            diagnostic="Rerun to get citations correct.",
        )

    result = compile_aux(tmp_path, runner=run)
    assert engines == ["pdflatex", "pdflatex"]
    assert result.traced_root == "main.tex"
    assert result.label_to_display_number == {"result": "3"}


@pytest.mark.parametrize("filename", ["../outside.tex", "absent.tex"])
def test_invalid_declared_root_does_not_compile_a_different_document(
    tmp_path: Path, filename: str
) -> None:
    (tmp_path / "main.tex").write_text(DOCUMENT)
    (tmp_path / "00README.json").write_text(
        json.dumps({"sources": [{"filename": filename}]})
    )

    def forbidden(**kwargs):
        pytest.fail("invalid explicit root must not launch a compiler")

    assert not compile_aux(tmp_path, runner=forbidden).traced


@pytest.mark.toolchain
@pytest.mark.parametrize("separate_preamble", [False, True])
@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("pdflatex", "synctex")),
    reason="requires local TeX and SyncTeX",
)
def test_nested_root_compiles_archive_relative_inputs(
    tmp_path: Path, separate_preamble: bool
) -> None:
    (tmp_path / "paper").mkdir()
    (tmp_path / "sections").mkdir()
    preamble = r"\documentclass{article}"
    if separate_preamble:
        (tmp_path / "preamble.tex").write_text(preamble)
        preamble = r"\input{preamble}"
    (tmp_path / "paper/main.tex").write_text(
        preamble + r"\begin{document}\input{sections/body}\end{document}"
    )
    (tmp_path / "sections/body.tex").write_text(r"\section{Body}\label{body}Text.")
    with open_tex_compiler_session(tmp_path, timeout_seconds=5) as session:
        result = session.compilation_artifacts
        assert result.traced_root == "paper/main.tex"
        assert "sections/body.tex" in result.traced_inputs
        assert result.label_to_display_number == {"body": "1"}
        hints = session.query_page_hints(
            selected_root="paper/main.tex",
            statement_queries=(
                SynctexSourceQuery(
                    "body",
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
        assert hints.statement_page_indices == {"body": (0,)}
