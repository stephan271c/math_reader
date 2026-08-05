from __future__ import annotations

from pathlib import Path

import pytest

from doc_processing.tex_source import display_projection, rendered_text
from doc_processing.tex_source import (
    RenderedTexMatchingProjection,
    TexDisplayDiagnostic,
    TexExtractionResult,
    TexStatementDisplayProjection,
    extract_tex_directory,
)


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_finalization_attaches_immutable_include_aware_display_projection(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "defs.tex", r"\newcommand{\R}{\mathbb{R}}")
    _write(
        tmp_path / "main.tex",
        r"""\documentclass{article}
\newtheorem{theorem}{Theorem}
\input{defs}
\begin{document}
\begin{theorem}
The set $\R$ is complete.
\end{theorem}
\end{document}
""",
    )

    result = extract_tex_directory(tmp_path)

    assert len(result.statements) == 1
    statement = result.statements[0]
    projection = result.statement_display_projections[statement.tex_id]
    assert projection.status == "rendered"
    assert projection.markdown == r"The set $\mathbb{R}$ is complete."
    assert projection.expanded_macros == ("R",)
    with pytest.raises(TypeError):
        result.statement_display_projections[statement.tex_id] = projection  # type: ignore[index]


def test_finalization_prepares_rendered_matching_projection_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write(
        tmp_path / "main.tex",
        r"""\documentclass{article}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{theorem}
By Theorem~\ref{other}, this follows.
\end{theorem}
\begin{theorem}\label{other}
The referenced result.
\end{theorem}
\end{document}
""",
    )
    original_builder = rendered_text.build_rendered_tex_matching_projection
    build_calls = 0

    def counted_builder(
        tex_result: TexExtractionResult,
    ) -> RenderedTexMatchingProjection:
        nonlocal build_calls
        build_calls += 1
        return original_builder(tex_result)

    def reject_display_rebuild(_tex_result: object) -> object:
        raise AssertionError("display projection rebuilt prepared matching text")

    monkeypatch.setattr(
        rendered_text, "build_rendered_tex_matching_projection", counted_builder
    )
    monkeypatch.setattr(
        display_projection,
        "build_rendered_tex_matching_projection",
        reject_display_rebuild,
    )

    result = extract_tex_directory(tmp_path)

    assert build_calls == 1
    matching = result.rendered_matching_projection
    assert matching is not None
    assert matching.statement_text(result.statements[0]).startswith("By Theorem~")
    with pytest.raises(TypeError):
        matching.statement_text_by_id[result.statements[0].tex_id] = "changed"  # type: ignore[index]


def test_finalization_prepares_one_display_scope_for_statements_and_proofs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write(
        tmp_path / "main.tex",
        r"""\documentclass{article}
\newtheorem{theorem}{Theorem}
\newcommand{\R}{\mathbb{R}}
\begin{document}
\begin{theorem}\label{owner}The set $\R$ is complete.\end{theorem}
\begin{proof}Completeness follows over $\R$.\end{proof}
\end{document}
""",
    )
    original_collect = display_projection.collect_latex_definitions
    collection_calls = 0

    def counted_collect(text: str):
        nonlocal collection_calls
        collection_calls += 1
        return original_collect(text)

    monkeypatch.setattr(
        display_projection, "collect_latex_definitions", counted_collect
    )

    result = extract_tex_directory(tmp_path)

    assert result.statements
    assert result.proof_candidates
    assert collection_calls == 1


def test_finalization_retains_best_effort_text_for_used_complex_macro(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "main.tex",
        r"""\documentclass{article}
\newtheorem{theorem}{Theorem}
\newcommand{\pair}[2]{(#1,#2)}
\begin{document}
\begin{theorem}
Let $\pair{x}{y}$ be fixed.
\end{theorem}
\end{document}
""",
    )

    result = extract_tex_directory(tmp_path)

    projection = result.statement_display_projections[result.statements[0].tex_id]
    assert projection.status == "best_effort"
    assert projection.markdown == r"Let $\pair{x}{y}$ be fixed."
    assert [item.code for item in projection.diagnostics] == ["complex_macro"]


def test_display_projection_contract_rejects_untyped_or_empty_states() -> None:
    with pytest.raises(ValueError, match="unknown"):
        TexStatementDisplayProjection("unknown", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be empty"):
        TexStatementDisplayProjection("rendered", "  ")
    with pytest.raises(ValueError, match="typed and non-empty"):
        TexStatementDisplayProjection(
            "abstained",
            None,
            (TexDisplayDiagnostic("", "missing code"),),
        )
