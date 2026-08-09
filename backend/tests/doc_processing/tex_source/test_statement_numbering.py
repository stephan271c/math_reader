from __future__ import annotations

from pathlib import Path

import pytest

from doc_processing.tex_source import TexCompilationArtifacts, extract_tex_directory


def _extract(
    tmp_path: Path,
    tex: str,
    labels: dict[str, str],
):
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    artifacts = TexCompilationArtifacts(label_to_display_number=labels)
    return extract_tex_directory(tmp_path, aux_compiler=lambda _root: artifacts)


def test_primary_statement_label_receives_multi_part_display_number(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{theorem}[Named result]\label{main}True.\end{theorem}",
        {"main": "4.5"},
    )

    statement = result.statements[0]
    assert statement.latex_label == "main"
    assert statement.display_number == "4.5"
    assert statement.source_numbering == "numbered"


def test_duplicate_statement_label_does_not_assign_a_display_number(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{same}First.\end{theorem}"
        r"\begin{lemma}\label{same}Second.\end{lemma}",
        {"same": "2"},
    )

    assert [statement.latex_label for statement in result.statements] == [
        "same",
        "same",
    ]
    assert all(statement.display_number is None for statement in result.statements)


def test_statement_label_colliding_with_nonstatement_label_is_not_numbered(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{owner}Owner.\end{theorem}"
        r"\begin{equation}\label{owner}x=1\end{equation}",
        {"owner": "1"},
    )

    statement = result.statements[0]
    assert statement.latex_label == "owner"
    assert statement.display_number is None


@pytest.mark.parametrize(
    "nested",
    [
        r"\begin{equation}\label{nested}x=1\end{equation}",
        r"\begin{figure}\label{nested}\end{figure}",
        r"\begin{enumerate}\item\label{nested}One\end{enumerate}",
        r"\begin{algorithmic}\State\label{nested}Step\end{algorithmic}",
    ],
    ids=["equation", "figure", "item", "algorithm-state"],
)
def test_nested_label_is_not_used_as_statement_display_number(
    tmp_path: Path,
    nested: str,
) -> None:
    result = _extract(
        tmp_path,
        rf"\begin{{theorem}}{nested}\end{{theorem}}",
        {"nested": "7"},
    )

    statement = result.statements[0]
    assert statement.display_number is None


def test_multiple_leading_labels_do_not_assign_an_arbitrary_display_number(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{one}\label{two}Body.\end{theorem}",
        {"one": "1", "two": "1"},
    )

    statement = result.statements[0]
    assert statement.latex_label == "one"
    assert statement.display_number is None


def test_invalid_leading_label_cannot_lend_authority_to_a_later_label(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{}\label{valid}Body.\end{theorem}",
        {"valid": "1"},
    )

    assert result.statements[0].display_number is None


def test_repeated_source_definition_is_not_uniquely_numbered(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{shared}\input{shared}",
        encoding="utf-8",
    )
    (tmp_path / "shared.tex").write_text(
        r"\begin{theorem}\label{shared}Body.\end{theorem}",
        encoding="utf-8",
    )
    artifacts = TexCompilationArtifacts(label_to_display_number={"shared": "1"})

    result = extract_tex_directory(tmp_path, aux_compiler=lambda _root: artifacts)

    assert len(result.statements) == 2
    assert all(statement.display_number is None for statement in result.statements)


def test_unmapped_primary_label_leaves_display_number_unset(tmp_path: Path) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{main}Body.\end{theorem}",
        {"unrelated": "1"},
    )

    statement = result.statements[0]
    assert statement.latex_label == "main"
    assert statement.display_number is None


def test_unlabeled_statement_leaves_label_and_display_number_unset(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}Body.\end{theorem}",
        {"unrelated": "1"},
    )

    statement = result.statements[0]
    assert statement.latex_label is None
    assert statement.display_number is None


def test_unnumbered_statement_ignores_an_aux_mapping(tmp_path: Path) -> None:
    result = _extract(
        tmp_path,
        r"\newtheorem*{observation}{Observation}"
        r"\begin{observation}\label{observation}Body.\end{observation}",
        {"observation": "9"},
    )

    statement = result.statements[0]
    assert statement.latex_label == "observation"
    assert statement.display_number is None
    assert statement.source_numbering == "unnumbered"
