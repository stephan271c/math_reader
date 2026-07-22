from pathlib import Path

import pytest

from doc_processing.tex_source import AuxCompilationResult, extract_tex_directory
from doc_processing.tex_source.latex_parser.equation_candidates import (
    extract_equation_candidates,
)
from doc_processing.tex_source.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)


def test_canonical_equation_linking_preserves_equation_kind(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{equation}\\label{eq:one}x=y\\end{equation}"
        "\\begin{remark}Use \\eqref{eq:one}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\eqref{eq:one}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.target_kind == "equation"
    assert target.latex_label == "eq:one"


def test_unreferenced_equation_remains_a_typed_target(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\begin{equation}\\label{eq:unused}x=y\\end{equation}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)

    assert any(
        target.target_kind == "equation" and target.latex_label == "eq:unused"
        for target in result.reference_targets
    )


def test_duplicate_equation_label_remains_ambiguous(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{equation}\\label{eq:same}x=y\\end{equation}"
        "\\begin{equation}\\label{eq:same}a=b\\end{equation}"
        "\\begin{remark}Use \\eqref{eq:same}.\\end{remark}",
        encoding="utf-8",
    )

    mention = next(
        item
        for item in extract_tex_directory(tmp_path).reference_mentions
        if item.raw_tex == r"\eqref{eq:same}"
    )

    assert mention.resolution_status == "ambiguous"


def test_eqref_can_use_aux_only_equation_but_plain_ref_cannot(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{remark}Use \\eqref{eq:aux} and \\ref{eq:aux}.\\end{remark}",
        encoding="utf-8",
    )

    def compiler(_root: Path, _selected: str) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempted=True,
            engine="fixture",
            label_to_display_number={"eq:aux": "3"},
        )

    mentions = extract_tex_directory(tmp_path, aux_compiler=compiler).reference_mentions
    by_command = {item.command: item for item in mentions}

    assert by_command["eqref"].resolution_status == "linked"
    assert by_command["ref"].resolution_status == "unlinked"


@pytest.mark.parametrize(
    "tex",
    [
        (
            "\\newcommand{\\fakeeq}{\\begin{equation}\\tag{9.9}x=y\\end{equation}}\n"
            "\\begin{equation}\\tag{1.1}a=b\\end{equation}\n"
        ),
        (
            "\\newcommand{\\be}{\\begin{equation}}\n"
            "\\newcommand{\\ee}{\\end{equation}}\n"
            "\\newcommand{\\fakeeq}{\\be\\tag{9.9}x=y\\ee}\n"
            "\\be\\tag{1.1}a=b\\ee\n"
        ),
    ],
)
def test_equation_candidates_ignore_command_definitions(tex: str) -> None:
    candidates = extract_equation_candidates(
        normalize_latex_structure_aliases(tex),
        source_file="paper.tex",
        source_file_rel="paper.tex",
        blocked_spans=[],
        aux_label_to_number={},
    )

    assert [candidate.display_numbers for candidate in candidates] == [("1.1",)]


def test_equation_aliases_and_alignat_are_discoverable(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\newcommand{\\be}{\\begin{equation}}"
        "\\newcommand{\\ee}{\\end{equation}}"
        "\\be\\label{eq:alias}x=y\\ee"
        "\\begin{alignat}{2}\\label{eq:alignat}a&=b\\end{alignat}"
        "\\begin{remark}Use \\eqref{eq:alias} and \\eqref{eq:alignat}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    linked_labels = {
        target.latex_label
        for mention in result.reference_mentions
        for target in result.reference_targets
        if target.target_id in mention.target_ids
    }

    assert linked_labels == {"eq:alias", "eq:alignat"}


def test_equation_number_uses_aux_reverse_label_mapping(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{subequations}\\label{eq:sys}"
        "\\begin{align}x=y\\end{align}\\end{subequations}"
        "\\begin{remark}See (3.1).\\end{remark}",
        encoding="utf-8",
    )

    def compiler(_root: Path, _selected: str) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempted=True,
            engine="fixture",
            label_to_display_number={"eq:sys": "3.1"},
        )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == "(3.1)"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.latex_label == "eq:sys"
