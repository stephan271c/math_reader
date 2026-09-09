from pathlib import Path

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.tex_source import extract_tex_directory
from doc_processing.tex_source.latex_parser.label_occurrences import (
    collect_raw_label_occurrences,
)
from doc_processing.tex_source.latex_parser.non_math_labels import (
    collect_non_math_label_scopes,
)


def _figure_source() -> str:
    return (
        "\\documentclass{article}"
        "\\begin{figure}\\caption{One}\\label{fig:one}\\end{figure}"
        "\\begin{remark}See \\ref{fig:one}.\\end{remark}"
    )


def test_non_math_label_is_out_of_scope_under_math_policy(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(_figure_source(), encoding="utf-8")

    mention = next(
        item
        for item in extract_tex_directory(tmp_path).reference_mentions
        if item.raw_tex == r"\ref{fig:one}"
    )

    assert mention.resolution_status == "out_of_scope"


def test_non_math_label_links_to_concrete_kind_when_enabled(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(_figure_source(), encoding="utf-8")

    result = extract_tex_directory(
        tmp_path, reference_policy=ReferencePolicy(reference_scope="all")
    )
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\ref{fig:one}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.target_kind == "figure"
    assert not any(
        item.target_kind == "label" and item.latex_label == "fig:one"
        for item in result.reference_targets
    )


def test_low_confidence_unlinked_textual_reference_can_be_suppressed(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\begin{remark}See Theorem A.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(
        tmp_path,
        reference_policy=ReferencePolicy(
            textual_absolute_mode="legacy",
            suppress_low_confidence_textual_unlinked=True,
        ),
    )

    assert result.reference_mentions == ()


def test_commented_non_math_label_is_not_a_target(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n% \\begin{figure}\\label{fig:hidden}\\end{figure}\n"
        "\\begin{remark}See \\ref{fig:hidden}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(
        tmp_path, reference_policy=ReferencePolicy(reference_scope="all")
    )

    assert not any(
        target.latex_label == "fig:hidden" for target in result.reference_targets
    )


def test_textual_typed_label_suffix_links_and_ambiguity_abstains(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{thm:1}One.\\end{theorem}"
        "\\begin{remark}By Theorem 1.\\end{remark}",
        encoding="utf-8",
    )
    linked = next(
        item
        for item in extract_tex_directory(tmp_path).reference_mentions
        if item.raw_tex == "Theorem 1"
    )

    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{thm:1}One.\\end{theorem}"
        "\\begin{theorem}\\label{thm-1}Two.\\end{theorem}"
        "\\begin{remark}By Theorem 1.\\end{remark}",
        encoding="utf-8",
    )
    ambiguous = next(
        item
        for item in extract_tex_directory(tmp_path).reference_mentions
        if item.raw_tex == "Theorem 1"
    )

    assert linked.resolution_status == "linked"
    assert ambiguous.resolution_status == "ambiguous"


def test_global_label_fallback_links_unknown_environment(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{mystery}\\label{m:1}Hidden.\\end{mystery}"
        "\\begin{remark}See \\ref{m:1}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\ref{m:1}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.target_kind == "label"


def test_non_math_prefix_requires_a_complete_prefix_boundary() -> None:
    scopes = collect_non_math_label_scopes(
        collect_raw_label_occurrences({"paper.tex": r"\label{fight:main}"})
    )

    assert "fight:main" not in scopes
