from pathlib import Path

from doc_processing.tex_source import extract_tex_directory


def test_verbatim_label_punctuation_is_preserved_and_linked(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{thm:one-two}One.\\end{theorem}"
        "\\begin{remark}See \\ref{thm:one-two}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item
        for item in result.reference_mentions
        if item.raw_tex == r"\ref{thm:one-two}"
    )

    assert result.statements[0].latex_label == "thm:one-two"
    assert mention.labels == ("thm:one-two",)
    assert mention.resolution_status == "linked"
