from pathlib import Path

from doc_processing.tex_source import extract_tex_directory


def test_canonical_reference_linking_links_unique_statement_label(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{one}One.\\end{theorem}"
        "\\begin{remark}See \\ref{one}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\ref{one}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert mention.resolution_status == "linked"
    assert target.target_kind == "statement"
    assert target.statement_id == result.statements[0].tex_id


def test_canonical_reference_linking_abstains_on_duplicate_statement_label(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{same}One.\\end{theorem}"
        "\\begin{lemma}\\label{same}Two.\\end{lemma}"
        "\\begin{remark}See \\ref{same}.\\end{remark}",
        encoding="utf-8",
    )

    mention = next(
        item
        for item in extract_tex_directory(tmp_path).reference_mentions
        if item.raw_tex == r"\ref{same}"
    )

    assert mention.resolution_status == "ambiguous"
    assert mention.target_ids == ()
