from pathlib import Path

from doc_processing.tex_source import AuxCompilationResult, extract_tex_directory


def test_canonical_citation_linking_prefers_source_bibliography(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{remark}Use \\cite{key}.\\end{remark}"
        "\\begin{thebibliography}{9}\\bibitem{key}Source\\end{thebibliography}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{key}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.target_kind == "bibliography"
    assert target.bibliography_key == "key"
    assert target.provenance == "source_registry"


def test_canonical_citation_linking_uses_aux_only_fallback(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\begin{remark}Use \\cite{key}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda _root, _selected: AuxCompilationResult(
            status="available",
            attempted=True,
            engine="fixture",
            bibliography_key_to_marker={"key": "7"},
        ),
    )
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{key}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.provenance == "aux_bibcite"
    assert target.citation_marker == "7"


def test_citation_key_lookup_is_case_insensitive_when_unambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{remark}Use \\cite{smith24}.\\end{remark}"
        "\\begin{thebibliography}{9}\\bibitem{Smith24}Source"
        "\\end{thebibliography}",
        encoding="utf-8",
    )

    mention = next(
        item
        for item in extract_tex_directory(tmp_path).reference_mentions
        if item.raw_tex == r"\cite{smith24}"
    )

    assert mention.resolution_status == "linked"


def test_multi_key_citation_keeps_independent_resolution(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{remark}Use \\cite{one,missing}.\\end{remark}"
        "\\begin{thebibliography}{9}\\bibitem{one}Source"
        "\\end{thebibliography}",
        encoding="utf-8",
    )

    mentions = [
        item
        for item in extract_tex_directory(tmp_path).reference_mentions
        if item.raw_tex == r"\cite{one,missing}"
    ]

    assert [item.labels for item in mentions] == [("one",), ("missing",)]
    assert [item.resolution_status for item in mentions] == ["linked", "unlinked"]
