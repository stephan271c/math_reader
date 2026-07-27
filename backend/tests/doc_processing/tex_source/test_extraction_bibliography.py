from __future__ import annotations

from pathlib import Path

import pytest

from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    legacy_payload_from_result,
)
from doc_processing.tex_source import AuxCompilationResult, extract_tex_directory
from tests.doc_processing.tex_source.extraction_scenarios import (
    FakeAuxCompiler,
)


def test_research_serializer_preserves_standalone_equation_and_null_marker_bibliography(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{equation}\\label{eq:one}x=y\\end{equation}\n"
        "\\begin{remark}Use \\cite{key} before \\eqref{eq:one}.\\end{remark}\n"
        "\\begin{thebibliography}{9}\\bibitem{key}Reference"
        "\\end{thebibliography}\n",
        encoding="utf-8",
    )

    payload = legacy_payload_from_result(
        extract_tex_directory(tmp_path), paper_id="test"
    )
    references = payload["statements"][0]["references"]

    assert [reference["raw"] for reference in references] == [
        r"\eqref{eq:one}",
        r"\cite{key}",
    ]
    assert [reference["target_index"] for reference in references] == [1, 0]
    assert [item["object_type"] for item in payload["ref_objects"]] == [
        "bibliography",
        "equation",
    ]
    assert payload["ref_objects"][0]["citation_marker"] is None
    assert payload["ref_objects"][1]["latex_label"] == "eq:one"


def test_repeated_include_expands_bibliography_spans_by_occurrence(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{sub}\\input{sub}", encoding="utf-8"
    )
    sub_source = (
        "\\begin{remark}Use \\cite{key}.\\end{remark}"
        "\\begin{thebibliography}{9}\\bibitem{key}Reference"
        "\\end{thebibliography}"
    )
    (tmp_path / "sub.tex").write_text(sub_source, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex == r"\cite{key}"
    ]
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "key"
    ]

    assert len(mentions) == 2
    assert len(targets) == 2
    assert len({target.semantic_id for target in targets}) == 1
    assert len({target.bibliography_resolution_id for target in targets}) == 1
    assert all(target.span is not None for target in targets)
    assert all(
        sub_source[target.span.char_start : target.span.char_end] == target.raw_tex
        for target in targets
        if target.span is not None
    )
    assert {mention.target_ids[0] for mention in mentions} == {
        target.target_id for target in targets
    }


def test_copied_bibliography_entries_remain_distinct_and_safely_ambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{copy-a}\\input{copy-b}", encoding="utf-8"
    )
    copied = (
        "\\begin{remark}Use \\cite{key}.\\end{remark}"
        "\\begin{thebibliography}{9}\\bibitem{key}Reference"
        "\\end{thebibliography}"
    )
    (tmp_path / "copy-a.tex").write_text(copied, encoding="utf-8")
    (tmp_path / "copy-b.tex").write_text(copied, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex == r"\cite{key}"
    ]
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "key"
    ]

    assert [mention.resolution_status for mention in mentions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert {
        target.span.source_file for target in targets if target.span is not None
    } == {
        "copy-a.tex",
        "copy-b.tex",
    }


def test_compatible_bibliography_representations_share_one_resolution_identity(
    tmp_path: Path,
) -> None:
    main_source = (
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}"
        r"\begin{thebibliography}{9}\bibitem{same}Inline reference."
        r"\end{thebibliography}"
    )
    bbl_source = r"\bibitem{same}Compiled reference."
    bib_source = "@article{same,\n  title={Originating reference},\n}\n"
    (tmp_path / "main.tex").write_text(main_source, encoding="utf-8")
    (tmp_path / "main.bbl").write_text(bbl_source, encoding="utf-8")
    (tmp_path / "refs.bib").write_text(bib_source, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            bibliography_key_to_marker={"SAME": "7"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert len(targets) == 3
    assert {target.source_file_rel for target in targets} == {
        "main.tex",
        "main.bbl",
        "refs.bib",
    }
    assert len({target.semantic_id for target in targets}) == 3
    assert {target.bibliography_resolution_id for target in targets} == {
        "bibliography-key:same"
    }
    assert {target.citation_marker for target in targets} == {"7"}
    assert not any(target.provenance == "aux_bibcite" for target in targets)
    for target in targets:
        assert target.span is not None
        assert target.line_number == target.span.line_start
        source = {
            "main.tex": main_source,
            "main.bbl": bbl_source,
            "refs.bib": bib_source,
        }[target.source_file_rel or ""]
        assert source[target.span.char_start : target.span.char_end] == target.raw_tex


def test_inline_and_referenced_bib_without_compiled_edge_remain_ambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}"
        r"\begin{thebibliography}{1}"
        r"\bibitem{same}Completely different inline work."
        r"\end{thebibliography}"
        r"\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Unrelated database work}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert [target.source_file_rel for target in targets] == [
        "main.tex",
        "refs.bib",
    ]
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


def test_duplicate_bibtex_declarations_remain_deterministically_ambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{first,second}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "first.bib").write_text(
        "@article{same, title={First}}\n", encoding="utf-8"
    )
    (tmp_path / "second.bib").write_text(
        "@book{same, title={Second}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert [target.source_file_rel for target in targets] == [
        "first.bib",
        "second.bib",
    ]
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


def test_included_bibliography_resource_links_to_selected_root_bbl(
    tmp_path: Path,
) -> None:
    (tmp_path / "chapters").mkdir()
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{chapters/chapter}", encoding="utf-8"
    )
    (tmp_path / "chapters" / "chapter.tex").write_text(
        r"\bibliography{../refs}\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    bib_text = "% header\n@article{same, title={Source reference}}\n"
    (tmp_path / "refs.bib").write_text(bib_text, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert {target.source_file_rel for target in targets} == {"main.bbl", "refs.bib"}
    assert len({target.semantic_id for target in targets}) == 2
    assert {target.bibliography_resolution_id for target in targets} == {
        "bibliography-key:same"
    }
    bib_target = next(
        target for target in targets if target.source_file_rel == "refs.bib"
    )
    char_start = bib_text.index("@article")
    char_end = bib_text.index("}\n", char_start) + 1
    assert bib_target.semantic_id == (
        f"bibliography:refs.bib:same:{char_start}:{char_end}"
    )
    assert bib_target.raw_tex == bib_text[char_start:char_end]
    assert bib_target.span is not None
    assert bib_target.span.source_file == "refs.bib"
    assert (bib_target.span.char_start, bib_target.span.char_end) == (
        char_start,
        char_end,
    )
    assert (bib_target.span.line_start, bib_target.span.line_end) == (2, 2)


def test_equivalent_bibliography_resource_spellings_share_one_concrete_identity(
    tmp_path: Path,
) -> None:
    (tmp_path / "chapters").mkdir()
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs,./refs}"
        r"\input{chapters/chapter}",
        encoding="utf-8",
    )
    (tmp_path / "chapters" / "chapter.tex").write_text(
        r"\bibliography{../refs}\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Source reference}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert [target.source_file_rel for target in targets].count("refs.bib") == 1
    assert {target.source_file_rel for target in targets} == {"main.bbl", "refs.bib"}


def test_bibliography_resources_resolving_outside_source_root_are_not_read(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    outside = tmp_path / "outside.bib"
    outside.write_text("@article{escape, title={Outside}}\n", encoding="utf-8")
    (source_root / "linked.bib").symlink_to(outside)
    (source_root / "main.tex").write_text(
        r"\documentclass{article}\bibliography{../outside,linked}"
        r"\begin{remark}Use \cite{escape}.\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(source_root)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{escape}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "escape"
    ]

    assert mention.resolution_status == "unlinked"
    assert mention.candidate_count == 0
    assert targets == []


@pytest.mark.parametrize("escape_kind", ["final_symlink", "intermediate_symlink"])
def test_unsafe_included_bibliography_does_not_link_root_fallback_to_bbl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    escape_kind: str,
) -> None:
    source_root = tmp_path / "source"
    chapters = source_root / "chapters"
    chapters.mkdir(parents=True)
    outside_text = "@article{same, title={Outside sentinel reference}}\n"
    outside_path = tmp_path / "outside.bib"
    outside_path.write_text(outside_text, encoding="utf-8")
    if escape_kind == "final_symlink":
        bibliography_token = "refs"
        (chapters / "refs.bib").symlink_to(outside_path)
    else:
        bibliography_token = "bridge/../source/refs"
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        (chapters / "bridge").symlink_to(outside_dir, target_is_directory=True)
    (source_root / "main.tex").write_text(
        r"\documentclass{article}\input{chapters/chapter}", encoding="utf-8"
    )
    (chapters / "chapter.tex").write_text(
        rf"\bibliography{{{bibliography_token}}}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (source_root / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    root_bib_text = "@article{same, title={Unrelated root fallback}}\n"
    (source_root / "refs.bib").write_text(root_bib_text, encoding="utf-8")

    real_read_text = Path.read_text

    def reject_outside_read(
        path: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        if path.resolve() == outside_path:
            pytest.fail("bibliography extraction read an out-of-root resource")
        return real_read_text(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", reject_outside_read)
    result = extract_tex_directory(source_root)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert result.selected_root == "main.tex"
    assert result.reachable_files == ("main.tex", "chapters/chapter.tex")
    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert [target.source_file_rel for target in targets] == ["main.bbl", "refs.bib"]
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]
    root_target = targets[1]
    assert root_target.raw_tex == root_bib_text.rstrip()
    assert root_target.span is not None
    assert root_target.span.source_file == "refs.bib"
    assert root_target.semantic_id == (
        f"bibliography:refs.bib:same:0:{len(root_bib_text.rstrip())}"
    )
    assert all("Outside sentinel" not in (target.raw_tex or "") for target in targets)
    assert all(target.source_file_rel != "chapters/refs.bib" for target in targets)


def test_selected_bbl_symlink_keeps_compatibility_with_canonical_source_identity(
    tmp_path: Path,
) -> None:
    (tmp_path / "build").mkdir()
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    compiled_bbl = tmp_path / "build" / "compiled.bbl"
    compiled_bbl.write_text(r"\bibitem{same}Compiled reference.", encoding="utf-8")
    (tmp_path / "main.bbl").symlink_to(compiled_bbl)
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Source reference}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert {target.source_file_rel for target in targets} == {
        "build/compiled.bbl",
        "refs.bib",
    }
    assert {target.bibliography_resolution_id for target in targets} == {
        "bibliography-key:same"
    }


def test_included_inline_bibliography_links_to_selected_root_bbl(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{chapter}", encoding="utf-8"
    )
    chapter_source = (
        r"\begin{remark}Use \cite{same}.\end{remark}"
        r"\begin{thebibliography}{1}\bibitem{same}Inline reference."
        r"\end{thebibliography}"
    )
    (tmp_path / "chapter.tex").write_text(chapter_source, encoding="utf-8")
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert {target.source_file_rel for target in targets} == {
        "chapter.tex",
        "main.bbl",
    }
    assert len({target.semantic_id for target in targets}) == 2
    assert len({target.bibliography_resolution_id for target in targets}) == 1


def test_compiled_bridge_does_not_hide_duplicate_bibtex_occurrences(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={First}}\n@book{same, title={Second}}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 3
    assert len(targets) == 3
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]
    assert all(target.span is not None for target in targets)


def test_compiled_bridge_does_not_choose_between_explicit_bib_resources(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{first,second}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "first.bib").write_text(
        "@article{same, title={First}}\n", encoding="utf-8"
    )
    (tmp_path / "second.bib").write_text(
        "@book{same, title={Second}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 3
    assert {target.source_file_rel for target in targets} == {
        "main.bbl",
        "first.bib",
        "second.bib",
    }
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


@pytest.mark.parametrize("duplicate_layer", ["inline", "bbl"])
def test_duplicate_compiled_layer_blocks_cross_layer_compatibility(
    tmp_path: Path,
    duplicate_layer: str,
) -> None:
    inline = (
        r"\begin{thebibliography}{2}"
        r"\bibitem{same}First inline.\bibitem{same}Second inline."
        r"\end{thebibliography}"
        if duplicate_layer == "inline"
        else ""
    )
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}" + inline,
        encoding="utf-8",
    )
    bbl = (
        r"\bibitem{same}First compiled.\bibitem{same}Second compiled."
        if duplicate_layer == "bbl"
        else r"\bibitem{same}Compiled reference."
    )
    (tmp_path / "main.bbl").write_text(bbl, encoding="utf-8")
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Source reference}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    expected_count = 4 if duplicate_layer == "inline" else 3
    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == expected_count
    assert len(targets) == expected_count
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


def test_commented_resource_is_fallback_only_while_escaped_percent_stays_active(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "% \\bibliography{a-ignored}\n"
        "\\% \\bibliography{z-active}\n"
        "\\begin{remark}Use \\cite{same}.\\end{remark}\n",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "z-active.bib").write_text(
        "@article{same, title={Active}}\n", encoding="utf-8"
    )
    (tmp_path / "a-ignored.bib").write_text(
        "@article{same, title={Commented fallback}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    targets_by_source = {target.source_file_rel: target for target in targets}
    assert set(targets_by_source) == {
        "main.bbl",
        "z-active.bib",
        "a-ignored.bib",
    }
    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert (
        targets_by_source["main.bbl"].bibliography_resolution_id
        == targets_by_source["z-active.bib"].bibliography_resolution_id
    )
    assert (
        targets_by_source["a-ignored.bib"].bibliography_resolution_id
        == targets_by_source["a-ignored.bib"].semantic_id
    )


def test_fallback_bib_does_not_join_selected_compilation(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Referenced}}\n", encoding="utf-8"
    )
    (tmp_path / "extra.bib").write_text(
        "@book{same, title={Fallback}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    targets_by_source = {target.source_file_rel: target for target in targets}
    assert set(targets_by_source) == {"main.bbl", "refs.bib", "extra.bib"}
    assert (
        targets_by_source["main.bbl"].bibliography_resolution_id
        == targets_by_source["refs.bib"].bibliography_resolution_id
    )
    assert (
        targets_by_source["extra.bib"].bibliography_resolution_id
        == targets_by_source["extra.bib"].semantic_id
    )
