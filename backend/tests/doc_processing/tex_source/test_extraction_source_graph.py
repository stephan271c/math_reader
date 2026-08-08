from __future__ import annotations

from pathlib import Path

import pytest

import doc_processing.tex_source.extraction as tex_extraction_module
import doc_processing.tex_source.source_graph as source_graph_module
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    legacy_payload_from_result,
)
from doc_processing.tex_source import (
    AuxCompilationResult,
    TexSourceDiagnostic,
    extract_tex_directory,
    select_source_graph,
)
from doc_processing.tex_source.latex_parser import (
    equation_candidates,
    label_occurrences,
    statement_extraction,
)
from doc_processing.tex_source.latex_utils.references import bibliography
from tests.doc_processing.tex_source.extraction_scenarios import (
    FakeAuxCompiler,
)


def test_source_graph_follows_includes_and_excludes_unrelated_template(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{sections/results}\begin{document}x\end{document}",
        encoding="utf-8",
    )
    (tmp_path / "sections").mkdir()
    (tmp_path / "sections" / "results.tex").write_text(
        r"\input{cycle}\begin{theorem}Result.\end{theorem}", encoding="utf-8"
    )
    (tmp_path / "sections" / "cycle.tex").write_text(
        r"\input{results}", encoding="utf-8"
    )
    (tmp_path / "aos_sample.tex").write_text(
        r"\documentclass{article}\begin{theorem}Template.\end{theorem}",
        encoding="utf-8",
    )

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.selected_root == "main.tex"
    assert graph.reachable_files == (
        "main.tex",
        "sections/results.tex",
        "sections/cycle.tex",
    )
    assert "aos_sample.tex" not in graph.reachable_files
    assert any(item.code == "include_cycle" for item in graph.diagnostics)


def test_source_graph_only_expands_exact_include_control_words(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\input first\n"
        "\\include{second}\n"
        "\\subfile third\n"
        "\\includegraphics{figure}\n"
        "\\includepdf{appendix}\n"
        "\\includesvg{diagram}\n"
        "\\inputwrapper{wrapper}\n"
        "\\subfilecustom{custom}\n",
        encoding="utf-8",
    )
    for name in ("first", "second", "third"):
        (tmp_path / f"{name}.tex").write_text(name, encoding="utf-8")
    for name in ("graphics", "pdf", "svg", "wrapper", "custom"):
        (tmp_path / f"{name}.tex").write_text("not included", encoding="utf-8")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.reachable_files == (
        "main.tex",
        "first.tex",
        "second.tex",
        "third.tex",
    )
    assert not any(
        item.code == "include_missing_or_unsafe" for item in graph.diagnostics
    )


def test_unsupported_statement_diagnostics_are_bounded_before_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declaration_count = 250
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        + "\n".join(r"\spnewtheorem" for _ in range(declaration_count)),
        encoding="utf-8",
    )
    original_diagnostic = TexSourceDiagnostic
    prepared_diagnostic_allocations = 0

    def counted_diagnostic(**kwargs: object) -> TexSourceDiagnostic:
        nonlocal prepared_diagnostic_allocations
        prepared_diagnostic_allocations += 1
        return original_diagnostic(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        tex_extraction_module,
        "TexSourceDiagnostic",
        counted_diagnostic,
    )

    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)

    assert prepared is not None
    assert prepared.unsupported_statement_declaration_count == declaration_count
    assert prepared_diagnostic_allocations <= tex_extraction_module._MAX_DIAGNOSTICS
    assert prepared.diagnostics
    assert len(prepared.diagnostics) <= tex_extraction_module._MAX_DIAGNOSTICS
    assert all(
        diagnostic.code == "unsupported_statement_declaration_syntax"
        for diagnostic in prepared.diagnostics
    )

    result = tex_extraction_module.finalize_tex_analysis(
        prepared,
        AuxCompilationResult(),
    )

    assert result.unsupported_statement_declaration_count == declaration_count
    assert result.diagnostics
    assert len(result.diagnostics) <= tex_extraction_module._MAX_DIAGNOSTICS
    assert any(
        diagnostic.code == "unsupported_statement_declaration_syntax"
        for diagnostic in result.diagnostics
    )


def test_source_graph_traverses_reachable_style_and_ltx_dependencies(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\usepackage% package comment\n {local}\n"
        "\\input {declarations.ltx}\n"
        "\\begin{styledresult}Styled.\\end{styledresult}\n"
        "\\begin{ltxresult}Ltx.\\end{ltxresult}\n",
        encoding="utf-8",
    )
    (tmp_path / "local.sty").write_text(
        "\\newtheorem{styledresult}{Styled Result}\n", encoding="utf-8"
    )
    (tmp_path / "declarations.ltx").write_text(
        "\\newtheorem{ltxresult}{Ltx Result}\n", encoding="utf-8"
    )
    (tmp_path / "unrelated.sty").write_text(
        "\\newtheorem{unrelated}{Unrelated}\n", encoding="utf-8"
    )

    graph = select_source_graph(tmp_path)
    result = extract_tex_directory(tmp_path)

    assert graph is not None
    assert graph.reachable_files == (
        "main.tex",
        "local.sty",
        "declarations.ltx",
    )
    assert "unrelated.sty" not in graph.reachable_files
    assert [statement.raw_tex for statement in result.statements] == ["Styled.", "Ltx."]
    assert [statement.canonical_type for statement in result.statements] == [
        "other",
        "other",
    ]
    assert [statement.display_type for statement in result.statements] == [
        "Styled Result",
        "Ltx Result",
    ]
    assert [statement.type_mapping for statement in result.statements] == [
        "neutral",
        "neutral",
    ]


def test_source_type_contract_preserves_exact_construction_and_neutral_custom(
    tmp_path: Path,
) -> None:
    source = (
        "\\newtheorem % gap\n {construction} {Construction}\n"
        "\\newtheorem{gadget}{Gadget}\n"
        "\\begin % gap\n {construction}Built.\\end {construction}\n"
        "\\begin{gadget}Custom.\\end{gadget}\n"
    )
    (tmp_path / "paper.tex").write_text(source, encoding="utf-8")

    result = extract_tex_directory(tmp_path)

    construction, custom = result.statements
    assert construction.canonical_type == "construction"
    assert construction.source_environment == "construction"
    assert construction.source_title == "Construction"
    assert construction.display_type == "Construction"
    assert construction.type_mapping == "exact"
    assert source[construction.span.char_start : construction.span.char_end] == "Built."
    assert custom.canonical_type == "other"
    assert custom.source_environment == "gadget"
    assert custom.source_title == "Gadget"
    assert custom.display_type == "Gadget"
    assert custom.type_mapping == "neutral"


def test_source_graph_supports_import_subimport_and_local_requirepackage(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\RequirePackage{shared}\n"
        "\\import{chapters/}{first}\n"
        "\\subimport{chapters/}{second.ltx}\n",
        encoding="utf-8",
    )
    (tmp_path / "shared.sty").write_text("shared", encoding="utf-8")
    (tmp_path / "chapters").mkdir()
    (tmp_path / "chapters" / "first.tex").write_text("first", encoding="utf-8")
    (tmp_path / "chapters" / "second.ltx").write_text("second", encoding="utf-8")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.reachable_files == (
        "main.tex",
        "shared.sty",
        "chapters/first.tex",
        "chapters/second.ltx",
    )


def test_source_graph_only_admits_a_named_extensionless_dependency(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{literal-fragment}", encoding="utf-8"
    )
    (tmp_path / "literal-fragment").write_text(
        "\\begin{theorem}Named.\\end{theorem}", encoding="utf-8"
    )
    (tmp_path / "unrelated-fragment").write_text(
        "\\begin{theorem}Unrelated.\\end{theorem}", encoding="utf-8"
    )

    graph = select_source_graph(tmp_path)
    result = extract_tex_directory(tmp_path)

    assert graph is not None
    assert graph.reachable_files == ("main.tex", "literal-fragment")
    assert [statement.raw_tex for statement in result.statements] == ["Named."]


def test_source_graph_bounds_unsafe_dynamic_missing_and_symlink_dependencies(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\input{\\computed}\n"
        "\\input{../outside}\n"
        "\\input{/absolute}\n"
        "\\input{missing}\n"
        "\\input{cycle}\n"
        "\\input{linked-fragment}\n"
        "\\InputIfFileExists{conditional.tex}{}{}\n",
        encoding="utf-8",
    )
    (tmp_path / "cycle.tex").write_text("\\input{main}", encoding="utf-8")
    (tmp_path / "linked-fragment").symlink_to(tmp_path / "main.tex")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.reachable_files == ("main.tex", "cycle.tex")
    diagnostic_codes = {diagnostic.code for diagnostic in graph.diagnostics}
    assert diagnostic_codes >= {
        "dependency_dynamic_path",
        "dependency_unsafe_path",
        "dependency_missing",
        "dependency_command_unsupported",
        "include_cycle",
        "source_symlink_ignored",
    }
    assert all("computed" not in diagnostic.message for diagnostic in graph.diagnostics)


def test_source_graph_ignores_dependencies_inside_inactive_or_protected_syntax(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\newcommand{\\setup}{\\input{macro-hidden}}\n"
        "\\begin{verbatim}\\input{verbatim-hidden}\\end{verbatim}\n"
        "\\IfFileExists{probe}{\\input{conditional-hidden}}{}\n"
        "\\input{visible}\n",
        encoding="utf-8",
    )
    for name in (
        "macro-hidden.tex",
        "verbatim-hidden.tex",
        "conditional-hidden.tex",
        "visible.tex",
    ):
        (tmp_path / name).write_text(name, encoding="utf-8")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.reachable_files == ("main.tex", "visible.tex")
    assert {diagnostic.code for diagnostic in graph.diagnostics} >= {
        "dependency_command_unsupported"
    }


def test_source_graph_retains_lf_only_comment_semantics(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "% hidden through vertical tab\v\\input{hidden}\nvisible",
        encoding="utf-8",
    )
    (tmp_path / "hidden.tex").write_text("hidden", encoding="utf-8")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.selected_root == "main.tex"
    assert graph.reachable_files == ("main.tex",)


def test_source_graph_preserves_source_admission_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\begin{document}x\\end{document}",
        encoding="utf-8",
    )
    unreadable = tmp_path / "unreadable.tex"
    unreadable.write_text("unreadable", encoding="utf-8")
    oversized = tmp_path / "00README-oversized.tex"
    with oversized.open("wb") as stream:
        stream.truncate(64 * 1024 * 1024 + 1)
    (tmp_path / "linked.tex").symlink_to(tmp_path / "main.tex")
    original_read_text = Path.read_text

    def fail_unreadable(path: Path, *args, **kwargs):
        if path == unreadable:
            raise PermissionError("fixture")
        if path == oversized:
            pytest.fail("rejected TeX README re-entered through root hints")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_unreadable)

    graph = select_source_graph(tmp_path)

    assert graph is not None
    diagnostics = {(item.code, item.source_file) for item in graph.diagnostics}
    assert ("source_file_unreadable", "unreadable.tex") in diagnostics
    assert ("source_file_too_large", "00README-oversized.tex") in diagnostics
    assert ("source_symlink_ignored", "linked.tex") in diagnostics


def test_source_graph_ignores_generated_sources_but_keeps_include_order(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n\\input{zeta}\n\\input{alpha}\n",
        encoding="utf-8",
    )
    (tmp_path / "zeta.tex").write_text(
        "\\begin{theorem}First.\\end{theorem}\n", encoding="utf-8"
    )
    (tmp_path / "alpha.tex").write_text(
        "\\begin{theorem}Second.\\end{theorem}\n", encoding="utf-8"
    )
    (tmp_path / "__latexindent_temp.tex").write_text(
        "\\documentclass{article}\\begin{theorem}Temporary.\\end{theorem}",
        encoding="utf-8",
    )
    (tmp_path / "paper-backup.tex").write_text(
        "\\documentclass{article}\\begin{theorem}Backup.\\end{theorem}",
        encoding="utf-8",
    )

    graph = select_source_graph(tmp_path)
    result = extract_tex_directory(tmp_path)

    assert graph is not None
    assert graph.selected_root == "main.tex"
    assert graph.reachable_files == ("main.tex", "zeta.tex", "alpha.tex")
    assert set(graph.alternative_roots) == {"alpha.tex", "zeta.tex"}
    assert {(item.code, item.source_file) for item in graph.diagnostics} >= {
        ("generated_source_ignored", "__latexindent_temp.tex"),
        ("generated_source_ignored", "paper-backup.tex"),
    }
    assert [item.raw_tex for item in result.statements] == ["First.", "Second."]
    assert legacy_payload_from_result(result, paper_id="fixture")[
        "source_files_rel"
    ] == ["main.tex", "zeta.tex", "alpha.tex"]


def test_generated_sources_do_not_enter_deterministic_fragment_fallback(
    tmp_path: Path,
) -> None:
    (tmp_path / "zeta.tex").write_text("zeta", encoding="utf-8")
    (tmp_path / "alpha.tex").write_text("alpha", encoding="utf-8")
    (tmp_path / "notes-backup.tex").write_text("backup", encoding="utf-8")
    (tmp_path / "__latexindent_temp.tex").write_text("temporary", encoding="utf-8")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.selected_root == "alpha.tex"
    assert graph.reachable_files == ("alpha.tex", "zeta.tex")
    assert graph.alternative_roots == ("zeta.tex",)
    assert {item.code for item in graph.diagnostics} >= {
        "generated_source_ignored",
        "root_fallback",
    }


def test_extraction_reads_masks_and_builds_label_and_containment_indexes_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = {
        "main.tex": (
            "\\documentclass{article}\n"
            "% \\input{ignored}\n"
            "escaped \\% remains visible\n"
            "\\input{section}\n"
            "\\begin{document}x\\end{document}\n"
        ),
        "section.tex": "\\begin{theorem}Result.\\end{theorem}\n",
        "unrelated.tex": "fragment\n",
        "00README.tex": "Compile main.tex\n",
    }
    for relative, text in sources.items():
        (tmp_path / relative).write_text(text, encoding="utf-8")

    reads: dict[str, int] = {}
    masks: dict[str, int] = {}
    graph_masks: dict[str, int] = {}
    label_scans: dict[str, int] = {}
    containment_sweeps: dict[str, int] = {}
    statement_preparations: dict[str, int] = {}
    original_read_text = Path.read_text
    original_mask = source_graph_module.mask_latex_comments
    original_graph_mask = source_graph_module._mask_source_graph_comments
    original_label_scan = label_occurrences._scan_file_label_occurrences
    original_containment_sweep = statement_extraction._associate_contained_equations
    original_statement_preparation = tex_extraction_module.prepare_statement_parse_input

    def counted_read_text(path: Path, *args, **kwargs):
        if path.parent == tmp_path and path.suffix == ".tex":
            reads[path.name] = reads.get(path.name, 0) + 1
        return original_read_text(path, *args, **kwargs)

    def counted_mask(text: str) -> str:
        masks[text] = masks.get(text, 0) + 1
        return original_mask(text)

    def counted_graph_mask(text: str) -> str:
        graph_masks[text] = graph_masks.get(text, 0) + 1
        return original_graph_mask(text)

    def reject_reindex(*args, **kwargs):
        pytest.fail("an admitted TeX source rebuilt its line-position index")

    def counted_label_scan(source_file_rel: str, content: str, **kwargs):
        label_scans[source_file_rel] = label_scans.get(source_file_rel, 0) + 1
        return original_label_scan(source_file_rel, content, **kwargs)

    def counted_containment_sweep(statements, **kwargs):
        tex_content = kwargs["tex_content"]
        containment_sweeps[tex_content] = containment_sweeps.get(tex_content, 0) + 1
        return original_containment_sweep(statements, **kwargs)

    def counted_statement_preparation(*args, **kwargs):
        source_file_rel = kwargs["source_file_rel"]
        statement_preparations[source_file_rel] = (
            statement_preparations.get(source_file_rel, 0) + 1
        )
        return original_statement_preparation(*args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read_text)
    monkeypatch.setattr(source_graph_module, "mask_latex_comments", counted_mask)
    monkeypatch.setattr(
        source_graph_module, "_mask_source_graph_comments", counted_graph_mask
    )
    monkeypatch.setattr(
        label_occurrences, "_scan_file_label_occurrences", counted_label_scan
    )
    monkeypatch.setattr(
        statement_extraction,
        "_associate_contained_equations",
        counted_containment_sweep,
    )
    monkeypatch.setattr(
        tex_extraction_module,
        "prepare_statement_parse_input",
        counted_statement_preparation,
    )
    for module in (equation_candidates, label_occurrences):
        monkeypatch.setattr(module, "line_positions", reject_reindex)
    monkeypatch.setattr(bibliography, "mask_latex_comments", reject_reindex)

    result = extract_tex_directory(tmp_path)

    assert result.reachable_files == ("main.tex", "section.tex")
    assert reads == {relative: 1 for relative in sources}
    assert masks == {text: 1 for text in sources.values()}
    assert graph_masks == {text: 1 for text in sources.values()}
    assert statement_preparations == {"main.tex": 1, "section.tex": 1}
    assert label_scans == {"main.tex": 1, "section.tex": 1}
    assert containment_sweeps == {
        sources["main.tex"]: 1,
        sources["section.tex"]: 1,
    }


def test_typed_extraction_retains_display_numbers_and_delayed_proof_ownership(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{claim}{Claim}
\begin{document}
\begin{claim}\label{main}Every bounded orbit converges.\end{claim}
\begin{lemma}\label{helper}The helper is finite.\end{lemma}
\begin{proof}[Proof of Theorem~\ref{main}]
Apply Lemma~\ref{helper} and conclude.
\end{proof}
\begin{proof}A delayed proof with no named owner.\end{proof}
\end{document}
""",
        encoding="utf-8",
    )
    labels = {"main": "4.2", "helper": "4.3"}
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number=labels,
        )
    )
    labels["main"] = "wrong"
    labels["late"] = "9.9"

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert result.status == "available"
    assert [statement.canonical_type for statement in result.statements] == [
        "claim",
        "lemma",
    ]
    assert result.statements[0].environment_name == "claim"
    assert result.statements[0].latex_label == "main"
    assert result.statements[0].display_number == "4.2"
    assert compiler.received is not None
    assert compiler.received == tmp_path
    assert compiler.calls == [tmp_path]

    delayed = next(
        proof for proof in result.proof_candidates if proof.title is not None
    )
    assert delayed.ownership.status == "failed"
    assert delayed.ownership.claim_kind == "source_label"
    assert delayed.ownership.method is None
    assert delayed.ownership.failure == "conflicting"
    assert delayed.ownership.owner_statement_id is None
    assert delayed.ownership.claim_labels == ("main",)
    unowned = next(
        proof for proof in result.proof_candidates if "no named owner" in proof.raw_tex
    )
    assert unowned.ownership.status == "none"
    assert unowned.ownership.owner_statement_id is None
    assert any(
        mention.owner_id == delayed.proof_id and mention.target_ids
        for mention in result.reference_mentions
    )

    legacy = legacy_payload_from_result(result, paper_id="synthetic-paper")
    assert "display_number" not in legacy["statements"][0]
    assert legacy["source_files_rel"] == ["main.tex"]


def test_explicit_proof_before_owner_keeps_exact_label_ownership(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}\begin{document}
\begin{proof}[Proof of Theorem~\ref{later}]Too early.\end{proof}
\begin{theorem}\label{later}Later theorem.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)

    proof = result.proof_candidates[0]
    assert proof.ownership.status == "resolved"
    assert proof.ownership.failure is None
    assert proof.ownership.method == "exact_source_label"
    assert proof.ownership.owner_statement_id == result.statements[0].tex_id


def test_proof_source_label_does_not_trim_a_subitem_locator(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{thm}Base theorem.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{thm(a)}]No owner.\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    ownership = result.proof_candidates[0].ownership

    assert result.statements[0].latex_label == "thm"
    assert ownership.status == "failed"
    assert ownership.claim_kind == "source_label"
    assert ownership.claim_labels == ("thm(a)",)
    assert ownership.failure == "unresolved"
    assert ownership.owner_statement_id is None


def test_exact_punctuated_source_label_resolves_with_aux_metadata(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{Thm.A(a)}Exact theorem.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{Thm.A(a)}]Exact proof.\end{proof}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"Thm.A(a)": "4.2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    statement = result.statements[0]
    ownership = result.proof_candidates[0].ownership

    assert statement.latex_label == "Thm.A(a)"
    assert statement.display_number == "4.2"
    assert ownership.status == "resolved"
    assert ownership.method == "exact_source_label"
    assert ownership.claim_labels == ("Thm.A(a)",)
    assert ownership.owner_statement_id == statement.tex_id


def test_statement_source_aliases_are_exact_and_ordered_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aliases = ("thm", "(thm)", "[thm]", "thm(a)", "Thm")
    declarations = "".join(
        [r"\label{thm}", r"\label{thm}"]
        + [rf"\label{{{label}}}" for label in aliases[1:]]
    )
    proofs = "".join(
        rf"\begin{{proof}}[Proof of Theorem~\ref{{{label}}}]Proof {index}.\end{{proof}}"
        for index, label in enumerate(aliases)
    )
    (tmp_path / "main.tex").write_text(
        rf"\begin{{theorem}}{declarations}Exact aliases.\end{{theorem}}{proofs}",
        encoding="utf-8",
    )
    owner_index_calls = {"labels": 0}
    original_label_index = tex_extraction_module._owner_label_index

    def counting_label_index(*args: object, **kwargs: object) -> object:
        owner_index_calls["labels"] += 1
        return original_label_index(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        tex_extraction_module, "_owner_label_index", counting_label_index
    )
    result = extract_tex_directory(tmp_path)
    statement = result.statements[0]

    assert statement.source_labels == aliases
    assert all(
        proof.ownership.status == "resolved"
        and proof.ownership.owner_statement_id == statement.tex_id
        and proof.ownership.method == "exact_source_label"
        for proof in result.proof_candidates
    )
    command_mentions = [
        mention
        for mention in result.reference_mentions
        if mention.command == "ref" and mention.owner_kind == "proof"
    ]
    assert [mention.labels[0] for mention in command_mentions] == list(aliases)
    assert all(mention.resolution_status == "linked" for mention in command_mentions)
    assert owner_index_calls == {"labels": 1}
    assert not hasattr(tex_extraction_module, "_owner_number_index")


def test_case_distinct_source_labels_and_aux_entries_resolve_independently(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{x}Lower owner.\end{theorem}"
        r"\begin{theorem}\label{X}Upper owner.\end{theorem}"
        r"\begin{remark}Use \ref{x} and \ref{X}.\end{remark}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"x": "1", "X": "2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex in {r"\ref{x}", r"\ref{X}"}
    ]
    targets = {target.target_id: target for target in result.reference_targets}

    assert [statement.display_number for statement in result.statements[:2]] == [
        "1",
        "2",
    ]
    assert [mention.labels for mention in mentions] == [("x",), ("X",)]
    assert [mention.resolution_status for mention in mentions] == ["linked", "linked"]
    assert [targets[mention.target_ids[0]].statement_id for mention in mentions] == [
        statement.tex_id for statement in result.statements[:2]
    ]


@pytest.mark.parametrize("distinct_label", ["Thm", "(thm)", "[thm]", "thm(a)"])
def test_distinct_source_label_cannot_redirect_proof_ownership(
    tmp_path: Path, distinct_label: str
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{thm}Owner.\end{theorem}"
        rf"\begin{{proof}}[Proof of Theorem~\ref{{{distinct_label}}}]"
        r"Distinct key.\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    ownership = result.proof_candidates[0].ownership

    assert ownership.status == "failed"
    assert ownership.failure == "unresolved"
    assert ownership.claim_labels == (distinct_label,)


def test_duplicate_exact_source_label_preserves_typed_failure(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{same}First.\end{theorem}"
        r"\begin{theorem}\label{same}Second.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{same}]Duplicate.\end{proof}",
        encoding="utf-8",
    )

    ownership = extract_tex_directory(tmp_path).proof_candidates[0].ownership

    assert ownership.status == "failed"
    assert ownership.claim_kind == "source_label"
    assert ownership.claim_labels == ("same",)
    assert ownership.failure == "duplicate"


def test_secondary_direct_statement_label_can_own_a_proof(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{primary}\label{alias(a)}Exact theorem.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{alias(a)}]Alias proof.\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    ownership = result.proof_candidates[0].ownership

    assert result.statements[0].latex_label == "primary"
    assert ownership.status == "resolved"
    assert ownership.method == "exact_source_label"
    assert ownership.claim_labels == ("alias(a)",)
    assert ownership.owner_statement_id == result.statements[0].tex_id


def test_multiple_explicit_owner_clauses_preserve_conflicting_claims(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{first}First.\end{theorem}"
        r"\begin{theorem}\label{second}Second.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{first} and Theorem~\ref{second}]"
        r"Conflicting proof.\end{proof}",
        encoding="utf-8",
    )

    ownership = extract_tex_directory(tmp_path).proof_candidates[0].ownership

    assert ownership.status == "failed"
    assert ownership.claim_kind == "source_label"
    assert ownership.claim_labels == ("first", "second")
    assert ownership.failure == "conflicting"
    assert ownership.owner_statement_id is None


@pytest.mark.parametrize("aux_status", ["unavailable", "failed", "timed_out"])
def test_aux_failure_preserves_structural_statements(
    tmp_path: Path,
    aux_status: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\begin{theorem}Structural theorem.\end{theorem}", encoding="utf-8"
    )
    compiler = FakeAuxCompiler(AuxCompilationResult(status=aux_status))  # type: ignore[arg-type]

    first = extract_tex_directory(tmp_path, aux_compiler=compiler)
    second = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert len(first.statements) == 1
    assert first.statements == second.statements
    assert first.statements[0].display_number is None


def test_unexpected_aux_adapter_failure_is_coarse_and_nonfatal(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\begin{theorem}Structural theorem.\end{theorem}", encoding="utf-8"
    )

    def crashing_compiler(_source_root: Path) -> AuxCompilationResult:
        raise RuntimeError("private compiler detail")

    result = extract_tex_directory(tmp_path, aux_compiler=crashing_compiler)

    assert len(result.statements) == 1
    assert result.statements[0].raw_tex == "Structural theorem."
    assert result.aux.status == "failed"
    assert result.aux.attempt_count == 0
    assert result.aux.had_errors is True
    assert result.aux.diagnostics == (
        TexSourceDiagnostic(
            code="aux_compiler_contract_failure",
            message="AUX compiler adapter failed: RuntimeError",
        ),
    )


def test_prepared_finalization_reuses_parsed_facts_and_matches_one_shot_enrichment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}"
        r"\begin{theorem}\label{owner}Owner.\end{theorem}"
        r"\begin{equation}\label{eq:one}x=y\end{equation}"
        r"\begin{proof}[Proof of Theorem 4.2]Use \eqref{eq:one}.\end{proof}"
        r"\begin{thebibliography}{9}\bibitem{key}Reference\end{thebibliography}",
        encoding="utf-8",
    )
    aux = AuxCompilationResult(
        status="available",
        attempt_count=1,
        engine="fixture",
        label_to_display_number={"owner": "4.2", "eq:one": "5.1"},
        bibliography_key_to_marker={"key": "7"},
    )
    expected = extract_tex_directory(tmp_path, aux_compiler=lambda _root: aux)
    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)
    assert prepared is not None
    assert prepared.coordinates is not None
    assert all(
        not Path(fact.source_file_path).is_absolute()
        for fact in prepared.statement_facts
    )

    def reject_stable_reparse(*args, **kwargs):
        pytest.fail("prepared finalization repeated stable TeX parsing")

    monkeypatch.setattr(
        tex_extraction_module,
        "extract_reference_mentions_from_text",
        reject_stable_reparse,
    )
    monkeypatch.setattr(
        tex_extraction_module, "_proof_contracts", reject_stable_reparse
    )
    monkeypatch.setattr(
        tex_extraction_module,
        "_statement_reference_facts",
        reject_stable_reparse,
    )

    result = tex_extraction_module.finalize_tex_analysis(prepared, aux)

    assert result == expected
    assert result.statements[0].display_number == "4.2"
    assert result.proof_candidates[0].ownership.status == "resolved"
    assert any(
        target.latex_label == "eq:one" and target.display_number == "5.1"
        for target in result.reference_targets
    )
    assert any(
        target.bibliography_key == "key" and target.citation_marker == "7"
        for target in result.reference_targets
    )


def test_root_fallback_invokes_aux_once_and_uses_partial_mappings(
    tmp_path: Path,
) -> None:
    (tmp_path / "fragment.tex").write_text(
        r"\begin{theorem}\label{fragment}Fragment theorem.\end{theorem}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"fragment": "7"},
            had_errors=True,
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert len(result.statements) == 1
    assert result.statements[0].display_number == "7"
    assert compiler.calls == [tmp_path]
    assert result.aux.status == "available"
    assert result.aux.had_errors is True
    assert {item.code for item in result.diagnostics} >= {"root_fallback"}


def test_statements_follow_nested_and_repeated_include_expansion(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{theorem}A\\end{theorem}\n"
        "\\input{sub}\n"
        "\\begin{theorem}B\\end{theorem}\n"
        "\\input{sub}\n",
        encoding="utf-8",
    )
    (tmp_path / "sub.tex").write_text(
        "\\begin{lemma}C\\end{lemma}\n\\input{deep}\n\\begin{lemma}D\\end{lemma}\n",
        encoding="utf-8",
    )
    (tmp_path / "deep.tex").write_text(
        "\\begin{proposition}E\\end{proposition}\n", encoding="utf-8"
    )

    first = extract_tex_directory(tmp_path)
    second = extract_tex_directory(tmp_path)

    assert [item.raw_tex for item in first.statements] == [
        "A",
        "C",
        "E",
        "D",
        "B",
        "C",
        "E",
        "D",
    ]
    assert first == second
    assert [item.document_position for item in first.statements] == sorted(
        item.document_position for item in first.statements
    )


def test_included_proof_before_later_owner_keeps_exact_label_ownership(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{early}"
        "\\begin{theorem}\\label{later}Later.\\end{theorem}",
        encoding="utf-8",
    )
    (tmp_path / "early.tex").write_text(
        "\\begin{proof}[Proof of Theorem~\\ref{later}]Early.\\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)

    ownership = result.proof_candidates[0].ownership
    assert ownership.status == "resolved"
    assert ownership.failure is None
    assert ownership.owner_statement_id == result.statements[0].tex_id


def test_unlabeled_proof_before_theorem_remains_unowned(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{proof}No structural owner.\end{proof}"
        r"\begin{theorem}Later theorem.\end{theorem}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)

    ownership = result.proof_candidates[0].ownership
    assert ownership.status == "none"
    assert ownership.owner_statement_id is None


def test_alias_normalization_retains_exact_raw_spans(tmp_path: Path) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\newcommand{\\bt}{\\begin{theorem}}\n"
        "\\newcommand{\\etx}{\\end{theorem}}\n"
        "\\bt Raw body with \\ref{other}.\\etx\n"
        "\\begin{lemma}\\label{other}Other.\\end{lemma}\n"
        "\\begin{proof}Use \\ref{other}.\\end{proof}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    result = extract_tex_directory(tmp_path)

    for statement in result.statements:
        assert (
            raw[statement.span.char_start : statement.span.char_end]
            == statement.raw_tex
        )
    for proof in result.proof_candidates:
        assert raw[proof.span.char_start : proof.span.char_end] == proof.raw_tex
    for mention in result.reference_mentions:
        assert raw[mention.span.char_start : mention.span.char_end] == mention.raw_tex


def test_reachable_files_keep_their_own_prepared_statement_coordinates(
    tmp_path: Path,
) -> None:
    main = (
        "\\documentclass{article}\n\\input{child}\n"
        "\\begin{theorem}Main body.\\end{theorem}\n"
    )
    child = (
        "\\newcommand{\\bl}{\\begin{lemma}}\n"
        "\\newcommand{\\el}{\\end{lemma}}\n"
        "\\bl Child body.\\el\n"
    )
    (tmp_path / "main.tex").write_text(main, encoding="utf-8")
    (tmp_path / "child.tex").write_text(child, encoding="utf-8")

    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)

    assert prepared is not None
    assert {fact.source_file_rel for fact in prepared.statement_facts} == {
        "main.tex",
        "child.tex",
    }
    for fact in prepared.statement_facts:
        source = prepared.source_texts[fact.source_file_rel]
        assert source[slice(*fact.statement_span)] == fact.statement
        assert source[slice(*fact.environment_span)].startswith(("\\begin", "\\bl"))


def test_independently_discovered_owned_proof_keeps_references(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{owner}Owner.\\end{theorem}\n"
        "Separating prose prevents structural adjacency.\n"
        "\\begin{lemma}\\label{helper}Helper.\\end{lemma}\n"
        "More separating prose.\n"
        "\\begin{proof}[Proof of Theorem~\\ref{owner}]"
        "Use \\ref{helper}.\\end{proof}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    proof = result.proof_candidates[0]
    proof_mentions = [
        mention
        for mention in result.reference_mentions
        if mention.owner_id == proof.proof_id
    ]

    assert proof.ownership.status == "resolved"
    assert proof.ownership.claim_kind == "source_label"
    assert {mention.labels for mention in proof_mentions} == {("owner",), ("helper",)}
    assert all(mention.target_ids for mention in proof_mentions)


def test_prepared_containment_distinguishes_statement_proof_and_outside_equations(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{equation}\\label{eq:before}a=0\\end{equation}\n"
        "\\begin{theorem}\\label{thm:one}One "
        "\\begin{equation}\\label{eq:statement}a=1\\end{equation}"
        "\\end{theorem}\n"
        "\\begin{proof}Proof "
        "\\begin{equation}\\label{eq:proof}a=2\\end{equation}"
        "\\end{proof}\n"
        "\\begin{equation}\\label{eq:between}a=3\\end{equation}\n"
        "\\begin{lemma}\\label{lem:two}Two.\\end{lemma}\n"
        "\\begin{equation}\\label{eq:after}a=4\\end{equation}\n",
        encoding="utf-8",
    )

    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)

    assert prepared is not None
    assert [fact.latex_label for fact in prepared.statement_facts] == [
        "thm:one",
        "lem:two",
    ]
    assert [
        (equation.owner_region, equation.labels)
        for equation in prepared.statement_facts[0].contained_equations
    ] == [
        ("statement", ("eq:statement",)),
        ("proof", ("eq:proof",)),
    ]
    assert prepared.statement_facts[1].contained_equations == ()
    assert prepared.statement_reference_facts[0].equation_labels == (
        "eq:statement",
        "eq:proof",
    )
    assert prepared.statement_reference_facts[1].equation_labels == ()
    assert [
        fact.latex_labels
        for fact in prepared.reference_facts
        if fact.target_kind == "equation"
    ] == [("eq:before",), ("eq:between",), ("eq:after",)]
