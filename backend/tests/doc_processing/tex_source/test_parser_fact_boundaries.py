from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.tex_source import (
    TexCompilationArtifacts,
    extract_tex_directory,
    finalize_tex_analysis,
    prepare_tex_directory,
)
from doc_processing.tex_source.contracts import (
    SourceGraph,
    SourceSegment,
    TexDocumentPosition,
)
from doc_processing.tex_source.latex_parser import statement_extraction
from doc_processing.tex_source.latex_parser.equation_candidates import (
    extract_equation_candidates,
)
from doc_processing.tex_source.latex_parser.label_index import build_global_label_index
from doc_processing.tex_source.latex_parser.label_occurrences import (
    collect_raw_label_occurrences,
)
from doc_processing.tex_source.latex_parser.non_math_labels import (
    collect_non_math_label_objects,
    collect_non_math_label_scopes,
)
from doc_processing.tex_source.latex_parser.reference_object_facts import (
    ParsedReferenceObjectFact,
)
from doc_processing.tex_source.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)
from doc_processing.tex_source.latex_utils.statements.discovery import (
    StatementEnvironmentDiscovery,
    discover_statement_environment_types,
)
from doc_processing.tex_source.source_graph import (
    SourceCoordinateIndex,
    _mask_source_graph_comments,
)
from doc_processing.tex_source.latex_utils.syntax.comments import (
    CommentIndex,
    is_position_commented,
)


def test_comment_index_preserves_line_prefix_membership() -> None:
    text = "visible \\% percent % hidden\\command\n% whole line\nend"
    index = CommentIndex.from_text(text)

    assert [index.contains(pos) for pos in range(len(text) + 1)] == [
        is_position_commented(text, pos) for pos in range(len(text) + 1)
    ]


def test_source_coordinate_index_scopes_queries_and_preserves_occurrences() -> None:
    unrelated = tuple(
        SourceSegment(f"unrelated-{index}.tex", 0, 10, index, 0) for index in range(100)
    )
    graph = SourceGraph(
        selected_root="main.tex",
        reachable_files=("main.tex", "chapter.tex"),
        alternative_roots=(),
        source_tree_hash="hash",
        source_segments=(
            *unrelated,
            SourceSegment("chapter.tex", 0, 20, 100, 0),
            SourceSegment("chapter.tex", 0, 20, 101, 1),
        ),
    )
    index = SourceCoordinateIndex.from_graph(graph)

    assert index.positions_for_raw_offset("chapter.tex", 7) == [
        TexDocumentPosition(100, 7, 0),
        TexDocumentPosition(101, 7, 1),
    ]
    assert index.positions_for_raw_offset("chapter.tex", 20) == [
        TexDocumentPosition(101, 20, 1)
    ]
    assert len(index._by_source["chapter.tex"]) == 2


def test_bibliography_case_indexes_preserve_exact_and_ambiguity_policy(
    tmp_path: Path,
) -> None:
    registry = extract_bibliography_registry(
        tmp_path,
        {
            "main.tex": (
                r"\bibitem{Alpha}A"
                r"\bibitem{ALPHA}B"
                r"\bibitem{Single}C"
                r"\bibitem{Exact}D"
            )
        },
        {
            "alpha": "1",
            "ALPHA": "2",
            "single": "3",
            "Exact": "4",
            "exact": "5",
        },
    )

    assert registry.compatible_source_key("Alpha") == "Alpha"
    assert registry.compatible_source_key("alpha") is None
    assert registry.compatible_source_key("single") == "Single"
    assert registry["Alpha"].citation_marker is None
    assert registry["Single"].citation_marker == "3"
    assert registry["Exact"].citation_marker == "4"


def test_bibliography_reports_source_spans_across_loaded_files(tmp_path: Path) -> None:
    main_text = (
        "\\documentclass{article}\n\\bibliography{refs}\n\\bibitem{inline}Inline\n"
    )
    bbl_text = "header\n\\bibitem{bbl}Bbl\n\\entry{latex}\n"
    bib_text = "header\n@article{first, title={A}}\n@book{second, title={B}}\n"
    (tmp_path / "main.bbl").write_text(bbl_text, encoding="utf-8")
    (tmp_path / "refs.bib").write_text(bib_text, encoding="utf-8")
    registry = extract_bibliography_registry(
        tmp_path,
        {"main.tex": main_text},
        {},
    )

    assert registry["bbl"].line_span == (2, 3)
    assert registry["first"].line_span == (2, 2)
    assert registry["second"].line_span == (3, 3)


def test_reference_collectors_emit_one_typed_fact_contract(tmp_path: Path) -> None:
    tex = (
        r"\begin{equation}\label{eq:one}x=1\end{equation}"
        r"\begin{figure}\label{fig:one}\end{figure}"
        r"\begin{mystery}\label{misc:one}\end{mystery}"
        r"\bibitem{source} Source"
    )
    equation_facts = extract_equation_candidates(
        tex,
        source_file="main.tex",
        source_file_rel="main.tex",
        blocked_spans=[],
        aux_label_to_number={},
    )
    label_occurrences = collect_raw_label_occurrences({"main.tex": tex})
    non_math_facts = collect_non_math_label_objects(label_occurrences)
    label_facts = build_global_label_index(label_occurrences)
    bibliography = extract_bibliography_registry(
        tmp_path,
        {"main.tex": tex},
        {},
    )

    facts = [
        *equation_facts,
        *non_math_facts,
        *label_facts,
        *(fact for group in bibliography.candidates_by_key.values() for fact in group),
    ]
    assert facts
    assert all(isinstance(fact, ParsedReferenceObjectFact) for fact in facts)
    assert {fact.target_kind for fact in facts} >= {
        "equation",
        "figure",
        "label",
        "bibliography",
    }
    for fact in facts:
        if fact.char_span is None:
            continue
        start, end = fact.char_span
        assert tex[start:end] == fact.raw_tex


def test_raw_label_occurrences_preserve_projection_contracts() -> None:
    first = (
        "\\begin{table}\\label{shared}\\label{shared}\\end{table}\n"
        "% \\label{fig:hidden}\v\\label{fig:also-hidden}\n"
        "\\label{dup}\\label{dup}\n"
    )
    second = "\\begin{figure}\\label{shared}\\end{figure}\n\\label{dup}\n"
    contents = {"first.tex": first, "second.tex": second}
    occurrences = collect_raw_label_occurrences(
        contents,
        source_comment_masks={
            source_file: _mask_source_graph_comments(content)
            for source_file, content in contents.items()
        },
    )

    scopes = collect_non_math_label_scopes(occurrences)
    non_math = collect_non_math_label_objects(occurrences)
    global_labels = build_global_label_index(occurrences)

    assert {"fig:hidden", "fig:also-hidden"}.isdisjoint(
        item.source_label for item in occurrences
    )
    assert scopes["shared"] == "figure"
    assert [
        (item.target_kind, item.source_file_rel, item.line_span)
        for item in non_math
        if item.latex_labels == ("shared",)
    ] == [
        ("table", "first.tex", (1, 1)),
        ("figure", "second.tex", (1, 1)),
    ]
    assert [
        (item.source_file_rel, item.line_span)
        for item in global_labels
        if item.latex_labels == ("dup",)
    ] == [("first.tex", (3, 3)), ("second.tex", (2, 2))]

    first_shared = next(
        item
        for item in global_labels
        if item.source_file_rel == "first.tex" and item.latex_labels == ("shared",)
    )
    start, end = first_shared.char_span or (-1, -1)
    assert first_shared.semantic_id == f"label:first.tex:{start}:{end}"
    assert first[start:end] == first_shared.raw_tex == r"\label{shared}"
    assert first_shared.line_context == {
        "prev": "",
        "line": r"\begin{table}\label{shared}\label{shared}\end{table}",
        "next": "% \\label{fig:hidden}\v\\label{fig:also-hidden}",
    }


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("text", "text does not match"),
        ("line", "line span does not match"),
        ("source", "unknown source file"),
    ],
)
def test_finalization_validates_prepared_fact_metadata_against_loaded_source(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{figure}\\label{one}Body.\\end{figure}\n",
        encoding="utf-8",
    )
    prepared = prepare_tex_directory(tmp_path)
    assert prepared is not None
    fact = next(item for item in prepared.reference_facts if item.target_kind == "figure")
    if mutation == "text":
        corrupted = replace(fact, raw_tex="different source text")
    elif mutation == "line":
        corrupted = replace(fact, line_span=(1, 1))
    else:
        corrupted = replace(fact, source_file_rel="missing.tex")
    corrupted_prepared = replace(prepared, reference_facts=(corrupted,))

    with pytest.raises(ValueError, match=message):
        finalize_tex_analysis(corrupted_prepared, TexCompilationArtifacts())


def _prepared_statement_input(
    tex: str,
    *,
    source_file_rel: str = "main.tex",
    discovery: StatementEnvironmentDiscovery | None = None,
):
    selected_discovery = discovery or discover_statement_environment_types({})
    return statement_extraction.prepare_statement_parse_input(
        tex,
        Path(source_file_rel),
        source_file_rel=source_file_rel,
        environment_discovery=selected_discovery,
    )


def test_raw_and_prepared_statement_parsing_are_fact_equivalent() -> None:
    tex = (
        "% \\begin{lemma}Commented.\\end{lemma}\n"
        "\\newcommand{\\bt}{\\begin{theorem}}\n"
        "\\newcommand{\\et}{\\end{theorem}}\n"
        "\\bt\\label{thm:one}Claim "
        "\\begin{equation}x=y\\label{eq:one}\\end{equation}.\\et\n"
        "\\begin{proof}Proof.\\end{proof}"
    )

    raw = statement_extraction.parse_statement_facts(tex, Path("main.tex"))
    prepared = statement_extraction.parse_prepared_statement_facts(
        _prepared_statement_input(tex)
    )

    assert prepared == raw
    assert prepared[0].statement_labels == ("thm:one",)
    assert prepared[0].proof_span is not None
    assert prepared[0].contained_equations[0].labels == ("eq:one",)


def test_statement_preparation_rejects_conflicting_source_paths() -> None:
    with pytest.raises(ValueError, match="source path disagrees"):
        statement_extraction.prepare_statement_parse_input(
            r"\begin{theorem}Body.\end{theorem}",
            Path("other/first.tex"),
            source_file_rel="parts/first.tex",
            environment_discovery=discover_statement_environment_types({}),
        )


def test_factory_uses_one_discovery_for_custom_environment_type_decisions() -> None:
    tex = r"\begin{gadget}Body.\end{gadget}"
    lemma_discovery = discover_statement_environment_types(
        {"registry.tex": r"\newtheorem{gadget}{Lemma}"}
    )
    theorem_discovery = discover_statement_environment_types(
        {"registry.tex": r"\newtheorem{gadget}{Theorem}"}
    )

    lemma_prepared = _prepared_statement_input(tex, discovery=lemma_discovery)
    theorem_prepared = _prepared_statement_input(tex, discovery=theorem_discovery)

    assert [
        statement_extraction.parse_prepared_statement_facts(prepared)[0].canonical_type
        for prepared in (lemma_prepared, theorem_prepared)
    ] == ["lemma", "theorem"]


def test_statement_parser_preserves_ordered_statement_and_proof_facts() -> None:
    statement_count = 40
    tex = "\n".join(
        (
            rf"\begin{{theorem}}Statement {index}.\end{{theorem}}"
            "\n"
            r"\def\shared{value}"
            "\n"
            rf"\begin{{proof}}Proof {index}.\end{{proof}}"
        )
        for index in range(statement_count)
    )
    facts = statement_extraction.parse_statement_facts(
        tex,
        Path("main.tex"),
    )

    assert len(facts) == statement_count
    assert all(fact.proof is not None for fact in facts)
    assert [fact.statement for fact in facts] == [
        f"Statement {index}." for index in range(statement_count)
    ]
    assert [fact.proof for fact in facts] == [
        rf"\begin{{proof}}Proof {index}.\end{{proof}}"
        for index in range(statement_count)
    ]


def test_aux_bibliography_identity_is_independent_of_unrelated_targets(
    tmp_path: Path,
) -> None:
    def compiler(_source_root: Path) -> TexCompilationArtifacts:
        return TexCompilationArtifacts(
            bibliography_key_to_marker={"source": "7"},
        )

    target_ids: list[str] = []
    for name, prefix in (
        ("plain", ""),
        ("with-equation", r"\begin{equation}\tag{1}x=1\end{equation}"),
    ):
        source_root = tmp_path / name
        source_root.mkdir()
        (source_root / "main.tex").write_text(
            prefix + r"\begin{remark}See \cite{source}.\end{remark}",
            encoding="utf-8",
        )
        result = extract_tex_directory(source_root, aux_compiler=compiler)
        target_ids.append(
            next(
                target.target_id
                for target in result.reference_targets
                if target.provenance == "aux_bibcite"
            )
        )

    assert target_ids == [
        "tex-target-aux-bibliography:source",
        "tex-target-aux-bibliography:source",
    ]
