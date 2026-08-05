from dataclasses import replace
import inspect
from pathlib import Path
from typing import cast

import pytest

from doc_processing.tex_source import extract_tex_directory
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ReferenceTargetKind,
    SourceGraph,
    SourceSegment,
    TexDocumentPosition,
    TexReferenceTarget,
    TexSourceSpan,
)
from doc_processing.tex_source.extraction import _canonical_parser_targets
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
    ReferenceObjectProvenance,
)
from doc_processing.tex_source.latex_utils.references import (
    bibliography as bibliography_module,
)
from doc_processing.tex_source.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)
from doc_processing.tex_source.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases_with_map,
)
from doc_processing.tex_source.latex_utils.statements.context import line_positions
from doc_processing.tex_source.latex_utils.statements.discovery import (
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
from doc_processing.tex_source.latex_utils.syntax.environments import (
    scan_latex_document,
)
from doc_processing.tex_source.latex_utils.syntax.math_spans import EQUATION_ENV_NAMES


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


def test_bibliography_builds_line_starts_once_per_loaded_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main_text = (
        "\\documentclass{article}\n\\bibliography{refs}\n\\bibitem{inline}Inline\n"
    )
    bbl_text = "header\n\\bibitem{bbl}Bbl\n\\entry{latex}\n"
    bib_text = "header\n@article{first, title={A}}\n@book{second, title={B}}\n"
    (tmp_path / "main.bbl").write_text(bbl_text, encoding="utf-8")
    (tmp_path / "refs.bib").write_text(bib_text, encoding="utf-8")
    calls: dict[str, int] = {}
    original = bibliography_module._line_starts

    def counting_line_starts(text: str) -> tuple[int, ...]:
        calls[text] = calls.get(text, 0) + 1
        return original(text)

    monkeypatch.setattr(bibliography_module, "_line_starts", counting_line_starts)

    registry = extract_bibliography_registry(
        tmp_path,
        {"main.tex": main_text},
        {},
        source_line_starts={"main.tex": original(main_text)},
    )

    assert calls == {bbl_text: 1, bib_text: 1}
    assert registry["second"].line_span == (3, 3)
    assert registry.source_line_starts == {
        "main.bbl": original(bbl_text),
        "refs.bib": original(bib_text),
    }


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


def test_incomplete_reference_facts_fail_at_the_typed_boundary() -> None:
    with pytest.raises(ValueError, match="unknown parser reference-object kind"):
        ParsedReferenceObjectFact(
            target_kind="statement",
            semantic_id="statement:main.tex:0:1",
            source_file_rel="main.tex",
            raw_tex="x",
        )
    with pytest.raises(ValueError, match="unknown parser reference-object kind"):
        ParsedReferenceObjectFact(
            target_kind=cast(ReferenceTargetKind, "bogus"),
            semantic_id="bogus:main.tex:0:1",
            source_file_rel="main.tex",
            raw_tex="x",
            latex_labels=("one",),
        )
    with pytest.raises(ValueError, match="require exact line metadata"):
        ParsedReferenceObjectFact(
            target_kind="label",
            semantic_id="label:main.tex:0:1",
            source_file_rel="main.tex",
            raw_tex="x",
            char_span=(0, 1),
            latex_labels=("one",),
        )
    with pytest.raises(ValueError, match="require a label or display number"):
        ParsedReferenceObjectFact(
            target_kind="equation",
            semantic_id="equation:main.tex:0:1",
            source_file_rel="main.tex",
            raw_tex="x",
        )
    with pytest.raises(ValueError, match="require a bibliography key"):
        ParsedReferenceObjectFact(
            target_kind="bibliography",
            semantic_id="bibliography:main.tex:0:1",
            source_file_rel="main.tex",
            raw_tex="x",
        )
    with pytest.raises(ValueError, match="exactly one source label"):
        ParsedReferenceObjectFact(
            target_kind="label",
            semantic_id="label:main.tex:0:1",
            source_file_rel="main.tex",
            raw_tex="x",
            latex_labels=("one", "two"),
        )


def test_source_fact_metadata_is_validated_against_loaded_source() -> None:
    source = "first line\n\\label{one}\n"
    graph = SourceGraph(
        selected_root="main.tex",
        reachable_files=("main.tex",),
        alternative_roots=(),
        source_tree_hash="fixture",
    )
    common = {
        "target_kind": "label",
        "semantic_id": "label:main.tex:11:22",
        "source_file_rel": "main.tex",
        "char_span": (11, 22),
        "latex_labels": ("one",),
    }

    with pytest.raises(ValueError, match="text does not match"):
        _canonical_parser_targets(
            statements=(),
            facts=[
                ParsedReferenceObjectFact(
                    **common,
                    raw_tex=r"\label{two}",
                    line_span=(2, 2),
                )
            ],
            aux_label_to_number={},
            source_texts={"main.tex": source},
            graph=graph,
        )

    with pytest.raises(ValueError, match="line span does not match"):
        _canonical_parser_targets(
            statements=(),
            facts=[
                ParsedReferenceObjectFact(
                    **common,
                    raw_tex=r"\label{one}",
                    line_span=(1, 1),
                )
            ],
            aux_label_to_number={},
            source_texts={"main.tex": source},
            graph=graph,
        )

    with pytest.raises(ValueError, match="unknown source file"):
        _canonical_parser_targets(
            statements=(),
            facts=[
                ParsedReferenceObjectFact(
                    **common,
                    raw_tex=r"\label{one}",
                    line_span=(2, 2),
                )
            ],
            aux_label_to_number={},
            source_texts={},
            graph=graph,
        )


def test_only_explicitly_synthetic_facts_can_be_spanless() -> None:
    with pytest.raises(ValueError, match="require an exact source span"):
        ParsedReferenceObjectFact(
            target_kind="bibliography",
            semantic_id="bibliography:missing",
            source_file_rel="refs.bib",
            raw_tex="@entry{missing}",
            bibliography_key="missing",
            bibliography_resolution_id="bibliography-key:missing",
        )

    fact = ParsedReferenceObjectFact(
        target_kind="bibliography",
        semantic_id="aux-bibliography:missing",
        source_file_rel="_aux",
        raw_tex="@aux{missing}",
        bibliography_key="missing",
        citation_marker="7",
        bibliography_resolution_id="bibliography-key:missing",
        provenance="aux_bibcite",
    )
    assert fact.char_span is None
    assert fact.line_span is None


def test_reference_fact_provenance_is_closed_and_cannot_bypass_spans() -> None:
    with pytest.raises(ValueError, match="unknown parser reference-object provenance"):
        ParsedReferenceObjectFact(
            target_kind="bibliography",
            semantic_id="bibliography:refs.bib:fake:0:12",
            source_file_rel="refs.bib",
            raw_tex="@entry{fake}",
            bibliography_key="fake",
            bibliography_resolution_id="bibliography-key:fake",
            provenance=cast(ReferenceObjectProvenance, "source_regsitry"),
        )

    for changed in (
        {"source_file_rel": "refs.bib"},
        {"semantic_id": "bibliography:refs.bib:fake:0:12"},
        {"raw_tex": "@entry{fake}"},
        {"bibliography_resolution_id": "bibliography:refs.bib:fake:0:12"},
    ):
        values = {
            "target_kind": "bibliography",
            "semantic_id": "aux-bibliography:fake",
            "source_file_rel": "_aux",
            "raw_tex": "@aux{fake}",
            "bibliography_key": "fake",
            "citation_marker": "7",
            "bibliography_resolution_id": "bibliography-key:fake",
            "provenance": "aux_bibcite",
            **changed,
        }
        with pytest.raises(ValueError, match="AUX-only bibliography fact"):
            ParsedReferenceObjectFact(**values)


def test_spanned_target_line_number_must_come_from_canonical_span() -> None:
    span = TexSourceSpan(
        source_file="main.tex",
        char_start=10,
        char_end=20,
        line_start=3,
        line_end=4,
    )
    with pytest.raises(ValueError, match="derive line number"):
        TexReferenceTarget(
            target_id="target",
            target_kind="label",
            span=span,
            source_file_rel="main.tex",
            line_number=2,
        )


def test_shared_statement_parser_has_no_legacy_dictionary_api() -> None:
    assert not hasattr(statement_extraction, "parse_statements")
    fact = statement_extraction.parse_statement_facts(
        r"\begin{theorem}Typed.\end{theorem}", Path("main.tex")
    )[0]
    assert not hasattr(fact, "legacy_payload")


def _prepared_statement_input(
    tex: str,
    *,
    source_file_rel: str = "main.tex",
):
    discovery = discover_statement_environment_types({})
    normalized = normalize_latex_structure_aliases_with_map(
        tex, discovery.environment_names
    )
    _, line_starts = line_positions(tex)
    scan = scan_latex_document(
        normalized.text,
        [*discovery.environment_names, "proof", *EQUATION_ENV_NAMES],
    )
    return statement_extraction.PreparedStatementParseInput(
        raw_source=tex,
        tex_file=Path(source_file_rel),
        source_file_rel=source_file_rel,
        environment_discovery=discovery,
        raw_line_starts=tuple(line_starts),
        normalized_source=normalized,
        structural_scan=scan,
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


def test_statement_parser_has_no_partial_prepared_parameters() -> None:
    parameters = inspect.signature(
        statement_extraction.parse_statement_facts
    ).parameters

    assert set(parameters) == {"tex_content", "tex_file"}
    assert {
        "normalized_content",
        "normalized_to_raw",
        "statement_env_names",
        "statement_env_to_type",
        "statement_type_decisions",
        "raw_line_starts",
        "structural_scan",
    }.isdisjoint(parameters)


@pytest.mark.parametrize(
    "raw_boundaries",
    [
        pytest.param((0,), id="wrong-length"),
        pytest.param((0, 2, 1), id="nonmonotone"),
        pytest.param((0, 1, 99), id="out-of-range"),
    ],
)
def test_invalid_normalized_boundary_maps_fail_before_parsing(
    raw_boundaries: tuple[int, ...],
) -> None:
    normalized = _prepared_statement_input("ab").normalized_source

    with pytest.raises(ValueError, match="boundary|projection"):
        replace(normalized, raw_boundaries=raw_boundaries)


def test_shape_valid_but_changed_boundary_projection_is_rejected() -> None:
    normalized = _prepared_statement_input("abc").normalized_source

    with pytest.raises(ValueError, match="projection identity"):
        replace(normalized, raw_boundaries=(0, 0, 2, 3))


def test_prepared_statement_input_rejects_wrong_source_projection() -> None:
    first = _prepared_statement_input(
        r"\begin{theorem}First.\end{theorem}", source_file_rel="first.tex"
    )
    second = _prepared_statement_input(
        r"\begin{theorem}Other.\end{theorem}", source_file_rel="second.tex"
    )

    with pytest.raises(ValueError, match="different raw TeX"):
        replace(first, normalized_source=second.normalized_source)


def test_prepared_statement_input_rejects_conflicting_source_paths() -> None:
    prepared = _prepared_statement_input(
        r"\begin{theorem}Body.\end{theorem}", source_file_rel="parts/first.tex"
    )

    with pytest.raises(ValueError, match="source path disagrees"):
        replace(prepared, tex_file=Path("other/first.tex"))


def test_prepared_statement_input_rejects_scan_from_another_source() -> None:
    first = _prepared_statement_input(
        r"\begin{theorem}First.\end{theorem}", source_file_rel="first.tex"
    )
    second = _prepared_statement_input(
        r"\begin{theorem}Other.\end{theorem}", source_file_rel="second.tex"
    )

    with pytest.raises(ValueError, match="structural scan"):
        replace(first, structural_scan=second.structural_scan)


def test_prepared_statement_input_rejects_mismatched_discovery_policy() -> None:
    prepared = _prepared_statement_input(r"\begin{theorem}Body.\end{theorem}")
    custom_discovery = discover_statement_environment_types(
        {"main.tex": r"\newtheorem{gadget}{Gadget}"}
    )

    with pytest.raises(ValueError, match="environment policy"):
        replace(prepared, environment_discovery=custom_discovery)


def test_prepared_statement_input_rejects_wrong_raw_line_index() -> None:
    prepared = _prepared_statement_input(
        "first line\n" r"\begin{theorem}Body.\end{theorem}"
    )

    with pytest.raises(ValueError, match="raw line starts"):
        replace(prepared, raw_line_starts=(0,))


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
    def compiler(_source_root: Path) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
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
