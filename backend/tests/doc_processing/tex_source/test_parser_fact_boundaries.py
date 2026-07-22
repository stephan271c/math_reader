from pathlib import Path
from typing import cast

import pytest

from doc_processing.tex_source import extract_tex_directory
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ReferenceTargetKind,
)
from doc_processing.tex_source.latex_parser import statement_extraction
from doc_processing.tex_source.latex_parser.equation_candidates import (
    extract_equation_candidates,
)
from doc_processing.tex_source.latex_parser.label_index import build_global_label_index
from doc_processing.tex_source.latex_parser.non_math_labels import (
    collect_non_math_label_objects,
)
from doc_processing.tex_source.latex_parser.reference_object_facts import (
    ParsedReferenceObjectFact,
)
from doc_processing.tex_source.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)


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
    non_math_facts = collect_non_math_label_objects({"main.tex": tex})
    label_facts = build_global_label_index({"main.tex": tex})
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


def test_shared_statement_parser_has_no_legacy_dictionary_api() -> None:
    assert not hasattr(statement_extraction, "parse_statements")
    fact = statement_extraction.parse_statement_facts(
        r"\begin{theorem}Typed.\end{theorem}", Path("main.tex")
    )[0]
    assert not hasattr(fact, "legacy_payload")


def test_aux_bibliography_identity_is_independent_of_unrelated_targets(
    tmp_path: Path,
) -> None:
    def compiler(_source_root: Path, _selected_root: str) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempted=True,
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
        "tex-target-aux-bibliography-0",
        "tex-target-aux-bibliography-0",
    ]
