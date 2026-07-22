from __future__ import annotations

from inspect import signature

import pytest

from doc_processing.tex_source.contracts import (
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)
from doc_processing.tex_source.reference_linking.target_index import (
    StatementReferenceFacts,
    build_statement_reference_target_index,
    build_statement_reference_target_index_from_facts,
    enrich_tex_reference_target_index,
)


def _statement(
    index: int, *, label: str | None = None, display_number: str | None = None
) -> TexStatement:
    return TexStatement(
        tex_id=f"statement-{index}",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label=label,
        display_number=display_number,
        raw_tex="A statement.",
        span=TexSourceSpan("main.tex", index, index + 1, 1, 1),
        source_order=index,
    )


def test_statement_target_index_covers_labels_numbers_and_equations() -> None:
    statement = _statement(0, label="Thm.Main", display_number="2.1")
    index = build_statement_reference_target_index_from_facts(
        [statement],
        [
            StatementReferenceFacts(
                statement_index=0,
                statement_type="theorem",
                locator="2.1",
                labels=("Thm.Main",),
                equation_labels=("eq:inside",),
                equation_numbers=("7.1",),
            )
        ],
        aux_label_to_number={"Thm.Main": "2.1"},
    )

    assert index.by_label["thm.main"][0].statement_id == statement.tex_id
    assert index.by_type_number[("theorem", "2.1")][0].statement_id == statement.tex_id
    assert index.by_equation_number["7.1"][0].target_kind == "equation"
    assert index.by_equation_label["eq:inside"][0].statement_id == statement.tex_id
    assert all(isinstance(target, TexReferenceTarget) for target in index.targets)


def test_statement_target_index_derives_canonical_statement_facts() -> None:
    statement = _statement(0, label="Thm.Main", display_number="2.1")
    index = build_statement_reference_target_index(
        [statement], aux_label_to_number={"THM.MAIN": "2.1"}
    )

    target = index.by_label["thm.main"][0]
    assert target.target_id == "tex-target-statement-0"
    assert target.statement_id == statement.tex_id
    assert target.raw_tex == statement.raw_tex


def test_statement_target_index_rejects_unknown_and_duplicate_facts() -> None:
    statement = _statement(0)
    with pytest.raises(ValueError, match="unknown statement index 2"):
        build_statement_reference_target_index_from_facts(
            [statement], [StatementReferenceFacts(statement_index=2)]
        )
    with pytest.raises(ValueError, match="duplicate statement reference facts"):
        build_statement_reference_target_index_from_facts(
            [statement],
            [
                StatementReferenceFacts(statement_index=0),
                StatementReferenceFacts(statement_index=0),
            ],
        )


def test_tex_enrichment_accepts_only_canonical_target_collections() -> None:
    parameters = signature(enrich_tex_reference_target_index).parameters
    assert "equation_candidates" not in parameters
    assert "bibliography_registry" not in parameters
    assert "equation_targets" in parameters


def test_tex_target_index_covers_typed_objects_and_aux_maps() -> None:
    base = build_statement_reference_target_index(
        [], aux_label_to_number={" EQ:AUX ": " { 9.9 } "}
    )
    equation = TexReferenceTarget(
        target_id="equation", target_kind="equation", latex_label="eq:main"
    )
    bibliography = TexReferenceTarget(
        target_id="bibliography",
        target_kind="bibliography",
        bibliography_key="Smith24",
    )
    figure = TexReferenceTarget(
        target_id="figure", target_kind="figure", latex_label="fig:main"
    )
    label = TexReferenceTarget(
        target_id="label", target_kind="label", latex_label="sec:intro"
    )
    aux_bibliography = TexReferenceTarget(
        target_id="aux-bibliography",
        target_kind="bibliography",
        bibliography_key="Aux24",
        citation_marker="13",
    )

    result = enrich_tex_reference_target_index(
        base,
        equation_targets=[equation],
        bibliography_targets=[bibliography],
        non_math_label_scopes={"fig:main": "figure"},
        non_math_targets=[figure],
        label_targets=[label],
        aux_bibliography_targets=[aux_bibliography],
    )

    assert result is base
    assert result.equation_by_label["eq:main"] == [equation]
    assert result.bibliography_by_key["Smith24"] == [bibliography]
    assert result.non_math_objects_by_label["fig:main"] == [figure]
    assert result.label_objects_by_label["sec:intro"] == [label]
    assert result.aux_label_to_number == {"eq:aux": "9.9"}
    assert result.aux_number_to_labels == {"9.9": ["eq:aux"]}
    assert result.aux_bibliography_by_key["Aux24"] == aux_bibliography
