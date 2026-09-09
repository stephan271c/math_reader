from __future__ import annotations

from inspect import signature

import pytest

from doc_processing.tex_source.contracts import (
    TexDocumentPosition,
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

    assert index.by_label["Thm.Main"][0].statement_id == statement.tex_id
    assert index.by_type_number[("theorem", "2.1")][0].statement_id == statement.tex_id
    assert index.by_equation_number["7.1"][0].target_kind == "equation"
    assert index.by_equation_label["eq:inside"][0].statement_id == statement.tex_id
    assert all(isinstance(target, TexReferenceTarget) for target in index.targets)


def test_statement_target_index_derives_canonical_statement_facts() -> None:
    statement = _statement(0, label="Thm.Main", display_number="2.1")
    index = build_statement_reference_target_index(
        [statement], aux_label_to_number={"Thm.Main": "2.1"}
    )

    target = index.by_label["Thm.Main"][0]
    assert target.target_id == "tex-target-statement-0"
    assert target.statement_id == statement.tex_id
    assert target.raw_tex == statement.raw_tex


def test_statement_target_index_rejects_unknown_and_duplicate_facts() -> None:
    statement = _statement(0)
    with pytest.raises(ValueError, match="unknown statement index 2"):
        build_statement_reference_target_index_from_facts(
            [statement],
            [
                StatementReferenceFacts(
                    statement_index=2, statement_type="theorem", locator=None
                )
            ],
        )
    with pytest.raises(ValueError, match="duplicate statement reference facts"):
        build_statement_reference_target_index_from_facts(
            [statement],
            [
                StatementReferenceFacts(
                    statement_index=0, statement_type="theorem", locator=None
                ),
                StatementReferenceFacts(
                    statement_index=0, statement_type="theorem", locator=None
                ),
            ],
        )


def test_statement_target_index_requires_one_fact_per_statement() -> None:
    with pytest.raises(ValueError, match="missing statement reference facts.*1"):
        build_statement_reference_target_index_from_facts(
            [_statement(0), _statement(1)],
            [
                StatementReferenceFacts(
                    statement_index=0, statement_type="theorem", locator=None
                )
            ],
        )


def test_statement_target_index_binds_reordered_facts_by_index() -> None:
    index = build_statement_reference_target_index_from_facts(
        [_statement(0), _statement(1)],
        [
            StatementReferenceFacts(
                statement_index=1,
                statement_type="lemma",
                locator="2",
                labels=("lem:second",),
            ),
            StatementReferenceFacts(
                statement_index=0,
                statement_type="theorem",
                locator="1",
                labels=("thm:first",),
            ),
        ],
    )

    assert index.by_label["thm:first"][0].statement_id == "statement-0"
    assert index.by_label["lem:second"][0].statement_id == "statement-1"
    assert index.by_type_number[("theorem", "1")][0].statement_id == "statement-0"
    assert index.by_type_number[("lemma", "2")][0].statement_id == "statement-1"


def test_statement_target_index_respects_explicit_absent_locator() -> None:
    index = build_statement_reference_target_index_from_facts(
        [_statement(0, display_number="2.1")],
        [
            StatementReferenceFacts(
                statement_index=0,
                statement_type="theorem",
                locator=None,
            )
        ],
    )

    assert ("theorem", "2.1") not in index.by_type_number


def test_tex_enrichment_accepts_only_canonical_target_collections() -> None:
    parameters = signature(enrich_tex_reference_target_index).parameters
    assert "equation_candidates" not in parameters
    assert "bibliography_registry" not in parameters
    assert "parser_targets" in parameters


def test_tex_enrichment_preserves_target_order_and_occurrence_selection() -> None:
    base = build_statement_reference_target_index([_statement(0)])
    first = TexReferenceTarget(
        target_id="equation-first",
        target_kind="equation",
        semantic_id="shared-equation",
        latex_label="eq:shared",
        span=TexSourceSpan("chapter.tex", 0, 1, 1, 1),
        document_position=TexDocumentPosition(10, 0, 0),
        source_file_rel="chapter.tex",
        line_number=1,
    )
    second = TexReferenceTarget(
        target_id="equation-second",
        target_kind="equation",
        semantic_id="shared-equation",
        latex_label="eq:shared",
        span=TexSourceSpan("chapter.tex", 2, 3, 1, 1),
        document_position=TexDocumentPosition(20, 0, 1),
        source_file_rel="chapter.tex",
        line_number=1,
    )

    enrich_tex_reference_target_index(
        base,
        parser_targets=[first, second],
        non_math_label_scopes={},
    )

    assert [target.target_id for target in base.targets] == [
        "tex-target-statement-0",
        "equation-first",
        "equation-second",
    ]
    assert (
        base.target_for_occurrence(
            first,
            source_file="chapter.tex",
            source_occurrence=1,
            owner_position=TexDocumentPosition(25, 0, 1),
        )
        is second
    )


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
        provenance="aux_bibcite",
    )

    result = enrich_tex_reference_target_index(
        base,
        parser_targets=[equation, bibliography, figure, label, aux_bibliography],
        non_math_label_scopes={"fig:main": "figure"},
    )

    assert result is base
    assert result.equation_by_label["eq:main"] == [equation]
    assert result.bibliography_by_key["Smith24"] == [bibliography]
    assert result.non_math_objects_by_label["fig:main"] == [figure]
    assert result.label_objects_by_label["sec:intro"] == [label]
    assert result.aux_label_to_number == {" EQ:AUX ": "9.9"}
    assert result.aux_number_to_labels == {"9.9": [" EQ:AUX "]}
    assert result.aux_bibliography_by_key["Aux24"] == aux_bibliography


def test_target_occurrence_selection_uses_owned_semantic_group() -> None:
    def target(
        target_id: str,
        *,
        order: int,
        source_file: str,
        occurrence: int,
        semantic_id: str = "shared-equation",
    ) -> TexReferenceTarget:
        return TexReferenceTarget(
            target_id=target_id,
            target_kind="equation",
            semantic_id=semantic_id,
            latex_label="eq:shared",
            span=TexSourceSpan(source_file, 0, 1, 1, 1),
            document_position=TexDocumentPosition(order, 0, occurrence),
            source_file_rel=source_file,
            line_number=1,
        )

    preceding = target("preceding", order=10, source_file="first.tex", occurrence=0)
    exact = target("exact", order=50, source_file="chapter.tex", occurrence=1)
    later = target("later", order=90, source_file="last.tex", occurrence=0)
    index = enrich_tex_reference_target_index(
        build_statement_reference_target_index([]),
        parser_targets=[preceding, exact, later],
        non_math_label_scopes={},
    )

    assert (
        index.target_for_occurrence(
            preceding,
            source_file="chapter.tex",
            source_occurrence=1,
            owner_position=TexDocumentPosition(70, 0, 1),
        )
        is exact
    )
    assert (
        index.target_for_occurrence(
            preceding,
            source_file="missing.tex",
            source_occurrence=0,
            owner_position=TexDocumentPosition(70, 0, 0),
        )
        is exact
    )
    assert (
        index.target_for_occurrence(
            preceding,
            source_file="missing.tex",
            source_occurrence=0,
            owner_position=TexDocumentPosition(0, 0, 0),
        )
        is preceding
    )
