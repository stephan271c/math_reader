from __future__ import annotations

import pytest

from doc_processing.research_pipeline.s02_tex_extract.reference_linking.target_index import (
    StatementReferenceFacts,
    build_statement_reference_target_index,
    build_statement_reference_target_index_from_facts,
    enrich_tex_reference_target_index,
)


def test_statement_target_index_covers_labels_numbers_and_equations() -> None:
    statements = [
        {
            "index": 0,
            "type": "theorem",
            "label": "Thm.Main",
            "_all_labels": ["Thm.Main"],
            "statement": "A statement with extracted reference facts.",
        }
    ]

    index = build_statement_reference_target_index_from_facts(
        statements,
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

    assert index.by_label["thm.main"][0].index == 0
    assert index.by_type_number[("theorem", "2.1")][0].index == 0
    assert index.by_equation_number["7.1"][0].index == 0
    assert index.by_equation_label["eq:inside"][0].index == 0


def test_statement_target_index_does_not_scan_raw_latex() -> None:
    statements = [
        {
            "index": 0,
            "type": "theorem",
            "label": "Thm.Main",
            "statement": r"\begin{equation}\label{eq:inside}\tag{7.1}x=y\end{equation}",
        }
    ]

    index = build_statement_reference_target_index(
        statements,
        aux_label_to_number={"Thm.Main": "2.1", "eq:inside": "7.1"},
    )

    assert "7.1" not in index.by_equation_number
    assert "eq:inside" not in index.by_equation_label


def test_statement_target_index_uses_fact_locator_for_typed_number() -> None:
    statements = [
        {"index": 0, "type": "theorem", "label": "thm:main", "statement": "A."}
    ]

    index = build_statement_reference_target_index_from_facts(
        statements,
        [
            StatementReferenceFacts(
                statement_index=0,
                statement_type="theorem",
                locator="2.1",
                labels=("thm:main",),
            )
        ],
        aux_label_to_number={},
    )

    assert index.by_type_number[("theorem", "2.1")][0].index == 0
    assert index.by_type_number[("theorem", "2.1")][0].display_text == "2.1"


def test_statement_target_index_rejects_unknown_statement_fact() -> None:
    statements = [{"index": 0, "type": "theorem", "label": "thm:main"}]

    with pytest.raises(
        ValueError,
        match="statement reference facts refer to unknown statement index 99",
    ):
        build_statement_reference_target_index_from_facts(
            statements,
            [StatementReferenceFacts(statement_index=99, statement_type="theorem")],
            aux_label_to_number={},
        )


def test_statement_target_index_rejects_duplicate_statement_index() -> None:
    statements = [
        {"index": 4, "type": "lemma", "label": "lem:first"},
        {"index": 4, "type": "lemma", "label": "lem:second"},
    ]

    with pytest.raises(
        ValueError, match="statement target index has duplicate statement index 4"
    ):
        build_statement_reference_target_index_from_facts(
            statements,
            [StatementReferenceFacts(statement_index=4, statement_type="lemma")],
            aux_label_to_number={},
        )


def test_statement_target_index_rejects_bool_statement_index() -> None:
    statements = [{"index": True, "type": "lemma", "label": "lem:bool"}]

    with pytest.raises(
        ValueError, match="statement target index has invalid bool statement index"
    ):
        build_statement_reference_target_index_from_facts(
            statements,
            [StatementReferenceFacts(statement_index=1, statement_type="lemma")],
            aux_label_to_number={},
        )


def test_statement_target_index_rejects_string_statement_index() -> None:
    statements = [{"index": "1", "type": "lemma", "label": "lem:string"}]

    with pytest.raises(
        ValueError,
        match=(
            "statement target index has invalid statement index at "
            "position 0: '1' \\(str\\)"
        ),
    ):
        build_statement_reference_target_index(statements, aux_label_to_number={})


@pytest.mark.parametrize("raw_index", [1.0, 1.9])
def test_statement_target_index_rejects_float_statement_index(
    raw_index: float,
) -> None:
    statements = [{"index": raw_index, "type": "lemma", "label": "lem:float"}]

    with pytest.raises(
        ValueError,
        match=(
            "statement target index has invalid statement index at "
            f"position 0: {raw_index!r} \\(float\\)"
        ),
    ):
        build_statement_reference_target_index(statements, aux_label_to_number={})


def test_statement_target_index_rejects_missing_statement_index() -> None:
    statements = [{"type": "lemma", "label": "lem:missing"}]

    with pytest.raises(
        ValueError,
        match="statement target index is missing statement index at position 0",
    ):
        build_statement_reference_target_index(statements, aux_label_to_number={})


def test_tex_target_index_covers_objects_bibliography_and_aux_maps() -> None:
    index = enrich_tex_reference_target_index(
        build_statement_reference_target_index([], aux_label_to_number={}),
        equation_candidates=[
            {
                "latex_labels": ["eq:main"],
                "display_numbers": ["3.4"],
                "source_file": "paper.tex",
                "source_file_rel": "paper.tex",
                "line_number": 10,
                "line_context": {"prev": "", "line": "", "next": ""},
                "content_excerpt": "x=y",
            }
        ],
        bibliography_registry={
            "Smith24": {
                "bib_key": "Smith24",
                "citation_marker": "12",
                "entry_text": "Smith.",
            }
        },
        non_math_label_scopes={"fig:main": "figure"},
        non_math_label_objects={
            "fig:main": [{"object_type": "figure", "latex_label": "fig:main"}]
        },
        global_label_index={"sec:intro": [{"latex_label": "sec:intro"}]},
        aux_label_to_number={"eq:aux": "9.9"},
        aux_bib_key_to_marker={"Aux24": "13"},
    )

    assert index.equation_by_label["eq:main"][0].target_kind == "equation"
    assert index.equation_by_number["3.4"][0].target_kind == "equation"
    assert index.bibliography_by_key["Smith24"].target_kind == "bibliography"
    assert index.non_math_objects_by_label["fig:main"][0].target_kind == "non_math"
    assert index.label_objects_by_label["sec:intro"][0].target_kind == "label"
    assert index.aux_label_to_number["eq:aux"] == "9.9"
    assert index.aux_bibliography_by_key["Aux24"].target_kind == "bibliography"
