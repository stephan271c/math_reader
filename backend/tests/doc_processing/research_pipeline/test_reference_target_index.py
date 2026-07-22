from __future__ import annotations

from inspect import signature

import pytest

from doc_processing.tex_source.reference_linking.target_index import (
    StatementReferenceFacts,
    build_statement_reference_target_index,
    build_statement_reference_target_index_from_facts,
    build_statement_reference_target_index_from_payloads,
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
    assert index.by_equation_number["7.1"][0].target_kind == "equation"
    assert index.by_equation_number["7.1"][0].statement_index == 0


def test_statement_reference_facts_from_payload_normalizes_core_fields() -> None:
    facts = StatementReferenceFacts.from_statement_payload(
        {
            "index": 5,
            "type": " theorem ",
            "label": "Thm.Main",
            "_all_labels": ["thm.main", "Thm.Alt"],
            "statement": "A statement.",
            "proof": "A proof.",
        },
        0,
        aux_label_to_number={"THM.MAIN": "2.1"},
        equation_labels=("Eq.Inside", "eq.inside"),
        equation_numbers=("7.1", "7.1"),
    )

    assert facts.statement_index == 5
    assert facts.statement_type == "theorem"
    assert facts.locator == "2.1"
    assert facts.labels == ("thm.main", "thm.alt")
    assert facts.equation_labels == ("eq.inside",)
    assert facts.equation_numbers == ("7.1",)


def test_statement_reference_facts_from_payloads_uses_equation_provider() -> None:
    statements = [
        {
            "index": 0,
            "type": "lemma",
            "label": "lem:main",
            "statement": "A statement.",
            "proof": "A proof.",
        }
    ]
    provider_calls = []

    facts = StatementReferenceFacts.from_payloads(
        statements,
        aux_label_to_number={"LEM:MAIN": "3"},
        equation_fact_provider=lambda scan_text, aux_map: (
            provider_calls.append((scan_text, dict(aux_map)))
            or (("eq:inside",), ("4",))
        ),
    )

    assert provider_calls == [("A statement.\nA proof.", {"lem:main": "3"})]
    assert facts == [
        StatementReferenceFacts(
            statement_index=0,
            statement_type="lemma",
            locator="3",
            labels=("lem:main",),
            equation_labels=("eq:inside",),
            equation_numbers=("4",),
        )
    ]


def test_statement_payload_batch_builder_shares_normalized_aux_map() -> None:
    statements = [
        {
            "index": 0,
            "type": "lemma",
            "label": "lem:main",
            "statement": r"\begin{equation}\label{Eq.Inside}x=y\end{equation}",
            "proof": r"\begin{equation}\label{Eq.Proof}a=b\end{equation}",
        }
    ]
    provider_calls = []

    index = build_statement_reference_target_index_from_payloads(
        statements,
        aux_label_to_number={
            "LEM:MAIN": "3",
            "EQ.INSIDE": "4",
            "EQ.PROOF": "5",
        },
        equation_fact_provider=lambda scan_text, aux_map: (
            provider_calls.append((scan_text, dict(aux_map)))
            or (("Eq.Inside", "Eq.Proof"), ())
        ),
    )

    assert provider_calls == [
        (
            (
                r"\begin{equation}\label{Eq.Inside}x=y\end{equation}"
                "\n"
                r"\begin{equation}\label{Eq.Proof}a=b\end{equation}"
            ),
            {"lem:main": "3", "eq.inside": "4", "eq.proof": "5"},
        )
    ]
    assert index.by_type_number[("lemma", "3")][0].index == 0
    assert index.by_equation_number["4"][0].index == 0
    assert index.by_equation_number["5"][0].index == 0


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


@pytest.mark.parametrize(
    ("statement", "match"),
    [
        (
            {"index": "1", "type": "lemma", "label": "lem:string"},
            "statement row at position 0 \\(index='1'\\) index must be an int",
        ),
        (
            {"index": 1.0, "type": "lemma", "label": "lem:float"},
            "statement row at position 0 \\(index=1.0\\) index must be an int",
        ),
        (
            {"index": 1.9, "type": "lemma", "label": "lem:float"},
            "statement row at position 0 \\(index=1.9\\) index must be an int",
        ),
        (
            {"type": "lemma", "label": "lem:missing"},
            "statement row at position 0 index must be an int",
        ),
    ],
    ids=[
        "string-index",
        "float-index-integral",
        "float-index-decimal",
        "missing-index",
    ],
)
def test_statement_target_index_rejects_invalid_payload_statement_index(
    statement: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        statements = [statement]
        build_statement_reference_target_index(statements, aux_label_to_number={})


def test_tex_enrichment_signature_has_no_aux_label_map_boundary() -> None:
    assert (
        "aux_label_to_number"
        not in signature(enrich_tex_reference_target_index).parameters
    )


def test_tex_target_index_covers_objects_bibliography_and_aux_maps() -> None:
    base_index = build_statement_reference_target_index(
        [],
        aux_label_to_number={
            " EQ:AUX ": " { 9.9 } ",
            " Eq:Second ": " ( 9.9 ) ",
        },
    )

    index = enrich_tex_reference_target_index(
        base_index,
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
        aux_bib_key_to_marker={"Aux24": "13"},
    )

    assert index is base_index
    assert index.equation_by_label["eq:main"][0].target_kind == "equation"
    assert index.equation_by_number["3.4"][0].target_kind == "equation"
    assert index.bibliography_by_key["Smith24"].target_kind == "bibliography"
    assert index.non_math_objects_by_label["fig:main"][0].target_kind == "non_math"
    assert index.label_objects_by_label["sec:intro"][0].target_kind == "label"
    assert index.aux_label_to_number == {
        "eq:aux": "9.9",
        "eq:second": "9.9",
    }
    assert index.aux_number_to_labels == {"9.9": ["eq:aux", "eq:second"]}
    assert index.aux_bibliography_by_key["Aux24"].target_kind == "bibliography"
