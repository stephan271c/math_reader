from __future__ import annotations

from dataclasses import fields
from inspect import signature

from doc_processing.research_pipeline.s02_tex_extract.reference_linking.mention_contracts import (
    ReferenceMention,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.target_index import (
    StatementReferenceFacts,
    build_statement_reference_target_index,
    build_statement_reference_target_index_from_facts,
    enrich_tex_reference_target_index,
)


def _targets():
    statements = [
        {"index": 0, "type": "theorem", "label": "thm:one", "statement": "A."}
    ]
    return enrich_tex_reference_target_index(
        build_statement_reference_target_index(
            statements,
            aux_label_to_number={"thm:one": "1.1", "eq:aux": "3.14"},
        ),
        equation_candidates=[
            {
                "latex_labels": ["eq:out"],
                "display_numbers": ["2.4"],
                "source_file": "paper.tex",
                "source_file_rel": "paper.tex",
                "line_number": 2,
                "line_context": {"prev": "", "line": "", "next": ""},
                "content_excerpt": "x=y",
            }
        ],
        bibliography_registry={"Smith24": {"bib_key": "Smith24"}},
        non_math_label_scopes={"fig:main": "figure"},
        non_math_label_objects={"fig:main": [{"object_type": "figure"}]},
        global_label_index={"sec:intro": [{"latex_label": "sec:intro"}]},
        aux_bib_key_to_marker={"Aux24": "12"},
    )


def test_resolver_signature_exposes_only_real_policy_knobs() -> None:
    assert (
        "source_statement_index" not in signature(resolve_reference_mention).parameters
    )
    assert {field.name for field in fields(ReferenceResolutionPolicy)} == {
        "reference_scope",
        "aux_compile_available",
        "allow_non_math_targets",
    }


def test_resolver_preserves_command_target_precedence() -> None:
    result = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\ref{thm:one}",
            kind="absolute",
            label="thm:one",
            command="ref",
        ),
        _targets(),
    )

    assert result.status == "linked"
    assert result.target is not None
    assert result.target.target_kind == "statement"
    assert result.target.index == 0


def test_resolver_handles_aux_eqref_and_compile_unavailable() -> None:
    aux_result = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\eqref{eq:aux}",
            kind="absolute",
            label="eq:aux",
            command="eqref",
        ),
        _targets(),
    )
    missing_result = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\ref{missing}",
            kind="absolute",
            label="missing",
            command="ref",
        ),
        _targets(),
        policy=ReferenceResolutionPolicy(aux_compile_available=False),
    )

    assert aux_result.status == "linked"
    assert aux_result.target is not None
    assert aux_result.target.payload["provenance"] == "aux_label"
    assert missing_result.status == "unlinked"
    assert missing_result.reason == "compile_unavailable"


def test_resolver_uses_aux_number_to_labels_for_equation_number_resolution() -> None:
    targets = enrich_tex_reference_target_index(
        build_statement_reference_target_index(
            [],
            aux_label_to_number={" Eq:Aux ": " { 3.14 } "},
        ),
        equation_candidates=[
            {
                "latex_labels": ["eq:aux"],
                "display_numbers": [],
                "source_file": "paper.tex",
                "source_file_rel": "paper.tex",
                "line_number": 2,
                "line_context": {"prev": "", "line": "", "next": ""},
                "content_excerpt": "x=y",
            }
        ],
        bibliography_registry={},
        non_math_label_scopes={},
        non_math_label_objects={},
        global_label_index={},
        aux_bib_key_to_marker={},
    )

    result = resolve_reference_mention(
        ReferenceMention(
            raw_text="(3.14)",
            kind="absolute",
            equation_labels=("3.14",),
        ),
        targets,
    )

    assert targets.aux_number_to_labels == {"3.14": ["eq:aux"]}
    assert result.status == "linked"
    assert result.target is not None
    assert result.target.target_kind == "equation"
    assert result.target.label == "eq:aux"
    assert result.target.display_text == "3.14"


def test_resolver_reports_ambiguous_and_out_of_scope() -> None:
    targets = build_statement_reference_target_index(
        [
            {"index": 0, "type": "theorem", "label": "thm:1", "statement": "A."},
            {"index": 1, "type": "theorem", "label": "thm-1", "statement": "B."},
        ],
        aux_label_to_number={},
    )
    ambiguous = resolve_reference_mention(
        ReferenceMention(
            raw_text="Theorem 1",
            kind="absolute",
            ref_type="theorem",
            locator="1",
        ),
        targets,
    )
    scoped = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\ref{fig:main}",
            kind="absolute",
            label="fig:main",
            command="ref",
        ),
        _targets(),
    )

    assert ambiguous.status == "unlinked"
    assert ambiguous.reason == "ambiguous"
    assert ambiguous.candidate_count == 2
    assert scoped.status == "out_of_scope"
    assert scoped.metadata["scope_reason"] == "figure"


def test_resolver_links_typed_reference_from_statement_fact_locator() -> None:
    statements = [
        {"index": 0, "type": "theorem", "label": "thm:main", "statement": "A."}
    ]
    targets = build_statement_reference_target_index_from_facts(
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

    result = resolve_reference_mention(
        ReferenceMention(
            raw_text="Theorem 2.1",
            kind="absolute",
            ref_type="theorem",
            locator="2.1",
        ),
        targets,
    )

    assert result.status == "linked"
    assert result.target is not None
    assert result.target.index == 0
    assert result.target.display_text == "2.1"


def test_typed_reference_uses_number_before_label_suffix() -> None:
    statements = [
        {
            "index": 0,
            "type": "theorem",
            "label": "thm:numbered",
            "statement": "Number target.",
        },
        {
            "index": 1,
            "type": "theorem",
            "label": "thm:1",
            "statement": "Label suffix target.",
        },
    ]
    targets = build_statement_reference_target_index_from_facts(
        statements,
        [
            StatementReferenceFacts(
                statement_index=0,
                statement_type="theorem",
                locator="1",
                labels=("thm:numbered",),
            ),
            StatementReferenceFacts(
                statement_index=1,
                statement_type="theorem",
                labels=("thm:1",),
            ),
        ],
        aux_label_to_number={},
    )

    assert [target.index for target in targets.by_type_number[("theorem", "1")]] == [0]
    assert [
        target.index for target in targets.by_type_label_suffix[("theorem", "1")]
    ] == [1]

    result = resolve_reference_mention(
        ReferenceMention(
            raw_text="Theorem 1",
            kind="absolute",
            ref_type="theorem",
            locator="1",
        ),
        targets,
    )

    assert result.status == "linked"
    assert result.target is not None
    assert result.target.index == 0


def test_resolver_links_semantic_source_and_aux_bibliography() -> None:
    source_result = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\cite{smith24}",
            kind="semantic",
            citation="[smith24]",
            citation_items=("smith24",),
        ),
        _targets(),
    )
    aux_result = resolve_reference_mention(
        ReferenceMention(
            raw_text="[12]",
            kind="semantic",
            citation="[12]",
            citation_items=("12",),
        ),
        _targets(),
    )

    assert source_result.status == "linked"
    assert source_result.target is not None
    assert source_result.target.label == "Smith24"
    assert aux_result.status == "linked"
    assert aux_result.target is not None
    assert aux_result.target.label == "Aux24"


def test_resolver_reports_duplicate_aux_bibliography_marker_candidate_count() -> None:
    targets = enrich_tex_reference_target_index(
        build_statement_reference_target_index([], aux_label_to_number={}),
        equation_candidates=[],
        bibliography_registry={},
        non_math_label_scopes={},
        non_math_label_objects={},
        global_label_index={},
        aux_bib_key_to_marker={"a": "12", "b": "12"},
    )

    result = resolve_reference_mention(
        ReferenceMention(
            raw_text="[12]",
            kind="semantic",
            citation="[12]",
            citation_items=("12",),
        ),
        targets,
    )

    assert result.status == "unlinked"
    assert result.reason == "ambiguous"
    assert result.candidate_count == 2
    assert [target.label for target in result.candidate_targets] == ["a", "b"]
