from pathlib import Path

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.tex_source.latex_parser.equation_candidates import (
    extract_equation_candidates,
)
from doc_processing.tex_source.latex_utils.references.mentions import (
    extract_references_from_text,
)
from doc_processing.tex_source.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)
from tests.doc_processing.research_pipeline.extract_statement_linking_helpers import (
    _link,
)


def test_equation_number_in_statement_preserves_equation_target_kind() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:one}Assume:\n"
        "\\begin{equation}\\tag{7.1}x=y\\end{equation}\n"
        "\\end{theorem}\n"
        "\\begin{remark}By (7.1), done.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    remark_refs = statements[1]["references"]

    assert len(remark_refs) == 1
    assert remark_refs[0]["target_collection"] == "ref_objects"
    assert remark_refs[0]["target_index"] == 0
    assert not remark_refs[0]["orphaned"]
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["display_number"] == "7.1"


def test_standalone_equation_creates_ref_object_with_clipped_context() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:one}A.\\end{theorem}\n"
        "\\begin{equation}\\label{eq:out}\\tag{2.4} x=y\\end{equation}\n"
        "\\begin{remark}By \\\\eqref{eq:out}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    remark_refs = statements[1]["references"]

    assert remark_refs[0]["target_collection"] == "ref_objects"
    assert remark_refs[0]["target_index"] == 0
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["display_number"] == "2.4"
    assert ref_objects[0]["line_context"]["prev"] == ""


@pytest.mark.parametrize(
    ("tex", "expected_display_numbers"),
    [
        pytest.param(
            (
                "\\newcommand{\\fakeeq}{\\begin{equation}\\tag{9.9}x=y\\end{equation}}\n"
                "\\begin{equation}\\tag{1.1}a=b\\end{equation}\n"
            ),
            ["1.1"],
            id="equation-environment-inside-definition",
        ),
        pytest.param(
            (
                "\\newcommand{\\be}{\\begin{equation}}\n"
                "\\newcommand{\\ee}{\\end{equation}}\n"
                "\\newcommand{\\fakeeq}{\\be\\tag{9.9}x=y\\ee}\n"
                "\\be\\tag{1.1}a=b\\ee\n"
            ),
            ["1.1"],
            id="equation-aliases-inside-definitions",
        ),
    ],
)
def test_equation_candidates_ignore_equation_definitions(
    tex: str, expected_display_numbers: list[str]
) -> None:
    path = Path("paper.tex")
    normalized = normalize_latex_structure_aliases(tex)
    candidates = extract_equation_candidates(
        normalized,
        source_file=path.name,
        source_file_rel=path.name,
        blocked_spans=[],
        aux_label_to_number={},
    )

    assert len(candidates) == 1
    assert candidates[0]["display_numbers"] == expected_display_numbers


def test_equation_aliases_create_equation_candidates() -> None:
    tex = (
        "\\newcommand{\\be}{\\begin{equation}}\n"
        "\\newcommand{\\ee}{\\end{equation}}\n"
        "\\be\\label{eq:alias}\\tag{3.2}x=y\\ee\n"
    )
    path = Path("paper.tex")
    normalized = normalize_latex_structure_aliases(tex)
    candidates = extract_equation_candidates(
        normalized,
        source_file=path.name,
        source_file_rel=path.name,
        blocked_spans=[],
        aux_label_to_number={},
    )

    assert len(candidates) == 1
    assert candidates[0]["latex_labels"] == ["eq:alias"]
    assert candidates[0]["display_numbers"] == ["3.2"]


def test_eqref_to_equation_inside_statement_preserves_equation_target_kind() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:one}Statement "
        "\\begin{equation}\\label{eq:in_stmt}x=y\\end{equation}"
        "\\end{theorem}\n"
        "\\begin{remark}By \\\\eqref{eq:in_stmt}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    ref = statements[1]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["latex_label"] == "eq:in_stmt"


def test_alignat_equation_reference_is_discoverable() -> None:
    tex = (
        "\\begin{alignat}{2}\\label{eq:alignat}x&=y\\end{alignat}\n"
        "\\begin{remark}See \\\\eqref{eq:alignat}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["latex_label"] == "eq:alignat"


@pytest.mark.parametrize(
    "assert_legacy_fields",
    [
        pytest.param(True, id="legacy-orphan-fields"),
        pytest.param(False, id="resolution-status-only"),
    ],
)
def test_ambiguous_equation_reference_remains_unlinked(
    assert_legacy_fields: bool,
) -> None:
    tex = (
        "\\begin{equation}\\tag{2.4}x=y\\end{equation}\n"
        "\\begin{equation}\\tag{2.4}y=z\\end{equation}\n"
        "\\begin{remark}As in (2.4).\\end{remark}\n"
    )
    statements, _ = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["orphan_reason"] == "ambiguous"
    if assert_legacy_fields:
        assert ref["orphaned"]
        assert ref["candidate_count"] == 2
        assert ref["target_collection"] is None
        assert ref["target_index"] is None
    else:
        assert ref["resolution_status"] == "unlinked"


def test_eqref_command_links_to_aux_equation_object_when_missing_in_source() -> None:
    tex = "\\begin{remark}By \\\\eqref{eq:aux}.\\end{remark}\n"
    statements, ref_objects = _link(tex, aux_label_to_number={"eq:aux": "3.14"})
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["latex_label"] == "eq:aux"
    assert ref_objects[0]["display_number"] == "3.14"
    assert ref_objects[0]["source_file"] == "_aux"
    assert ref_objects[0]["source_file_rel"] == "_aux"
    assert ref_objects[0]["provenance"] == "aux_label"


def test_ref_command_does_not_link_to_aux_equation_object() -> None:
    tex = "\\begin{remark}By \\\\ref{eq:aux}.\\end{remark}\n"
    statements, _ = _link(tex, aux_label_to_number={"eq:aux": "3.14"})
    ref = statements[0]["references"][0]

    assert ref["target_collection"] is None
    assert ref["target_index"] is None
    assert ref["resolution_status"] == "unlinked"
    assert ref["orphan_reason"] == "not_found"


def test_unresolved_label_marks_compile_unavailable_when_aux_missing() -> None:
    tex = "\\begin{remark}By \\\\ref{missing-label}.\\end{remark}\n"
    statements, _ = _link(tex, aux_compile_available=False)
    ref = statements[0]["references"][0]

    assert ref["orphaned"]
    assert ref["orphan_reason"] == "compile_unavailable"
    assert ref["candidate_count"] == 0
    assert ref["resolution_status"] == "unlinked"
    assert ref["ref_scope"] == "math"


def test_equation_surface_extractor_supports_system_and_appendix_labels() -> None:
    refs = extract_references_from_text(
        "System (2.1) follows from (A.1) and (B.6).",
        reference_policy=ReferencePolicy(profile="gold"),
    )
    equation_refs = [ref for ref in refs if ref.get("_equation_labels")]

    assert len(equation_refs) == 2
    assert equation_refs[0]["raw"] == "System (2.1)"
    assert equation_refs[0]["_equation_labels"] == ["2.1"]
    assert equation_refs[1]["_equation_labels"] == ["A.1", "B.6"]


def test_equation_number_uses_aux_reverse_mapping_to_label_index() -> None:
    tex = (
        "\\begin{subequations}\\label{eq:sys}\n"
        "\\begin{align}x=y\\end{align}\n"
        "\\end{subequations}\n"
        "\\begin{remark}See (3.1).\\end{remark}\n"
    )
    statements, ref_objects = _link(tex, aux_label_to_number={"eq:sys": "3.1"})
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "label"
    assert ref_objects[0]["latex_label"] == "eq:sys"
