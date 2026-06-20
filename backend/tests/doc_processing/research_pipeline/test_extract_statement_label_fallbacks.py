from unittest.mock import patch

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_parser import (
    reference_linking,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.non_math_labels import (
    collect_non_math_label_objects,
    collect_non_math_label_scopes,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.contracts import (
    ReferenceResolutionResult,
    ReferenceTarget,
)
from tests.doc_processing.research_pipeline.extract_statement_linking_helpers import (
    _link,
)


def test_textual_reference_falls_back_to_typed_label_suffix() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:1}Main theorem.\\end{theorem}\n"
        "\\begin{remark}By Theorem 1 we conclude.\\end{remark}\n"
    )
    statements, _ = _link(tex)
    ref = statements[1]["references"][0]

    assert ref["target_collection"] == "statements"
    assert ref["target_index"] == 0


def test_typed_label_suffix_ambiguity_remains_unlinked() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:1}A.\\end{theorem}\n"
        "\\begin{theorem}\\label{thm-1}B.\\end{theorem}\n"
        "\\begin{remark}By Theorem 1 we conclude.\\end{remark}\n"
    )
    statements, _ = _link(tex)
    ref = statements[2]["references"][0]

    assert ref["resolution_status"] == "unlinked"
    assert ref["orphan_reason"] == "ambiguous"
    assert ref["candidate_count"] == 2


def test_global_label_index_fallback_links_command_ref() -> None:
    tex = (
        "\\begin{mystery}\\label{m:1}Hidden label.\\end{mystery}\n"
        "\\begin{remark}See \\\\ref{m:1}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "label"


def test_malformed_linked_label_target_does_not_create_blank_ref_object() -> None:
    tex = "\\begin{remark}See \\\\ref{m:1}.\\end{remark}\n"

    def fake_resolve_reference_mention(mention, targets, *, policy=None):
        return ReferenceResolutionResult(
            mention=mention,
            status="linked",
            target=ReferenceTarget(
                target_kind="label",
                index=0,
                label="m:1",
                payload={"candidate": {}},
            ),
            candidate_count=1,
        )

    with patch.object(
        reference_linking,
        "resolve_reference_mention",
        fake_resolve_reference_mention,
    ):
        with pytest.raises(
            ValueError,
            match="linked label reference target latex_label must be a non-empty string",
        ):
            _link(tex)


def test_malformed_linked_non_math_target_does_not_create_blank_ref_object() -> None:
    tex = "\\begin{remark}See \\\\ref{fig:main}.\\end{remark}\n"

    def fake_resolve_reference_mention(mention, targets, *, policy=None):
        return ReferenceResolutionResult(
            mention=mention,
            status="linked",
            target=ReferenceTarget(
                target_kind="non_math",
                index=0,
                label="fig:main",
                payload={"candidate": {}},
            ),
            candidate_count=1,
        )

    with patch.object(
        reference_linking,
        "resolve_reference_mention",
        fake_resolve_reference_mention,
    ):
        with pytest.raises(
            ValueError,
            match=(
                "linked non_math reference target object_type "
                "must be a non-empty string"
            ),
        ):
            _link(tex)


def test_textual_reference_emits_confidence_tier() -> None:
    tex = "\\begin{remark}By Theorem 1] we conclude.\\end{remark}\n"
    policy = ReferencePolicy(profile="legacy", textual_absolute_mode="legacy")
    statements, _ = _link(tex, reference_policy=policy)
    ref = statements[0]["references"][0]

    assert ref["confidence_tier"] == "low"
    assert ref["resolution_status"] == "unlinked"


def test_low_confidence_textual_unlinked_can_be_suppressed() -> None:
    tex = "\\begin{remark}By Theorem 1] we conclude.\\end{remark}\n"
    policy = ReferencePolicy(
        profile="legacy",
        textual_absolute_mode="legacy",
        suppress_low_confidence_textual_unlinked=True,
    )
    statements, _ = _link(tex, reference_policy=policy)

    assert statements[0]["references"] == []


def test_non_math_command_ref_marked_out_of_scope() -> None:
    tex = "\\begin{remark}See \\\\ref{fig:main}.\\end{remark}\n"
    statements, _ = _link(tex, non_math_label_scopes={"fig:main": "figure"})
    ref = statements[0]["references"][0]

    assert ref["resolution_status"] == "out_of_scope"
    assert ref["ref_scope"] == "non_math"
    assert ref["out_of_scope_reason"] == "figure"
    assert ref["orphan_reason"] == "out_of_scope"


def test_non_math_command_ref_links_when_scope_all() -> None:
    tex = "\\begin{remark}See \\\\ref{fig:main}.\\end{remark}\n"
    objects = {
        "fig:main": [
            {
                "object_type": "figure",
                "latex_label": "fig:main",
                "source_file": "paper.tex",
                "line_number": 12,
                "line_context": {"prev": "", "line": "line", "next": ""},
                "content_excerpt": "figure context",
            }
        ]
    }
    statements, ref_objects = _link(
        tex,
        reference_policy=ReferencePolicy(reference_scope="all"),
        non_math_label_scopes={"fig:main": "figure"},
        non_math_label_objects=objects,
    )
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref["ref_scope"] == "non_math"
    assert ref_objects[0]["object_type"] == "figure"


def test_collect_non_math_label_objects_extracts_context() -> None:
    tex = "\\begin{figure}\\caption{A}\\label{fig:main}\\end{figure}"
    objects = collect_non_math_label_objects({"paper.tex": tex})

    assert "fig:main" in objects
    assert objects["fig:main"][0]["object_type"] == "figure"


def test_collect_non_math_labels_ignore_commented_labels() -> None:
    tex = "% \\label{fig:ghost}\n\\label{thm:real}"
    scopes = collect_non_math_label_scopes({"paper.tex": tex})
    objects = collect_non_math_label_objects({"paper.tex": tex})

    assert "fig:ghost" not in scopes
    assert "fig:ghost" not in objects


def test_non_math_prefix_boundary_does_not_match_partial_word() -> None:
    tex = "\\label{fight:main}"
    scopes = collect_non_math_label_scopes({"paper.tex": tex})

    assert "fight:main" not in scopes
