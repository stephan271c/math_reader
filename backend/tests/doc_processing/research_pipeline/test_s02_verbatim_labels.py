from __future__ import annotations

from pathlib import Path

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.reference_linking import (
    link_references,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.statement_extraction import (
    parse_statements,
)


def test_s02_statement_label_preserves_case() -> None:
    tex = r"\begin{theorem}\label{Thm.LD}Sample\end{theorem}"
    statements = parse_statements(tex, Path("main.tex"))

    assert statements[0]["label"] == "Thm.LD"
    assert statements[0]["_all_labels"] == ["Thm.LD"]


def test_s02_linking_is_case_insensitive_but_emits_verbatim_target() -> None:
    tex = "\n".join(
        [
            r"\begin{theorem}\label{Thm.LD}Sample\end{theorem}",
            r"\begin{remark}See \ref{thm.ld}.\end{remark}",
        ]
    )
    statements = parse_statements(tex, Path("main.tex"))
    for idx, statement in enumerate(statements):
        statement["index"] = idx

    link_references(
        statements,
        equation_candidates=[],
        bibliography_registry={},
        non_math_label_scopes={},
        non_math_label_objects={},
        aux_label_to_number={},
        aux_bib_key_to_marker={},
        aux_compile_available=False,
        reference_policy=ReferencePolicy(),
    )

    ref = statements[1]["references"][0]
    assert ref["target_index"] == 0
    assert ref["target"] == "Thm.LD"
    assert ref["orphaned"] is False
