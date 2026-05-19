from __future__ import annotations

from doc_processing.latex_utils import (
    LABEL_RE,
    RE,
    ReferencePolicy,
    normalize_latex_text,
    normalize_latex_structure_aliases,
    normalize_reference_label_canonical,
    parse_equation_labels,
)
from doc_processing.latex_utils.references import parsing as reference_parsing
from doc_processing.latex_utils.statements import shorthand
from doc_processing.latex_utils.syntax import environments, text


def test_public_facade_exports_common_latex_helpers() -> None:
    assert ReferencePolicy().profile == "gold"
    assert LABEL_RE.search(r"\label {thm:1}").group(1) == "thm:1"
    assert normalize_reference_label_canonical("A.2 (i)") == "a.2"
    assert normalize_latex_text(r"See \eqref{eq:a} and $\alpha\ge 0$.") == (
        "see and alpha 0"
    )
    assert parse_equation_labels(
        "(A.2)(i)",
        normalize_reference_label_fn=normalize_reference_label_canonical,
    ) == ["a.2"]
    assert RE is text.RE


def test_canonical_subpackages_export_parser_internals() -> None:
    assert reference_parsing.TAG_RE.search(r"\tag{2.1}").group(1) == "2.1"
    assert shorthand.normalize_shorthand_env_endings(r"\begin{theorem}X\et") == (
        r"\begin{theorem}X\end{theorem}"
    )
    assert normalize_latex_structure_aliases(
        r"\newcommand{\bt}{\begin{theorem}}\bt X\et"
    ).endswith(r"\begin{theorem} X\end{theorem}")
    assert environments.scan_latex_document(
        r"\begin{equation}x=1\end{equation}"
    ).environments
