from __future__ import annotations

from latex_utils.normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from latex_utils.text_normalization import normalize_latex_text, strip_latex_comments


def test_normalize_type_aliases_and_plural() -> None:
    assert normalize_type("Thm.") == "theorem"
    assert normalize_type("Corollaries") == "corollary"
    assert normalize_type("assump") == "assumption"


def test_label_normalization_modes() -> None:
    assert normalize_label_canonical(" (Thm.LD) ") == "thm.ld"
    assert normalize_label_verbatim(" (Thm.LD) ") == "Thm.LD"


def test_reference_normalization_strips_subitem_and_preserves_mode() -> None:
    assert normalize_reference_label_canonical("A.2 (i)") == "a.2"
    assert normalize_reference_label_verbatim("A.2 (i)") == "A.2"


def test_strip_latex_comments_preserves_escaped_percent() -> None:
    assert strip_latex_comments(r"value \% stays % comment") == r"value \% stays  "


def test_normalize_latex_text_handles_refs_and_commands() -> None:
    text = r"For $n\ge 1$, see \eqref{eq:main} and \cite{foo} where \mathrm{bel}_n=x^n."
    assert normalize_latex_text(text) == "for n 1 see and where bel n x n"
