from __future__ import annotations

from backend.latex_utils.reference_normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from backend.latex_utils.core import BIBITEM_RE, CITE_COMMAND_RE, LABEL_RE, REF_COMMAND_RE
from backend.latex_utils.tex_normalization import is_position_commented, normalize_latex_text, strip_latex_comments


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


def test_is_position_commented_detects_unescaped_percent_only() -> None:
    text = "alpha \\% literal\nbeta % comment \\label{x}\n"
    assert not is_position_commented(text, text.index("literal"))
    assert is_position_commented(text, text.index("\\label"))


def test_shared_latex_command_patterns_match_optional_spacing() -> None:
    assert LABEL_RE.search(r"\label {thm:1}").group(1) == "thm:1"
    assert REF_COMMAND_RE.search(r"\eqref {eq:main}").group("labels") == "eq:main"
    assert CITE_COMMAND_RE.search(r"\cite [p. 1] {AB12, CD34}").group("keys") == "AB12, CD34"
    assert BIBITEM_RE.search(r"\bibitem [X] {ref:key}").group(1) == "ref:key"
