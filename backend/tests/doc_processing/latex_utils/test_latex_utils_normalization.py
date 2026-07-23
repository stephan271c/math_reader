from __future__ import annotations

import pytest

from doc_processing.latex_utils.references import normalization

from doc_processing.latex_utils.references.commands import (
    BIBITEM_RE,
    CITE_COMMAND_RE,
    LABEL_RE,
    REF_COMMAND_RE,
)
from doc_processing.latex_utils.references.labels import (
    infer_non_math_label_reason,
    parse_typed_label_suffix,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_source_label_key,
    normalize_type,
)
from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.latex_utils.syntax.text import (
    normalize_latex_text,
    strip_latex_comments,
)


def test_normalize_type_aliases_and_plural() -> None:
    assert normalize_type("Thm.") == "theorem"
    assert normalize_type("Corollaries") == "corollary"
    assert normalize_type("assump") == "assumption"


def test_label_normalization_modes() -> None:
    assert normalize_label_canonical(" (Thm.LD) ") == "thm.ld"
    assert normalize_label_verbatim(" (Thm.LD) ") == "Thm.LD"


@pytest.mark.parametrize(
    "label",
    ["thm", "(thm)", "[thm]", "{thm}", "thm(a)", "Thm", "thm:a/b-c_d"],
)
def test_source_label_keys_preserve_authoritative_content(label: str) -> None:
    assert normalize_source_label_key(label) == label


def test_source_label_normalization_is_independent_of_prose_normalizers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_value: object) -> None:
        raise AssertionError("prose label normalization must not be called")

    monkeypatch.setattr(normalization, "normalize_label_canonical", fail)
    monkeypatch.setattr(normalization, "normalize_reference_label_canonical", fail)

    assert normalize_source_label_key(" [Thm(a)] ") == " [Thm(a)] "
    assert normalize_source_label_key(3) is None
    assert normalize_source_label_key("") is None


def test_reference_normalization_strips_subitem_and_preserves_mode() -> None:
    assert normalize_reference_label_canonical("A.2 (i)") == "a.2"
    assert normalize_reference_label_verbatim("A.2 (i)") == "A.2"


def test_parse_typed_label_suffix_normalizes_prefix_and_suffix() -> None:
    assert parse_typed_label_suffix("Thm:1.2(a)") == ("theorem", "1.2")
    assert parse_typed_label_suffix("remark:intro") is None


def test_infer_non_math_label_reason_prefers_context_then_prefix_boundaries() -> None:
    assert (
        infer_non_math_label_reason("fig:main", r"\begin{figure}\label{fig:main}")
        == "figure"
    )
    assert infer_non_math_label_reason("sec2", r"\label{sec2}") == "section"
    assert infer_non_math_label_reason("fight:main", r"\label{fight:main}") is None


def test_strip_latex_comments_preserves_escaped_percent() -> None:
    assert strip_latex_comments(r"value \% stays % comment") == r"value \% stays  "


def test_normalize_latex_text_handles_refs_and_commands() -> None:
    text = r"For $n\ge 1$, see \eqref{eq:main} and \cite{foo} where \mathrm{bel}_n=x^n."
    assert normalize_latex_text(text) == "for n 1 see and where bel n x n"


def test_normalize_statement_text_strips_leading_statement_label() -> None:
    text = r"Theorem 2.1 (Main). For $n\ge 1$, \alpha_n exists."
    assert normalize_statement_text(text) == "for n 1 alpha n exists"


def test_normalize_statement_text_maps_arrow_to_implies_not_ge() -> None:
    normalized = normalize_statement_text("If a=>b and c>=d then done.")

    assert "implies" in normalized
    assert "ge" in normalized


def test_normalize_statement_text_handles_font_macros_and_dropped_refs() -> None:
    text = (
        r"\thlabel{th:fmt} For each $x\in\mathcal{X}$, let "
        r"$\bm{v}=\mathbf{y}$ in \emph{normal form}; see \Cref{sec:one}."
    )

    assert normalize_statement_text(text) == "for each x x let v y in normal form see"


def test_reference_fallback_drops_starred_spaced_and_unsupported_ranges() -> None:
    text = (
        r"Use \ref* {Secret:One}, \Vref{Secret:Two}, and "
        r"\Crefrange{Secret:Three}{Secret:Four}."
    )

    assert normalize_statement_text(text) == "use and"


def test_shared_latex_command_patterns_match_optional_spacing() -> None:
    assert LABEL_RE.search(r"\label {thm:1}").group(1) == "thm:1"
    assert REF_COMMAND_RE.search(r"\eqref {eq:main}").group("labels") == "eq:main"
    starred = REF_COMMAND_RE.search(r"\ref* {Exact:Key}")
    assert starred is not None
    assert starred.group("cmd") == "ref"
    assert starred.group("star") == "*"
    assert starred.group("labels") == "Exact:Key"
    assert (
        CITE_COMMAND_RE.search(r"\cite [p. 1] {AB12, CD34}").group("keys")
        == "AB12, CD34"
    )
    assert BIBITEM_RE.search(r"\bibitem [X] {ref:key}").group(1) == "ref:key"
