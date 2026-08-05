from __future__ import annotations

import pytest

from doc_processing.latex_utils.references import normalization

from doc_processing.latex_utils.references.commands import (
    BIBITEM_RE,
    CITE_COMMAND_RE,
    LABEL_RE,
    scan_reference_commands,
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
from doc_processing.latex_utils.statements.normalization import (
    analyze_statement_text,
    normalize_statement_text,
)
from doc_processing.latex_utils.syntax.text import (
    normalize_latex_text,
    strip_latex_comments,
)


def test_normalize_type_aliases_and_plural() -> None:
    assert normalize_type("Thm.") == "theorem"
    assert normalize_type("Corollaries") == "corollary"
    assert normalize_type("assump") == "assumption"
    assert normalize_type("Axioms") == "axiom"
    assert normalize_type("Constructions") == "construction"
    assert normalize_type("Conventions") == "convention"
    assert normalize_type("Questions") == "question"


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
    assert normalize_statement_text(text) == "for n ge 1 alpha n exists"


def test_normalize_statement_text_maps_arrow_to_implies_not_ge() -> None:
    normalized = normalize_statement_text("If a=>b and c>=d then done.")

    assert "implies" in normalized
    assert "ge" in normalized


def test_normalize_statement_text_handles_font_macros_and_dropped_refs() -> None:
    text = (
        r"\thlabel{th:fmt} For each $x\in\mathcal{X}$, let "
        r"$\bm{v}=\mathbf{y}$ in \emph{normal form}; see \Cref{sec:one}."
    )

    assert (
        normalize_statement_text(text) == "for each x in x let v y in normal form see"
    )


def test_statement_normalization_preserves_curated_identity_commands() -> None:
    membership = normalize_statement_text(r"The theory of $(\N,\P(\N));+,\in$.")
    multiplication = normalize_statement_text(r"The theory of $(\N);+,\times$.")

    assert membership == "the theory of n p n in"
    assert multiplication == "the theory of n times"
    assert membership != multiplication


def test_statement_normalization_drops_layout_and_arbitrary_command_names() -> None:
    normalized = normalize_statement_text(
        r"\displaystyle \hat{x}=\frac{a}{b}\quad\tag{2}\authorMacro{z}"
    )

    assert normalized == "x a b 2 z"


def test_statement_normalization_canonicalizes_equivalent_command_spellings() -> None:
    choose = analyze_statement_text(r"{n \choose k}")
    binomial = analyze_statement_text(r"\binom{n}{k}")

    assert choose.text == "n k"
    assert binomial.text == choose.text
    assert binomial.exact_key == choose.exact_key


def test_statement_normalization_tracks_erased_unknown_commands() -> None:
    foo = analyze_statement_text(r"x \Foo y")
    bar = analyze_statement_text(r"x \Bar y")

    assert foo.text == bar.text == "x y"
    assert foo.unknown_commands == ("Foo",)
    assert bar.unknown_commands == ("Bar",)
    assert foo.exact_key is None
    assert bar.exact_key is None


def test_statement_normalization_distinguishes_lossy_math_structures() -> None:
    fraction = analyze_statement_text(r"\frac{n}{k}")
    binomial = analyze_statement_text(r"\binom{n}{k}")

    assert fraction.text == binomial.text == "n k"
    assert fraction.lossy_commands == ("fraction",)
    assert binomial.lossy_commands == ("binomial",)
    assert fraction.exact_key != binomial.exact_key


def test_statement_normalization_keeps_mapsto_distinct_from_to() -> None:
    assert normalize_statement_text(r"x \mapsto y") == "x mapsto y"
    assert normalize_statement_text(r"x \to y") == "x to y"


def test_generic_normalization_still_drops_unknown_commands_by_default() -> None:
    assert normalize_latex_text(r"x \unknown y") == "x y"


def test_latex_delimiter_cleanup_does_not_corrupt_arrow_commands() -> None:
    assert normalize_statement_text(r"x \rightarrow y") == "x to y"
    assert normalize_statement_text(r"x \Rightarrow y") == "x implies y"


def test_reference_fallback_drops_starred_spaced_and_unsupported_ranges() -> None:
    text = (
        r"Use \ref* {Secret:One}, \Vref{Secret:Two}, and "
        r"\Crefrange{Secret:Three}{Secret:Four}."
    )

    assert normalize_statement_text(text) == "use and"


def test_shared_latex_command_patterns_match_optional_spacing() -> None:
    assert LABEL_RE.search(r"\label {thm:1}").group(1) == "thm:1"
    eqref, starred = scan_reference_commands(r"\eqref {eq:main} then \ref* {Exact:Key}")
    assert eqref.command == "eqref"
    assert eqref.arguments == ("eq:main",)
    assert starred.command == "ref"
    assert starred.starred is True
    assert starred.arguments == ("Exact:Key",)
    assert (
        CITE_COMMAND_RE.search(r"\cite [p. 1] {AB12, CD34}").group("keys")
        == "AB12, CD34"
    )
    assert BIBITEM_RE.search(r"\bibitem [X] {ref:key}").group(1) == "ref:key"


def test_reference_command_scanner_ignores_comments_and_escaped_starts() -> None:
    text = (
        "% \\nameref{commented}\n"
        r"\\ref{escaped} "
        r"\nameref{name:key} \ref{ref:key} \cref{cref:key} \Cref{upper:key}"
    )

    commands = scan_reference_commands(text)

    assert [(command.command, command.arguments) for command in commands] == [
        ("nameref", ("name:key",)),
        ("ref", ("ref:key",)),
        ("cref", ("cref:key",)),
        ("cref", ("upper:key",)),
    ]
    assert all(
        text[command.start : command.end].startswith("\\") for command in commands
    )


def test_reference_command_scanner_honors_precomputed_ignored_spans() -> None:
    before = r"\ref{before}"
    ignored = (
        r"\ref{hidden-ref}\nameref{hidden-name}"
        r"\crefrange{hidden-first}{hidden-last}"
    )
    after = r"\nameref{after}"
    text = f"{before}{ignored}{after}"
    ignored_start = len(before)

    commands = scan_reference_commands(
        text,
        ignored_spans=((ignored_start, ignored_start + len(ignored)),),
    )

    assert [(command.command, command.arguments) for command in commands] == [
        ("ref", ("before",)),
        ("nameref", ("after",)),
    ]
    assert [(command.start, command.end) for command in commands] == [
        (0, len(before)),
        (len(before) + len(ignored), len(text)),
    ]


def test_reference_range_scanner_preserves_argument_spans_and_bounded_failure() -> None:
    text = r"prefix \Crefrange{first}{last} suffix"
    (command,) = scan_reference_commands(text)

    assert command.command == "crefrange"
    assert command.arity == 2
    assert command.arguments == ("first", "last")
    assert tuple(text[start:end] for start, end in command.argument_spans) == (
        "first",
        "last",
    )
    assert command.complete is True
    assert command.reason is None

    (malformed,) = scan_reference_commands(r"\crefrange{first}{unterminated")
    assert malformed.complete is False
    assert malformed.reason == "unclosed_argument"
    assert len(malformed.arguments) == 2

    (comment_spaced,) = scan_reference_commands(
        "\\crefrange{first}% source note\n{last}"
    )
    assert comment_spaced.complete is True
    assert comment_spaced.arguments == ("first", "last")

    inline = "\\ref{thm:% source note\none}"
    (inline_command,) = scan_reference_commands(inline)
    assert inline_command.arguments == ("thm:one",)
    assert (
        inline[
            inline_command.argument_spans[0][0] : inline_command.argument_spans[0][1]
        ]
        == "thm:% source note\none"
    )

    inline_range = "\\crefrange{first% note\n:a}{last% note\n:b}"
    (range_command,) = scan_reference_commands(inline_range)
    assert range_command.arguments == ("first:a", "last:b")
    assert tuple(
        inline_range[start:end] for start, end in range_command.argument_spans
    ) == ("first% note\n:a", "last% note\n:b")
