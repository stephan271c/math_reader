from pathlib import Path

import pytest

from doc_processing.tex_source.latex_parser.statement_extraction import (
    parse_statement_facts,
)
from doc_processing.tex_source.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)
from doc_processing.tex_source.latex_utils.statements.discovery import (
    discover_statement_environment_types,
    discover_statement_environments,
)
from doc_processing.tex_source.latex_utils.statements.shorthand import (
    normalize_shorthand_env_endings,
)


@pytest.mark.parametrize(
    "tex",
    [
        pytest.param(
            "\\newcommand{\\bdefn}{\\begin{defn}}\n"
            "\\newcommand{\\edefn}{\\end{defn}}\n",
            id="newcommand-env-body",
        ),
        pytest.param(
            "\\newcommand{\\bex}[1]{\\begin{example}\\label{#1}}\n"
            "\\newcommand{\\eex}{\\end{example}}",
            id="argument-macro-env-body",
        ),
        pytest.param(
            "\\newcommand{\\bcor}{\\begin{Corollary}}\n",
            id="corollary-macro-body",
        ),
    ],
)
def test_macro_definition_bodies_are_not_statements(tex: str) -> None:
    assert parse_statement_facts(tex, Path("paper.tex")) == []


@pytest.mark.parametrize(
    ("tex", "expected_type", "expected_statement"),
    [
        pytest.param(
            (
                "\\newcommand{\\bthm}{\\begin{theorem}}\n"
                "\\newcommand{\\ethm}{\\end{theorem}}\n"
                "\\bthm Real theorem. \\ethm"
            ),
            "theorem",
            "Real theorem.",
            id="newcommand-begin-end",
        ),
        pytest.param(
            (
                "\\def\\blem{\\begin{lemma}}\n"
                "\\def\\elem{\\end{lemma}}\n"
                "\\blem Real lemma. \\elem"
            ),
            "lemma",
            "Real lemma.",
            id="def-begin-end",
        ),
        pytest.param(
            (
                "\\newcommand{\\bprop}{\\begin{proposition}}\n"
                "\\newcommand{\\eprop}{\\end{proposition}}\n"
                "\\bprop Real proposition. \\eprop"
            ),
            "proposition",
            "Real proposition.",
            id="proposition-begin-end",
        ),
    ],
)
def test_begin_end_alias_extracts_statement(
    tex: str, expected_type: str, expected_statement: str
) -> None:
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].canonical_type == expected_type
    assert statements[0].statement == expected_statement


def test_alias_uses_in_math_and_definitions_are_not_rewritten() -> None:
    tex = (
        "\\newcommand{\\bthm}{\\begin{theorem}}\n"
        "\\newcommand{\\ethm}{\\end{theorem}}\n"
        "\\newcommand{\\stored}{\\bthm Fake. \\ethm}\n"
        "$\\bthm Fake in math. \\ethm$\n"
        "\\bthm Real theorem. \\ethm"
    )
    normalized = normalize_latex_structure_aliases(tex)
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert "\\newcommand{\\stored}{\\bthm Fake. \\ethm}" in normalized
    assert "$\\bthm Fake in math. \\ethm$" in normalized
    assert len(statements) == 1
    assert statements[0].statement == "Real theorem."


def test_alias_with_arguments_is_not_rewritten() -> None:
    tex = (
        "\\newcommand{\\bthm}[1]{\\begin{theorem}}\n"
        "\\newcommand{\\ethm}{\\end{theorem}}\n"
        "\\bthm{Title} Not extracted. \\ethm"
    )

    assert parse_statement_facts(tex, Path("paper.tex")) == []


def test_newenvironment_wrapper_definition_is_not_statement() -> None:
    tex = (
        "\\newtheorem{theo}{Theorem}[section]\n"
        "\\newenvironment{theorem}[1][]\n"
        "{\\begin{theo}[#1]\\begin{leftbar}}\n"
        "{\\end{leftbar}\\end{theo}}\n"
        "\\begin{theorem}Real wrapped theorem.\\end{theorem}\n"
    )
    normalized = normalize_shorthand_env_endings(tex)
    env_names, env_to_type = discover_statement_environments({"paper.tex": normalized})
    statements = parse_statement_facts(
        tex,
        Path("paper.tex"),
        normalized_content=normalized,
        statement_env_names=env_names,
        statement_env_to_type=env_to_type,
    )

    assert len(statements) == 1
    assert statements[0].canonical_type == "theorem"
    assert statements[0].statement == "Real wrapped theorem."


def test_explicit_math_ep_macro_is_not_normalized_as_statement_end() -> None:
    tex = (
        "\\newcommand{\\ep}{\\varepsilon}\n"
        "\\begin{proposition}"
        "Let $0<\\ep<1$. Then $C(\\ep)>0$ exists."
        "\\end{proposition}"
    )
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert "\\ep" in statements[0].statement
    assert "\\end{proposition}" not in statements[0].statement


def test_explicit_ep_statement_end_alias_still_extracts() -> None:
    tex = "\\def\\ep{\\end{proposition}}\n\\begin{proposition}A proposition.\\ep"
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].canonical_type == "proposition"
    assert statements[0].statement == "A proposition."


@pytest.mark.parametrize(
    ("tex", "expected_statements"),
    [
        pytest.param(
            (
                "\\def\\ep{\\end{proposition}}\n"
                "\\begin{proposition}First.\\ep\n"
                "\\renewcommand{\\ep}{\\varepsilon}\n"
                "\\begin{proposition}Let $\\ep>0$.\\end{proposition}"
            ),
            ["First.", "Let $\\ep>0$."],
            id="statement-end-to-math",
        ),
        pytest.param(
            (
                "\\newcommand{\\ep}{\\varepsilon}\n"
                "\\begin{proposition}Let $\\ep>0$.\\end{proposition}\n"
                "\\renewcommand{\\ep}{\\end{proposition}}\n"
                "\\begin{proposition}Second.\\ep"
            ),
            ["Let $\\ep>0$.", "Second."],
            id="math-to-statement-end",
        ),
    ],
)
def test_shorthand_redefinition_is_position_sensitive(
    tex: str, expected_statements: list[str]
) -> None:
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 2
    assert [statement.statement for statement in statements] == expected_statements


def test_shorthand_uses_in_math_and_definitions_are_not_rewritten() -> None:
    tex = "\\newcommand{\\stored}{\\ep}\n\\begin{proposition}Let $\\ep>0$. Done.\\ep"
    normalized = normalize_shorthand_env_endings(tex)

    assert "\\newcommand{\\stored}{\\ep}" in normalized
    assert "$\\ep>0$" in normalized
    assert "Done.\\end{proposition}" in normalized


def test_commented_math_macro_definition_does_not_suppress_shorthand() -> None:
    tex = "%\\newcommand{\\ep}{\\varepsilon}\n\\begin{proposition}A.\\ep"
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].statement == "A."


def test_statement_match_inside_definition_does_not_block_trailing_proof() -> None:
    tex = (
        "\\begin{theorem}Real theorem.\\end{theorem}\n"
        "\\newcommand{\\fake}{\\begin{theorem}Fake.\\end{theorem}}\n"
        "\\begin{proof}Real proof.\\end{proof}"
    )
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].statement == "Real theorem."
    assert statements[0].proof == "\\begin{proof}Real proof.\\end{proof}"


def test_begin_alias_inside_definition_does_not_consume_real_statement() -> None:
    tex = (
        "\\newcommand{\\bt}{\\begin{theorem}}\n"
        "\\begin{theorem}Real theorem.\\end{theorem}"
    )
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].statement == "Real theorem."


def test_proof_environment_inside_definition_is_not_attached() -> None:
    tex = (
        "\\begin{theorem}Real theorem.\\end{theorem}\n"
        "\\newcommand{\\fakeproof}{\\begin{proof}Fake.\\end{proof}}\n"
        "\\begin{proof}Real proof.\\end{proof}"
    )
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].proof == "\\begin{proof}Real proof.\\end{proof}"


def test_proof_markers_inside_math_are_ignored_for_trailing_proofs() -> None:
    tex = (
        "\\begin{theorem}Real theorem.\\end{theorem}\n"
        "$\\begin{proof}Fake.\\end{proof}$\n"
        "\\begin{proof}Real proof.\\end{proof}"
    )
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].proof == "\\begin{proof}Real proof.\\end{proof}"


def test_statement_end_marker_inside_math_does_not_truncate_statement() -> None:
    tex = (
        "\\begin{theorem}"
        "Let $x=\\end{theorem}$ be a displayed token. Continue."
        "\\end{theorem}"
    )
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert (
        statements[0].statement
        == "Let $x=\\end{theorem}$ be a displayed token. Continue."
    )


def test_statement_environment_inside_math_is_ignored() -> None:
    tex = (
        "$\\begin{theorem}Fake.\\end{theorem}$\n"
        "\\begin{theorem}Real theorem.\\end{theorem}"
    )
    statements = parse_statement_facts(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0].statement == "Real theorem."


@pytest.mark.parametrize(
    ("tex", "expected_type"),
    [
        pytest.param(
            "\\newtheorem{teor}{Theorem}\\begin{teor}\\label{t:1}Body.\\end{teor}",
            "theorem",
            id="newtheorem",
        ),
        pytest.param(
            "\\declaretheorem[name={Theorem}]{teor}\\begin{teor}\\label{t:1}Body.\\end{teor}",
            "theorem",
            id="declaretheorem",
        ),
        pytest.param(
            "\\spnewtheorem{teor}{Theorem}{\\bfseries}{\\itshape}"
            "\\begin{teor}\\label{t:1}Body.\\end{teor}",
            "theorem",
            id="spnewtheorem",
        ),
        pytest.param(
            "\\newmdtheoremenv{teor}{Theorem}\\begin{teor}\\label{t:1}Body.\\end{teor}",
            "theorem",
            id="newmdtheoremenv",
        ),
    ],
)
def test_custom_statement_environment_is_parsed(tex: str, expected_type: str) -> None:
    env_names, env_to_type = discover_statement_environments({"paper.tex": tex})
    statements = parse_statement_facts(
        tex,
        Path("paper.tex"),
        statement_env_names=env_names,
        statement_env_to_type=env_to_type,
    )

    assert len(statements) == 1
    assert statements[0].canonical_type == expected_type
    assert statements[0].latex_label == "t:1"


@pytest.mark.parametrize(
    "declaration",
    [
        "\\newtheorem % declaration\n {construction} % title\n {Construction}",
        "\\declaretheorem % options\n [name={Construction}] % env\n {construction}",
        "\\spnewtheorem % env\n {construction} % title\n {Construction}{x}{y}",
        "\\newmdtheoremenv % options\n [style=x] {construction} % title\n {Construction}",
    ],
)
def test_statement_declarations_accept_legal_space_and_comments(
    declaration: str,
) -> None:
    tex = (
        declaration + "\\begin % gap\n {construction}Body.\\end % gap\n {construction}"
    )
    discovery = discover_statement_environment_types({"paper.tex": tex})
    statements = parse_statement_facts(
        tex,
        Path("paper.tex"),
        statement_env_names=list(discovery.environment_names),
        statement_env_to_type={
            key: value.canonical_type for key, value in discovery.decisions.items()
        },
        statement_type_decisions=discovery.decisions,
    )

    assert len(statements) == 1
    statement = statements[0]
    assert statement.canonical_type == "construction"
    assert statement.source_environment == "construction"
    assert statement.source_title == "Construction"
    assert statement.display_type == "Construction"
    assert statement.type_mapping == "exact"
    assert tex[statement.statement_span[0] : statement.statement_span[1]] == "Body."


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param(
            r"\spnewtheorem{result}[theorem]{Result}{x}{y}",
            id="plain",
        ),
        pytest.param(
            "\\spnewtheorem % command\n"
            " {result} % environment\n"
            " [theorem] % shared counter\n"
            " {Result}{x}{y}",
            id="comments",
        ),
        pytest.param(
            r"\spnewtheorem*{result}[theorem]{Result}{x}{y}",
            id="starred",
        ),
    ],
)
def test_spnewtheorem_accepts_shared_counter_before_title(
    declaration: str,
) -> None:
    tex = declaration + r"\begin{result}Body.\end{result}"

    discovery = discover_statement_environment_types({"paper.tex": tex})
    decision = discovery.decisions["result"]
    statements = parse_statement_facts(
        tex,
        Path("paper.tex"),
        statement_env_names=list(discovery.environment_names),
        statement_env_to_type={
            key: value.canonical_type for key, value in discovery.decisions.items()
        },
        statement_type_decisions=discovery.decisions,
    )

    assert discovery.unsupported_syntax_count == 0
    assert decision.source_environment == "result"
    assert decision.declared_title == "Result"
    assert decision.display_type == "Result"
    assert decision.canonical_type == "other"
    assert decision.mapping == "neutral"
    assert len(statements) == 1
    statement = statements[0]
    assert tex[statement.statement_span[0] : statement.statement_span[1]] == "Body."


def test_malformed_spnewtheorem_shared_counter_is_unsupported() -> None:
    discovery = discover_statement_environment_types(
        {"paper.tex": r"\spnewtheorem{result}[theorem{Result}{x}{y}"}
    )

    assert discovery.unsupported_syntax_count == 1
    assert "result" not in discovery.decisions


def test_oversized_malformed_shared_counter_does_not_hide_later_declaration() -> None:
    tex = (
        r"\spnewtheorem{broken}["
        + ("x" * 2_000)
        + "\n"
        + r"\spnewtheorem{result}[theorem]{Result}{x}{y}"
    )

    discovery = discover_statement_environment_types({"paper.tex": tex})

    assert discovery.unsupported_syntax_count == 1
    assert discovery.decisions["result"].declared_title == "Result"


def test_unknown_source_statement_type_maps_to_neutral_other() -> None:
    tex = r"\newtheorem{gadget}{Gadget}\begin{gadget}Body.\end{gadget}"
    discovery = discover_statement_environment_types({"paper.tex": tex})
    statements = parse_statement_facts(
        tex,
        Path("paper.tex"),
        statement_env_names=list(discovery.environment_names),
        statement_env_to_type={
            key: value.canonical_type for key, value in discovery.decisions.items()
        },
        statement_type_decisions=discovery.decisions,
    )

    assert len(statements) == 1
    statement = statements[0]
    assert statement.canonical_type == "other"
    assert statement.source_environment == "gadget"
    assert statement.source_title == "Gadget"
    assert statement.display_type == "Gadget"
    assert statement.type_mapping == "neutral"


@pytest.mark.parametrize(
    "inactive_declaration",
    [
        r"\newcommand{\setup}{\newtheorem{gadget}{Gadget}}",
        r"\begin{verbatim}\newtheorem{gadget}{Gadget}\end{verbatim}",
    ],
)
def test_inactive_or_protected_declaration_does_not_register_environment(
    inactive_declaration: str,
) -> None:
    tex = inactive_declaration + r"\begin{gadget}Not active.\end{gadget}"
    discovery = discover_statement_environment_types({"paper.tex": tex})

    assert "gadget" not in discovery.decisions
    assert (
        parse_statement_facts(
            tex,
            Path("paper.tex"),
            statement_env_names=list(discovery.environment_names),
            statement_env_to_type={
                key: value.canonical_type for key, value in discovery.decisions.items()
            },
            statement_type_decisions=discovery.decisions,
        )
        == []
    )


def test_custom_environment_identity_is_case_sensitive() -> None:
    tex = (
        r"\newtheorem{Foo}{Lemma}\newtheorem{foo}{Theorem}"
        r"\begin{Foo}Upper.\end{Foo}\begin{foo}Lower.\end{foo}"
    )
    discovery = discover_statement_environment_types({"paper.tex": tex})
    statements = parse_statement_facts(
        tex,
        Path("paper.tex"),
        statement_env_names=list(discovery.environment_names),
        statement_env_to_type={
            key: value.canonical_type for key, value in discovery.decisions.items()
        },
        statement_type_decisions=discovery.decisions,
    )

    assert [(row.environment_name, row.canonical_type) for row in statements] == [
        ("Foo", "lemma"),
        ("foo", "theorem"),
    ]


def test_mismatched_environment_case_does_not_form_a_statement() -> None:
    tex = r"\newtheorem{Foo}{Theorem}\begin{Foo}Body.\end{foo}"
    discovery = discover_statement_environment_types({"paper.tex": tex})

    assert (
        parse_statement_facts(
            tex,
            Path("paper.tex"),
            statement_env_names=list(discovery.environment_names),
            statement_env_to_type={
                key: value.canonical_type for key, value in discovery.decisions.items()
            },
            statement_type_decisions=discovery.decisions,
        )
        == []
    )
