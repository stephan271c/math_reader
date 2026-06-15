from pathlib import Path

import pytest

from doc_processing.research_pipeline.s02_tex_extract.latex_parser.statement_extraction import (
    parse_statements,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.discovery import (
    discover_statement_environments,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.shorthand import (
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
    assert parse_statements(tex, Path("paper.tex")) == []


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
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["type"] == expected_type
    assert statements[0]["statement"] == expected_statement


def test_alias_uses_in_math_and_definitions_are_not_rewritten() -> None:
    tex = (
        "\\newcommand{\\bthm}{\\begin{theorem}}\n"
        "\\newcommand{\\ethm}{\\end{theorem}}\n"
        "\\newcommand{\\stored}{\\bthm Fake. \\ethm}\n"
        "$\\bthm Fake in math. \\ethm$\n"
        "\\bthm Real theorem. \\ethm"
    )
    normalized = normalize_latex_structure_aliases(tex)
    statements = parse_statements(tex, Path("paper.tex"))

    assert "\\newcommand{\\stored}{\\bthm Fake. \\ethm}" in normalized
    assert "$\\bthm Fake in math. \\ethm$" in normalized
    assert len(statements) == 1
    assert statements[0]["statement"] == "Real theorem."


def test_alias_with_arguments_is_not_rewritten() -> None:
    tex = (
        "\\newcommand{\\bthm}[1]{\\begin{theorem}}\n"
        "\\newcommand{\\ethm}{\\end{theorem}}\n"
        "\\bthm{Title} Not extracted. \\ethm"
    )

    assert parse_statements(tex, Path("paper.tex")) == []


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
    statements = parse_statements(
        tex,
        Path("paper.tex"),
        normalized_content=normalized,
        statement_env_names=env_names,
        statement_env_to_type=env_to_type,
    )

    assert len(statements) == 1
    assert statements[0]["type"] == "theorem"
    assert statements[0]["statement"] == "Real wrapped theorem."


def test_explicit_math_ep_macro_is_not_normalized_as_statement_end() -> None:
    tex = (
        "\\newcommand{\\ep}{\\varepsilon}\n"
        "\\begin{proposition}"
        "Let $0<\\ep<1$. Then $C(\\ep)>0$ exists."
        "\\end{proposition}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert "\\ep" in statements[0]["statement"]
    assert "\\end{proposition}" not in statements[0]["statement"]


def test_explicit_ep_statement_end_alias_still_extracts() -> None:
    tex = "\\def\\ep{\\end{proposition}}\n\\begin{proposition}A proposition.\\ep"
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["type"] == "proposition"
    assert statements[0]["statement"] == "A proposition."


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
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 2
    assert [statement["statement"] for statement in statements] == expected_statements


def test_shorthand_uses_in_math_and_definitions_are_not_rewritten() -> None:
    tex = "\\newcommand{\\stored}{\\ep}\n\\begin{proposition}Let $\\ep>0$. Done.\\ep"
    normalized = normalize_shorthand_env_endings(tex)

    assert "\\newcommand{\\stored}{\\ep}" in normalized
    assert "$\\ep>0$" in normalized
    assert "Done.\\end{proposition}" in normalized


def test_commented_math_macro_definition_does_not_suppress_shorthand() -> None:
    tex = "%\\newcommand{\\ep}{\\varepsilon}\n\\begin{proposition}A.\\ep"
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["statement"] == "A."


def test_statement_match_inside_definition_does_not_block_trailing_proof() -> None:
    tex = (
        "\\begin{theorem}Real theorem.\\end{theorem}\n"
        "\\newcommand{\\fake}{\\begin{theorem}Fake.\\end{theorem}}\n"
        "\\begin{proof}Real proof.\\end{proof}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["statement"] == "Real theorem."
    assert statements[0]["proof"] == "\\begin{proof}Real proof.\\end{proof}"


def test_begin_alias_inside_definition_does_not_consume_real_statement() -> None:
    tex = (
        "\\newcommand{\\bt}{\\begin{theorem}}\n"
        "\\begin{theorem}Real theorem.\\end{theorem}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["statement"] == "Real theorem."


def test_proof_environment_inside_definition_is_not_attached() -> None:
    tex = (
        "\\begin{theorem}Real theorem.\\end{theorem}\n"
        "\\newcommand{\\fakeproof}{\\begin{proof}Fake.\\end{proof}}\n"
        "\\begin{proof}Real proof.\\end{proof}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["proof"] == "\\begin{proof}Real proof.\\end{proof}"


def test_proof_markers_inside_math_are_ignored_for_trailing_proofs() -> None:
    tex = (
        "\\begin{theorem}Real theorem.\\end{theorem}\n"
        "$\\begin{proof}Fake.\\end{proof}$\n"
        "\\begin{proof}Real proof.\\end{proof}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["proof"] == "\\begin{proof}Real proof.\\end{proof}"


def test_statement_end_marker_inside_math_does_not_truncate_statement() -> None:
    tex = (
        "\\begin{theorem}"
        "Let $x=\\end{theorem}$ be a displayed token. Continue."
        "\\end{theorem}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert (
        statements[0]["statement"]
        == "Let $x=\\end{theorem}$ be a displayed token. Continue."
    )


def test_statement_environment_inside_math_is_ignored() -> None:
    tex = (
        "$\\begin{theorem}Fake.\\end{theorem}$\n"
        "\\begin{theorem}Real theorem.\\end{theorem}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["statement"] == "Real theorem."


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
    statements = parse_statements(
        tex,
        Path("paper.tex"),
        statement_env_names=env_names,
        statement_env_to_type=env_to_type,
    )

    assert len(statements) == 1
    assert statements[0]["type"] == expected_type
    assert statements[0]["label"] == "t:1"
