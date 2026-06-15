from importlib import import_module
from pathlib import Path

import pytest

from doc_processing.research_pipeline.s02_tex_extract.latex_parser.statement_extraction import (
    parse_statements,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.context import (
    line_number_from_pos,
    line_positions,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.syntax.math_spans import (
    collect_latex_math_spans,
)


_dedupe_statement_rows = import_module(
    "doc_processing.research_pipeline.s02_tex_extract.extract_statements_from_tex"
)._dedupe_statement_rows


def test_statement_only_environment() -> None:
    tex = r"\begin{theorem}Every finite group is complete.\end{theorem}"
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    item = statements[0]
    assert item["statement"] == "Every finite group is complete."
    assert "content" not in item
    assert item["proof"] is None


@pytest.mark.parametrize(
    ("tex", "expected_proof"),
    [
        pytest.param(
            (
                r"\begin{lemma}A statement."
                r"\begin{proof}A proof body.\end{proof}"
                r"\end{lemma}"
            ),
            r"\begin{proof}A proof body.\end{proof}",
            id="inline-begin-proof",
        ),
        pytest.param(
            r"\begin{lemma}A statement. \proof Work follows. \endproof\end{lemma}",
            r"\proof Work follows. \endproof",
            id="inline-backslash-proof-endproof",
        ),
        pytest.param(
            "\\begin{lemma}A statement.\nProof. Details follow.\n\\end{lemma}",
            "Proof. Details follow.",
            id="line-start-proof",
        ),
    ],
)
def test_inline_proof_markers_split_statement(tex: str, expected_proof: str) -> None:
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    item = statements[0]
    assert item["statement"] == "A statement."
    assert item["proof"] == expected_proof


@pytest.mark.parametrize(
    ("tex", "expected_statement_fragment"),
    [
        pytest.param(
            (
                "\\begin{lemma}"
                "Let $x=\\begin{proof}not proof\\end{proof}$ be fixed. Continue."
                "\\end{lemma}"
            ),
            r"\begin{proof}not proof",
            id="begin-proof-inside-math",
        ),
        pytest.param(
            (
                "\\begin{lemma}"
                "A statement. \\newcommand{\\fakeproof}{\\begin{proof}Fake\\end{proof}}"
                " Continue."
                "\\end{lemma}"
            ),
            "Continue.",
            id="proof-marker-inside-definition",
        ),
        pytest.param(
            (
                "\\begin{lemma}\n"
                "A statement.\n"
                "% \\begin{proof}\n"
                "Still statement text.\n"
                "\\end{lemma}"
            ),
            "Still statement text.",
            id="commented-out-marker",
        ),
        pytest.param(
            "\\begin{remark}This is a proof of concept only.\\end{remark}",
            "proof of concept",
            id="plain-word-proof",
        ),
    ],
)
def test_proof_like_text_that_is_not_proof_does_not_split(
    tex: str, expected_statement_fragment: str
) -> None:
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["proof"] is None
    assert expected_statement_fragment in statements[0]["statement"]


def test_proof_word_inside_math_does_not_split_statement() -> None:
    tex = "\\begin{lemma}Let $x=\nProof.\\ y$ be fixed. Continue.\\end{lemma}"

    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["proof"] is None
    assert statements[0]["statement"] == "Let $x=\nProof.\\ y$ be fixed. Continue."


def test_trailing_begin_proof_attached() -> None:
    tex = (
        "\\begin{theorem}A theorem statement.\\end{theorem}\n"
        "% comment before proof\n"
        "\\begin{proof}Proof text.\\end{proof}\n"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    item = statements[0]
    assert item["statement"] == "A theorem statement."
    assert item["proof"] == r"\begin{proof}Proof text.\end{proof}"


def test_two_consecutive_theorems_pair_with_their_own_proofs() -> None:
    tex = (
        "\\begin{theorem}A.\\end{theorem}\n"
        "\\begin{proof}PA\\end{proof}\n"
        "\\begin{theorem}B.\\end{theorem}\n"
        "\\begin{proof}PB\\end{proof}\n"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 2
    assert statements[0]["statement"] == "A."
    assert statements[1]["statement"] == "B."
    assert "PA" in statements[0]["proof"]
    assert "PB" in statements[1]["proof"]


def test_missing_prompt_types_are_extracted() -> None:
    tex = (
        "\\begin{notation}N.\\end{notation}\n"
        "\\begin{algorithm}A.\\end{algorithm}\n"
        "\\begin{observation*}O.\\end{observation*}\n"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 3
    assert [item["type"] for item in statements] == [
        "notation",
        "algorithm",
        "observation",
    ]
    assert [item["statement"] for item in statements] == ["N.", "A.", "O."]


def test_shorthand_theorem_end_does_not_swallow_following_env() -> None:
    tex = (
        "\\begin{theorem}A theorem.\\et\n"
        "\\begin{definition}A definition.\\end{definition}\n"
        "\\begin{theorem}Another theorem.\\end{theorem}\n"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 3
    assert [item["type"] for item in statements] == [
        "theorem",
        "definition",
        "theorem",
    ]
    assert [item["statement"] for item in statements] == [
        "A theorem.",
        "A definition.",
        "Another theorem.",
    ]


@pytest.mark.parametrize(
    ("tex", "expected_type", "expected_label"),
    [
        pytest.param(
            (
                "Write $\\fixtureop_x$ instead of $\\fixtureop_{\\{x\\}}$ "
                "for $\\fixtureop\\in\\{A,B,C,D\\}$.\n"
                "\\begin{example}\\label{fixture:macro-heavy}\n"
                "For $\\FixtureOmega=\\{t_\\circ\\}$, we have "
                "$g_{\\{t_\\circ\\}}(\\alpha)=0$.\n"
                "\\end{example}"
            ),
            "example",
            "fixture:macro-heavy",
            id="macro-heavy-inline-dollars-before-example",
        ),
        pytest.param(
            (
                "$$\\begin{array}{lcl}\n"
                "a&=&b\n"
                "$$\\\\\n"
                "&=&c\n"
                "\\end{array}$$\n"
                "\\begin{prop}\\label{fixture:malformed-display}\n"
                "Let $\\alpha$ be real.\n"
                "\\end{prop}"
            ),
            "proposition",
            "fixture:malformed-display",
            id="malformed-display-math-before-proposition",
        ),
        pytest.param(
            (
                "A malformed trailing dollar $.\n"
                "\\begin{example}\\label{fixture:trailing-dollar}\n"
                "For $x=1$.\n"
                "\\end{example}"
            ),
            "example",
            "fixture:trailing-dollar",
            id="suspicious-multiline-dollar-before-statement",
        ),
        pytest.param(
            (
                "\\begin{proposition}\\label{fixture:multiline-close}\n"
                "A malformed math span starts here $U_\\Omega\\).\n"
                "\\end{proposition}\n"
                "The next dollar closes it $ and normal text follows."
            ),
            "proposition",
            "fixture:multiline-close",
            id="suspicious-multiline-dollar-inside-statement",
        ),
    ],
)
def test_malformed_or_dense_math_does_not_mask_statement_boundaries(
    tex: str, expected_type: str, expected_label: str
) -> None:
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["type"] == expected_type
    assert statements[0]["label"] == expected_label


def test_theorem_inside_comment_is_still_ignored() -> None:
    tex = (
        "\\begin{comment}\n"
        "\\begin{theorem}\\label{old}\n"
        "Old inactive result.\n"
        "\\end{theorem}\n"
        "\\end{comment}\n"
        "\\begin{theorem}\\label{live}\n"
        "Live result.\n"
        "\\end{theorem}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["label"] == "live"


def test_escaped_display_optional_linebreak_does_not_mask_statement() -> None:
    tex = (
        "\\begin{equation}\n"
        "a=b\\\\[0.4em]\n"
        "c=d\n"
        "\\end{equation}\n"
        "\\begin{theorem}Real theorem.\\end{theorem}"
    )
    math_spans = collect_latex_math_spans(tex)

    assert len(math_spans) == 1
    assert (
        tex[math_spans[0][0] : math_spans[0][1]].strip()
        == tex.split("\n\\begin{theorem}")[0]
    )
    statements = parse_statements(tex, Path("paper.tex"))
    assert len(statements) == 1
    assert statements[0]["statement"] == "Real theorem."


def test_definition_linebreak_optional_arg_does_not_mask_statement() -> None:
    tex = (
        "\\newenvironment{problem}"
        "{\\begin{tabular}{l}Title\\\\[2\\fboxsep]\\BODY}"
        "{\\end{tabular}}\n"
        "\\begin{theorem}Real theorem.\\end{theorem}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["statement"] == "Real theorem."


def test_verbatim_dollar_does_not_inflate_trailing_proof() -> None:
    tex = (
        "\\begin{theorem}A theorem.\\end{theorem}\n"
        "\\begin{proof}\n"
        "\\begin{verbatim}\n"
        "awk '{print $1}'\n"
        "\\end{verbatim}\n"
        "Done.\n"
        "\\end{proof}\n"
        "\\begin{remark}A remark.\\end{remark}"
    )
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 2
    assert statements[0]["statement"] == "A theorem."
    assert "awk" in statements[0]["proof"]
    assert "\\begin{remark}" not in statements[0]["proof"]
    assert statements[1]["statement"] == "A remark."


@pytest.mark.parametrize(
    ("tex", "expected_label"),
    [
        pytest.param(
            r"\begin{theorem}[Fixture Attribution]\label{thm:g}Text.\end{theorem}",
            "thm:g",
            id="bracket-header-not-label",
        ),
        pytest.param(
            "\\begin{lemma}\n  \\label{lem:space}\nBody.\\end{lemma}",
            "lem:space",
            id="whitespace-after-begin",
        ),
    ],
)
def test_statement_label_extraction(tex: str, expected_label: str) -> None:
    statements = parse_statements(tex, Path("paper.tex"))

    assert len(statements) == 1
    assert statements[0]["label"] == expected_label


def test_statement_emits_source_file_rel() -> None:
    tex = r"\begin{theorem}\label{thm:x}Body.\end{theorem}"
    statements = parse_statements(
        tex, Path("subdir/paper.tex"), source_file_rel="subdir/paper.tex"
    )

    assert statements[0]["source_file"] == "paper.tex"
    assert statements[0]["source_file_rel"] == "subdir/paper.tex"


@pytest.mark.parametrize(
    ("rows", "expected_duplicate_count", "expected_unique_count"),
    [
        pytest.param(
            [
                {
                    "type": "theorem",
                    "statement": "Repeated statement text.",
                    "label": None,
                    "source_file_rel": "main.tex",
                    "_statement_span": (10, 50),
                    "_statement_line_span": (2, 4),
                    "_proof_span": None,
                },
                {
                    "type": "theorem",
                    "statement": "Repeated statement text.",
                    "label": None,
                    "source_file_rel": "main.tex",
                    "_statement_span": (200, 240),
                    "_statement_line_span": (25, 27),
                    "_proof_span": None,
                },
            ],
            0,
            2,
            id="same-text-different-spans",
        ),
        pytest.param(
            [
                {
                    "type": "theorem",
                    "statement": "Repeated statement text.",
                    "label": "thm:1",
                    "source_file_rel": "main.tex",
                    "_statement_span": (10, 50),
                    "_statement_line_span": (2, 4),
                    "_proof_span": None,
                },
                {
                    "type": "theorem",
                    "statement": "Repeated statement text.",
                    "label": "thm:1",
                    "source_file_rel": "main.tex",
                    "_statement_span": (10, 50),
                    "_statement_line_span": (2, 4),
                    "_proof_span": None,
                },
            ],
            1,
            1,
            id="exact-duplicate-span",
        ),
    ],
)
def test_statement_dedupe(
    rows: list[dict], expected_duplicate_count: int, expected_unique_count: int
) -> None:
    unique, duplicate_count = _dedupe_statement_rows(rows)

    assert duplicate_count == expected_duplicate_count
    assert len(unique) == expected_unique_count


def test_line_number_lookup_matches_expected_boundaries() -> None:
    _, positions = line_positions("aa\nbb\ncc")

    assert line_number_from_pos(positions, 0) == 1
    assert line_number_from_pos(positions, 1) == 1
    assert line_number_from_pos(positions, 2) == 1
    assert line_number_from_pos(positions, 3) == 2
    assert line_number_from_pos(positions, 5) == 2
    assert line_number_from_pos(positions, 6) == 3
