import unittest
from importlib import import_module
from pathlib import Path
import tempfile
from unittest.mock import patch

from doc_processing.research_pipeline.s02_tex_extract.latex_parser import (
    reference_linking,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.equation_candidates import (
    extract_equation_candidates,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.label_index import (
    build_global_label_index,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.non_math_labels import (
    collect_non_math_label_objects,
    collect_non_math_label_scopes,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.contracts import (
    ReferenceResolutionResult,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.reference_linking import (
    link_references,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.statement_extraction import (
    parse_statements,
)
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.mentions import (
    extract_references_from_text,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.context import (
    line_number_from_pos,
    line_positions,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.discovery import (
    discover_statement_environments,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.shorthand import (
    normalize_shorthand_env_endings,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.syntax.math_spans import (
    collect_latex_math_spans,
)


_dedupe_statement_rows = import_module(
    "doc_processing.research_pipeline.s02_tex_extract.extract_statements_from_tex"
)._dedupe_statement_rows

DATA_ROOT = Path(__file__).resolve().parents[3].parent / "data"


class ExtractStatementsTests(unittest.TestCase):
    def test_statement_only_environment(self) -> None:
        tex = r"\begin{theorem}Every finite group is complete.\end{theorem}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertEqual(item["statement"], "Every finite group is complete.")
        self.assertNotIn("content", item)
        self.assertIsNone(item["proof"])

    def test_inline_begin_proof_is_split(self) -> None:
        tex = (
            r"\begin{lemma}A statement."
            r"\begin{proof}A proof body.\end{proof}"
            r"\end{lemma}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertEqual(item["statement"], "A statement.")
        self.assertEqual(item["proof"], r"\begin{proof}A proof body.\end{proof}")

    def test_inline_backslash_proof_endproof_is_split(self) -> None:
        tex = r"\begin{lemma}A statement. \proof Work follows. \endproof\end{lemma}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertEqual(item["statement"], "A statement.")
        self.assertEqual(item["proof"], r"\proof Work follows. \endproof")

    def test_inline_line_start_proof_is_split(self) -> None:
        tex = "\\begin{lemma}A statement.\nProof. Details follow.\n\\end{lemma}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertEqual(item["statement"], "A statement.")
        self.assertEqual(item["proof"], "Proof. Details follow.")

    def test_inline_proof_word_inside_math_does_not_split(self) -> None:
        tex = "\\begin{lemma}Let $x=\nProof.\\ y$ be fixed. Continue.\\end{lemma}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertIsNone(statements[0]["proof"])
        self.assertEqual(
            statements[0]["statement"],
            "Let $x=\nProof.\\ y$ be fixed. Continue.",
        )

    def test_inline_begin_proof_inside_math_does_not_split(self) -> None:
        tex = (
            "\\begin{lemma}"
            "Let $x=\\begin{proof}not proof\\end{proof}$ be fixed. Continue."
            "\\end{lemma}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertIsNone(statements[0]["proof"])
        self.assertIn(r"\begin{proof}not proof", statements[0]["statement"])

    def test_inline_proof_marker_inside_definition_does_not_split(self) -> None:
        tex = (
            "\\begin{lemma}"
            "A statement. \\newcommand{\\fakeproof}{\\begin{proof}Fake\\end{proof}}"
            " Continue."
            "\\end{lemma}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertIsNone(statements[0]["proof"])
        self.assertIn("Continue.", statements[0]["statement"])

    def test_trailing_begin_proof_attached(self) -> None:
        tex = (
            "\\begin{theorem}A theorem statement.\\end{theorem}\n"
            "% comment before proof\n"
            "\\begin{proof}Proof text.\\end{proof}\n"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertEqual(item["statement"], "A theorem statement.")
        self.assertEqual(item["proof"], r"\begin{proof}Proof text.\end{proof}")

    def test_commented_out_marker_does_not_split(self) -> None:
        tex = (
            "\\begin{lemma}\n"
            "A statement.\n"
            "% \\begin{proof}\n"
            "Still statement text.\n"
            "\\end{lemma}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertIn("Still statement text.", item["statement"])
        self.assertIsNone(item["proof"])

    def test_plain_word_proof_does_not_split(self) -> None:
        tex = "\\begin{remark}This is a proof of concept only.\\end{remark}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertIsNone(statements[0]["proof"])
        self.assertIn("proof of concept", statements[0]["statement"])

    def test_two_consecutive_theorems_pair_with_their_own_proofs(self) -> None:
        tex = (
            "\\begin{theorem}A.\\end{theorem}\n"
            "\\begin{proof}PA\\end{proof}\n"
            "\\begin{theorem}B.\\end{theorem}\n"
            "\\begin{proof}PB\\end{proof}\n"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 2)
        self.assertEqual(statements[0]["statement"], "A.")
        self.assertEqual(statements[1]["statement"], "B.")
        self.assertIn("PA", statements[0]["proof"])
        self.assertIn("PB", statements[1]["proof"])

    def test_missing_prompt_types_are_extracted(self) -> None:
        tex = (
            "\\begin{notation}N.\\end{notation}\n"
            "\\begin{algorithm}A.\\end{algorithm}\n"
            "\\begin{observation*}O.\\end{observation*}\n"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 3)
        self.assertEqual(
            [item["type"] for item in statements],
            ["notation", "algorithm", "observation"],
        )
        self.assertEqual([item["statement"] for item in statements], ["N.", "A.", "O."])

    def test_shorthand_theorem_end_does_not_swallow_following_env(self) -> None:
        tex = (
            "\\begin{theorem}A theorem.\\et\n"
            "\\begin{definition}A definition.\\end{definition}\n"
            "\\begin{theorem}Another theorem.\\end{theorem}\n"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 3)
        self.assertEqual(
            [item["type"] for item in statements], ["theorem", "definition", "theorem"]
        )
        self.assertEqual(
            [item["statement"] for item in statements],
            ["A theorem.", "A definition.", "Another theorem."],
        )

    def test_macro_definition_env_bodies_are_not_statements(self) -> None:
        tex = (
            "\\newcommand{\\bdefn}{\\begin{defn}}\n\\newcommand{\\edefn}{\\end{defn}}\n"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(statements, [])

    def test_newcommand_begin_end_alias_extracts_statement(self) -> None:
        tex = (
            "\\newcommand{\\bthm}{\\begin{theorem}}\n"
            "\\newcommand{\\ethm}{\\end{theorem}}\n"
            "\\bthm Real theorem. \\ethm"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "theorem")
        self.assertEqual(statements[0]["statement"], "Real theorem.")

    def test_def_begin_end_alias_extracts_statement(self) -> None:
        tex = (
            "\\def\\blem{\\begin{lemma}}\n"
            "\\def\\elem{\\end{lemma}}\n"
            "\\blem Real lemma. \\elem"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "lemma")
        self.assertEqual(statements[0]["statement"], "Real lemma.")

    def test_proposition_begin_end_alias_extracts_statement(self) -> None:
        tex = (
            "\\newcommand{\\bprop}{\\begin{proposition}}\n"
            "\\newcommand{\\eprop}{\\end{proposition}}\n"
            "\\bprop Real proposition. \\eprop"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "proposition")
        self.assertEqual(statements[0]["statement"], "Real proposition.")

    def test_alias_uses_in_math_and_definitions_are_not_rewritten(self) -> None:
        tex = (
            "\\newcommand{\\bthm}{\\begin{theorem}}\n"
            "\\newcommand{\\ethm}{\\end{theorem}}\n"
            "\\newcommand{\\stored}{\\bthm Fake. \\ethm}\n"
            "$\\bthm Fake in math. \\ethm$\n"
            "\\bthm Real theorem. \\ethm"
        )
        normalized = normalize_latex_structure_aliases(tex)
        self.assertIn("\\newcommand{\\stored}{\\bthm Fake. \\ethm}", normalized)
        self.assertIn("$\\bthm Fake in math. \\ethm$", normalized)
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["statement"], "Real theorem.")

    def test_alias_with_arguments_is_not_rewritten(self) -> None:
        tex = (
            "\\newcommand{\\bthm}[1]{\\begin{theorem}}\n"
            "\\newcommand{\\ethm}{\\end{theorem}}\n"
            "\\bthm{Title} Not extracted. \\ethm"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(statements, [])

    def test_newenvironment_wrapper_definition_is_not_statement(self) -> None:
        tex = (
            "\\newtheorem{theo}{Theorem}[section]\n"
            "\\newenvironment{theorem}[1][]\n"
            "{\\begin{theo}[#1]\\begin{leftbar}}\n"
            "{\\end{leftbar}\\end{theo}}\n"
            "\\begin{theorem}Real wrapped theorem.\\end{theorem}\n"
        )
        normalized = normalize_shorthand_env_endings(tex)
        env_names, env_to_type = discover_statement_environments(
            {"paper.tex": normalized}
        )
        statements = parse_statements(
            tex,
            Path("paper.tex"),
            normalized_content=normalized,
            statement_env_names=env_names,
            statement_env_to_type=env_to_type,
        )
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "theorem")
        self.assertEqual(statements[0]["statement"], "Real wrapped theorem.")

    def test_explicit_math_ep_macro_is_not_normalized_as_statement_end(self) -> None:
        tex = (
            "\\newcommand{\\ep}{\\varepsilon}\n"
            "\\begin{proposition}"
            "Let $0<\\ep<1$. Then $C(\\ep)>0$ exists."
            "\\end{proposition}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertIn("\\ep", statements[0]["statement"])
        self.assertNotIn("\\end{proposition}", statements[0]["statement"])

    def test_explicit_ep_statement_end_alias_still_extracts(self) -> None:
        tex = "\\def\\ep{\\end{proposition}}\n\\begin{proposition}A proposition.\\ep"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "proposition")
        self.assertEqual(statements[0]["statement"], "A proposition.")

    def test_shorthand_redefinition_from_statement_end_to_math_is_position_sensitive(
        self,
    ) -> None:
        tex = (
            "\\def\\ep{\\end{proposition}}\n"
            "\\begin{proposition}First.\\ep\n"
            "\\renewcommand{\\ep}{\\varepsilon}\n"
            "\\begin{proposition}Let $\\ep>0$.\\end{proposition}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 2)
        self.assertEqual(statements[0]["statement"], "First.")
        self.assertEqual(statements[1]["statement"], "Let $\\ep>0$.")

    def test_shorthand_redefinition_from_math_to_statement_end_is_position_sensitive(
        self,
    ) -> None:
        tex = (
            "\\newcommand{\\ep}{\\varepsilon}\n"
            "\\begin{proposition}Let $\\ep>0$.\\end{proposition}\n"
            "\\renewcommand{\\ep}{\\end{proposition}}\n"
            "\\begin{proposition}Second.\\ep"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 2)
        self.assertEqual(statements[0]["statement"], "Let $\\ep>0$.")
        self.assertEqual(statements[1]["statement"], "Second.")

    def test_shorthand_uses_in_math_and_definitions_are_not_rewritten(self) -> None:
        tex = (
            "\\newcommand{\\stored}{\\ep}\n\\begin{proposition}Let $\\ep>0$. Done.\\ep"
        )
        normalized = normalize_shorthand_env_endings(tex)
        self.assertIn("\\newcommand{\\stored}{\\ep}", normalized)
        self.assertIn("$\\ep>0$", normalized)
        self.assertIn("Done.\\end{proposition}", normalized)

    def test_commented_math_macro_definition_does_not_suppress_shorthand(self) -> None:
        tex = "%\\newcommand{\\ep}{\\varepsilon}\n\\begin{proposition}A.\\ep"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["statement"], "A.")

    def test_statement_match_inside_definition_does_not_block_trailing_proof(
        self,
    ) -> None:
        tex = (
            "\\begin{theorem}Real theorem.\\end{theorem}\n"
            "\\newcommand{\\fake}{\\begin{theorem}Fake.\\end{theorem}}\n"
            "\\begin{proof}Real proof.\\end{proof}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["statement"], "Real theorem.")
        self.assertEqual(
            statements[0]["proof"], "\\begin{proof}Real proof.\\end{proof}"
        )

    def test_begin_alias_inside_definition_does_not_consume_real_statement(
        self,
    ) -> None:
        tex = (
            "\\newcommand{\\bt}{\\begin{theorem}}\n"
            "\\begin{theorem}Real theorem.\\end{theorem}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["statement"], "Real theorem.")

    def test_proof_environment_inside_definition_is_not_attached(
        self,
    ) -> None:
        tex = (
            "\\begin{theorem}Real theorem.\\end{theorem}\n"
            "\\newcommand{\\fakeproof}{\\begin{proof}Fake.\\end{proof}}\n"
            "\\begin{proof}Real proof.\\end{proof}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(
            statements[0]["proof"], "\\begin{proof}Real proof.\\end{proof}"
        )

    def test_proof_markers_inside_math_are_ignored_for_trailing_proofs(self) -> None:
        tex = (
            "\\begin{theorem}Real theorem.\\end{theorem}\n"
            "$\\begin{proof}Fake.\\end{proof}$\n"
            "\\begin{proof}Real proof.\\end{proof}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(
            statements[0]["proof"], "\\begin{proof}Real proof.\\end{proof}"
        )

    def test_statement_end_marker_inside_math_does_not_truncate_statement(
        self,
    ) -> None:
        tex = (
            "\\begin{theorem}"
            "Let $x=\\end{theorem}$ be a displayed token. Continue."
            "\\end{theorem}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(
            statements[0]["statement"],
            "Let $x=\\end{theorem}$ be a displayed token. Continue.",
        )

    def test_statement_environment_inside_math_is_ignored(self) -> None:
        tex = (
            "$\\begin{theorem}Fake.\\end{theorem}$\n"
            "\\begin{theorem}Real theorem.\\end{theorem}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["statement"], "Real theorem.")

    def test_macro_heavy_inline_dollars_before_example(self) -> None:
        tex = (
            "Write $\\fixtureop_x$ instead of $\\fixtureop_{\\{x\\}}$ "
            "for $\\fixtureop\\in\\{A,B,C,D\\}$.\n"
            "\\begin{example}\\label{fixture:macro-heavy}\n"
            "For $\\FixtureOmega=\\{t_\\circ\\}$, we have "
            "$g_{\\{t_\\circ\\}}(\\alpha)=0$.\n"
            "\\end{example}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "example")
        self.assertEqual(statements[0]["label"], "fixture:macro-heavy")

    def test_malformed_display_math_before_proposition(self) -> None:
        tex = (
            "$$\\begin{array}{lcl}\n"
            "a&=&b\n"
            "$$\\\\\n"
            "&=&c\n"
            "\\end{array}$$\n"
            "\\begin{prop}\\label{fixture:malformed-display}\n"
            "Let $\\alpha$ be real.\n"
            "\\end{prop}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "proposition")
        self.assertEqual(statements[0]["label"], "fixture:malformed-display")

    def test_theorem_inside_comment_is_still_ignored(self) -> None:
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
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["label"], "live")

    def test_argument_macro_definition_bodies_are_not_statements(self) -> None:
        tex = (
            "\\newcommand{\\bex}[1]{\\begin{example}\\label{#1}}\n"
            "\\newcommand{\\eex}{\\end{example}}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(statements, [])

    def test_suspicious_multiline_dollar_does_not_mask_statement_start(
        self,
    ) -> None:
        tex = (
            "A malformed trailing dollar $.\n"
            "\\begin{example}\\label{fixture:macro-heavy}\n"
            "For $x=1$.\n"
            "\\end{example}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "example")
        self.assertEqual(statements[0]["label"], "fixture:macro-heavy")

    def test_suspicious_multiline_dollar_does_not_mask_statement_end(
        self,
    ) -> None:
        tex = (
            "\\begin{proposition}\\label{fixture:multiline-close}\n"
            "A malformed math span starts here $U_\\Omega\\).\n"
            "\\end{proposition}\n"
            "The next dollar closes it $ and normal text follows."
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "proposition")
        self.assertEqual(statements[0]["label"], "fixture:multiline-close")

    def test_escaped_display_optional_linebreak_does_not_mask_statement(
        self,
    ) -> None:
        tex = (
            "\\begin{equation}\n"
            "a=b\\\\[0.4em]\n"
            "c=d\n"
            "\\end{equation}\n"
            "\\begin{theorem}Real theorem.\\end{theorem}"
        )
        math_spans = collect_latex_math_spans(tex)
        self.assertEqual(len(math_spans), 1)
        self.assertEqual(
            tex[math_spans[0][0] : math_spans[0][1]].strip(),
            tex.split("\n\\begin{theorem}")[0],
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["statement"], "Real theorem.")

    def test_definition_linebreak_optional_arg_does_not_mask_statement(
        self,
    ) -> None:
        tex = (
            "\\newenvironment{problem}"
            "{\\begin{tabular}{l}Title\\\\[2\\fboxsep]\\BODY}"
            "{\\end{tabular}}\n"
            "\\begin{theorem}Real theorem.\\end{theorem}"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["statement"], "Real theorem.")

    def test_verbatim_dollar_does_not_inflate_trailing_proof(self) -> None:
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
        self.assertEqual(len(statements), 2)
        self.assertEqual(statements[0]["statement"], "A theorem.")
        self.assertIn("awk", statements[0]["proof"])
        self.assertNotIn("\\begin{remark}", statements[0]["proof"])
        self.assertEqual(statements[1]["statement"], "A remark.")

    def test_corollary_macro_definition_body_is_not_statement(self) -> None:
        tex = "\\newcommand{\\bcor}{\\begin{Corollary}}\n"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(statements, [])

    def test_bracket_header_not_used_as_label(self) -> None:
        tex = r"\begin{theorem}[Fixture Attribution]\label{thm:g}Text.\end{theorem}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["label"], "thm:g")

    def test_label_with_whitespace_after_begin_is_captured(self) -> None:
        tex = "\\begin{lemma}\n  \\label{lem:space}\nBody.\\end{lemma}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["label"], "lem:space")

    def test_custom_newtheorem_env_is_parsed(self) -> None:
        tex = "\\newtheorem{teor}{Theorem}\\begin{teor}\\label{t:1}Body.\\end{teor}"
        env_names, env_to_type = discover_statement_environments({"paper.tex": tex})
        statements = parse_statements(
            tex,
            Path("paper.tex"),
            statement_env_names=env_names,
            statement_env_to_type=env_to_type,
        )
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "theorem")
        self.assertEqual(statements[0]["label"], "t:1")

    def test_custom_declaretheorem_env_is_parsed(self) -> None:
        tex = "\\declaretheorem[name={Theorem}]{teor}\\begin{teor}\\label{t:1}Body.\\end{teor}"
        env_names, env_to_type = discover_statement_environments({"paper.tex": tex})
        statements = parse_statements(
            tex,
            Path("paper.tex"),
            statement_env_names=env_names,
            statement_env_to_type=env_to_type,
        )
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "theorem")
        self.assertEqual(statements[0]["label"], "t:1")

    def test_custom_spnewtheorem_env_is_parsed(self) -> None:
        tex = "\\spnewtheorem{teor}{Theorem}{\\bfseries}{\\itshape}\\begin{teor}\\label{t:1}Body.\\end{teor}"
        env_names, env_to_type = discover_statement_environments({"paper.tex": tex})
        statements = parse_statements(
            tex,
            Path("paper.tex"),
            statement_env_names=env_names,
            statement_env_to_type=env_to_type,
        )
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "theorem")
        self.assertEqual(statements[0]["label"], "t:1")

    def test_custom_newmdtheoremenv_env_is_parsed(self) -> None:
        tex = (
            "\\newmdtheoremenv{teor}{Theorem}\\begin{teor}\\label{t:1}Body.\\end{teor}"
        )
        env_names, env_to_type = discover_statement_environments({"paper.tex": tex})
        statements = parse_statements(
            tex,
            Path("paper.tex"),
            statement_env_names=env_names,
            statement_env_to_type=env_to_type,
        )
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "theorem")
        self.assertEqual(statements[0]["label"], "t:1")

    def test_statement_emits_source_file_rel(self) -> None:
        tex = r"\begin{theorem}\label{thm:x}Body.\end{theorem}"
        statements = parse_statements(
            tex, Path("subdir/paper.tex"), source_file_rel="subdir/paper.tex"
        )
        self.assertEqual(statements[0]["source_file"], "paper.tex")
        self.assertEqual(statements[0]["source_file_rel"], "subdir/paper.tex")

    def test_statement_dedupe_keeps_same_text_with_different_spans(self) -> None:
        rows = [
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
        ]
        unique, duplicate_count = _dedupe_statement_rows(rows)
        self.assertEqual(duplicate_count, 0)
        self.assertEqual(len(unique), 2)

    def test_statement_dedupe_removes_exact_duplicate_spans(self) -> None:
        rows = [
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
        ]
        unique, duplicate_count = _dedupe_statement_rows(rows)
        self.assertEqual(duplicate_count, 1)
        self.assertEqual(len(unique), 1)

    def test_line_number_lookup_matches_expected_boundaries(self) -> None:
        _, positions = line_positions("aa\nbb\ncc")
        self.assertEqual(line_number_from_pos(positions, 0), 1)
        self.assertEqual(line_number_from_pos(positions, 1), 1)
        self.assertEqual(line_number_from_pos(positions, 2), 1)
        self.assertEqual(line_number_from_pos(positions, 3), 2)
        self.assertEqual(line_number_from_pos(positions, 5), 2)
        self.assertEqual(line_number_from_pos(positions, 6), 3)

    def _parse_fixture_statements(self, bucket: str, paper_id: str) -> list[dict]:
        source_dir = DATA_ROOT / bucket / paper_id / f"{paper_id}_source"
        if not source_dir.exists():
            self.skipTest(f"fixture source directory not available: {source_dir}")

        tex_files = sorted(source_dir.rglob("*.tex"))
        raw_tex_contents: dict[Path, str] = {}
        tex_contents_by_rel_path: dict[str, str] = {}
        for tex_file in tex_files:
            raw_content = tex_file.read_text(encoding="utf-8", errors="replace")
            source_file_rel = tex_file.relative_to(source_dir).as_posix()
            raw_tex_contents[tex_file] = raw_content
            tex_contents_by_rel_path[source_file_rel] = raw_content

        statement_env_names, statement_env_to_type = discover_statement_environments(
            tex_contents_by_rel_path
        )

        statements: list[dict] = []
        for tex_file in tex_files:
            source_file_rel = tex_file.relative_to(source_dir).as_posix()
            raw_content = raw_tex_contents[tex_file]
            normalized_content = normalize_latex_structure_aliases(
                raw_content,
                statement_env_names,
            )
            statements.extend(
                parse_statements(
                    raw_content,
                    tex_file,
                    normalized_content=normalized_content,
                    source_file_rel=source_file_rel,
                    statement_env_names=statement_env_names,
                    statement_env_to_type=statement_env_to_type,
                )
            )

        if len(tex_files) > 1:
            statements, _ = _dedupe_statement_rows(statements)
        return statements

    def test_fixture_2109_04199_recovers_three_real_statements(self) -> None:
        statements = self._parse_fixture_statements("701-800", "2012.40051")
        self.assertEqual(len(statements), 3)
        self.assertEqual([item["line_number"] for item in statements], [158, 185, 217])
        self.assertEqual(
            [item["type"] for item in statements],
            ["theorem", "corollary", "lemma"],
        )

    def test_fixture_2111_02673_recovers_six_real_statements(self) -> None:
        statements = self._parse_fixture_statements("701-800", "2012.40052")
        self.assertGreaterEqual(len(statements), 6)
        self.assertTrue(
            {506, 540, 546, 576, 624, 681}.issubset(
                {item["line_number"] for item in statements}
            )
        )

    def test_fixture_2507_20386_recovers_algorithm(self) -> None:
        statements = self._parse_fixture_statements("1-100", "2012.40085")
        self.assertEqual(len(statements), 1)
        self.assertEqual(statements[0]["type"], "algorithm")
        self.assertEqual(statements[0]["line_number"], 434)

    def test_fixture_2202_08640_recovers_early_environments(self) -> None:
        statements = self._parse_fixture_statements("801-900", "2012.40057")
        self.assertEqual(len(statements), 48)
        self.assertLess(min(item["line_number"] for item in statements), 1000)

    def test_fixture_2404_12453_keeps_macro_definitions_blocked(self) -> None:
        statements = self._parse_fixture_statements("201-300", "2012.40080")
        self.assertEqual(statements, [])

    def test_fixture_1410_7115_does_not_swallow_later_statements_in_proof(
        self,
    ) -> None:
        statements = self._parse_fixture_statements("601-700", "2012.40003")
        self.assertGreaterEqual(len(statements), 20)
        self.assertEqual(statements[0]["line_number"], 101)
        self.assertLess(len(statements[0]["proof"] or ""), 1000)
        self.assertNotIn("\\begin{Rmk}", statements[0]["proof"] or "")
        self.assertIn(131, {item["line_number"] for item in statements})


class ReferenceLinkingTests(unittest.TestCase):
    def _blocked_spans(self, statements: list[dict]) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for stmt in statements:
            span = stmt.get("_statement_span")
            if isinstance(span, tuple):
                spans.append((int(span[0]), int(span[1])))
            proof_span = stmt.get("_proof_span")
            if isinstance(proof_span, tuple):
                spans.append((int(proof_span[0]), int(proof_span[1])))
        return spans

    def _link(
        self,
        tex: str,
        *,
        aux_compile_available: bool = True,
        aux_label_to_number: dict[str, str] | None = None,
        aux_bib_key_to_marker: dict[str, str] | None = None,
        bibliography_registry: dict[str, dict[str, str]] | None = None,
        reference_policy: ReferencePolicy | None = None,
        non_math_label_scopes: dict[str, str] | None = None,
        non_math_label_objects: dict[str, list[dict]] | None = None,
    ) -> tuple[list[dict], list[dict]]:
        path = Path("paper.tex")
        normalized = normalize_latex_structure_aliases(tex)
        statements = parse_statements(tex, path, normalized_content=normalized)
        for idx, stmt in enumerate(statements):
            stmt["index"] = idx
        effective_aux_label_to_number = aux_label_to_number or {}
        equation_candidates = extract_equation_candidates(
            normalized,
            source_file=path.name,
            source_file_rel=path.name,
            blocked_spans=self._blocked_spans(statements),
            aux_label_to_number=effective_aux_label_to_number,
        )
        global_label_index = build_global_label_index({path.name: normalized})
        ref_objects = link_references(
            statements,
            equation_candidates=equation_candidates,
            bibliography_registry=bibliography_registry
            or {
                "smith24": {
                    "bib_key": "smith24",
                    "citation_marker": "12",
                    "entry_text": "Smith, 2024.",
                    "source_file": "paper.tex",
                }
            },
            non_math_label_scopes=non_math_label_scopes or {},
            non_math_label_objects=non_math_label_objects or {},
            aux_label_to_number=effective_aux_label_to_number,
            aux_bib_key_to_marker=aux_bib_key_to_marker or {"smith24": "12"},
            aux_compile_available=aux_compile_available,
            reference_policy=reference_policy or ReferencePolicy(),
            global_label_index=global_label_index,
        )
        return statements, ref_objects

    def test_link_references_calls_resolver_without_source_statement_index(
        self,
    ) -> None:
        calls = []

        def fake_resolve_reference_mention(mention, targets, *, policy=None):
            calls.append((mention, targets, policy))
            return ReferenceResolutionResult(
                mention=mention,
                status="unlinked",
                reason="not_found",
                candidate_count=0,
            )

        statements = [
            {
                "index": 3,
                "type": "remark",
                "statement": r"See \ref{missing}.",
                "proof": None,
            }
        ]

        with patch.object(
            reference_linking,
            "resolve_reference_mention",
            fake_resolve_reference_mention,
        ):
            ref_objects = reference_linking.link_references(
                statements,
                equation_candidates=[],
                bibliography_registry={},
                non_math_label_scopes={},
                non_math_label_objects={},
                aux_label_to_number={},
                aux_bib_key_to_marker={},
                aux_compile_available=True,
                reference_policy=ReferencePolicy(),
                global_label_index={},
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(ref_objects, [])
        self.assertEqual(
            statements[0]["references"][0]["resolution_status"],
            "unlinked",
        )

    def test_link_references_rejects_malformed_internal_reference_payload(
        self,
    ) -> None:
        statements = [
            {
                "index": 3,
                "type": "remark",
                "statement": r"See \ref{missing}.",
                "proof": None,
            }
        ]

        with patch.object(
            reference_linking,
            "extract_references_from_text",
            return_value=[{"kind": "absolute"}],
        ):
            with self.assertRaisesRegex(
                ValueError,
                "internal reference payload for statement index 3 "
                "is missing parseable raw text",
            ):
                reference_linking.link_references(
                    statements,
                    equation_candidates=[],
                    bibliography_registry={},
                    non_math_label_scopes={},
                    non_math_label_objects={},
                    aux_label_to_number={},
                    aux_bib_key_to_marker={},
                    aux_compile_available=True,
                    reference_policy=ReferencePolicy(),
                    global_label_index={},
                )

    def test_equation_number_in_statement_prefers_statement_link(self) -> None:
        tex = (
            "\\begin{theorem}\\label{thm:one}Assume:\n"
            "\\begin{equation}\\tag{7.1}x=y\\end{equation}\n"
            "\\end{theorem}\n"
            "\\begin{remark}By (7.1), done.\\end{remark}\n"
        )
        statements, ref_objects = self._link(tex)
        remark_refs = statements[1]["references"]
        self.assertEqual(len(remark_refs), 1)
        self.assertEqual(remark_refs[0]["target_collection"], "statements")
        self.assertEqual(remark_refs[0]["target_index"], 0)
        self.assertFalse(remark_refs[0]["orphaned"])
        self.assertEqual(ref_objects, [])

    def test_standalone_equation_creates_ref_object_with_clipped_context(self) -> None:
        tex = (
            "\\begin{theorem}\\label{thm:one}A.\\end{theorem}\n"
            "\\begin{equation}\\label{eq:out}\\tag{2.4} x=y\\end{equation}\n"
            "\\begin{remark}By \\\\eqref{eq:out}.\\end{remark}\n"
        )
        statements, ref_objects = self._link(tex)
        remark_refs = statements[1]["references"]
        self.assertEqual(remark_refs[0]["target_collection"], "ref_objects")
        self.assertEqual(remark_refs[0]["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "equation")
        self.assertEqual(ref_objects[0]["display_number"], "2.4")
        self.assertEqual(ref_objects[0]["line_context"]["prev"], "")

    def test_equation_environment_inside_definition_is_not_registered(self) -> None:
        tex = (
            "\\newcommand{\\fakeeq}{\\begin{equation}\\tag{9.9}x=y\\end{equation}}\n"
            "\\begin{equation}\\tag{1.1}a=b\\end{equation}\n"
        )
        path = Path("paper.tex")
        normalized = normalize_latex_structure_aliases(tex)
        candidates = extract_equation_candidates(
            normalized,
            source_file=path.name,
            source_file_rel=path.name,
            blocked_spans=[],
            aux_label_to_number={},
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["display_numbers"], ["1.1"])

    def test_equation_aliases_create_equation_candidates(self) -> None:
        tex = (
            "\\newcommand{\\be}{\\begin{equation}}\n"
            "\\newcommand{\\ee}{\\end{equation}}\n"
            "\\be\\label{eq:alias}\\tag{3.2}x=y\\ee\n"
        )
        path = Path("paper.tex")
        normalized = normalize_latex_structure_aliases(tex)
        candidates = extract_equation_candidates(
            normalized,
            source_file=path.name,
            source_file_rel=path.name,
            blocked_spans=[],
            aux_label_to_number={},
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["latex_labels"], ["eq:alias"])
        self.assertEqual(candidates[0]["display_numbers"], ["3.2"])

    def test_equation_aliases_inside_definitions_are_not_registered(self) -> None:
        tex = (
            "\\newcommand{\\be}{\\begin{equation}}\n"
            "\\newcommand{\\ee}{\\end{equation}}\n"
            "\\newcommand{\\fakeeq}{\\be\\tag{9.9}x=y\\ee}\n"
            "\\be\\tag{1.1}a=b\\ee\n"
        )
        path = Path("paper.tex")
        normalized = normalize_latex_structure_aliases(tex)
        candidates = extract_equation_candidates(
            normalized,
            source_file=path.name,
            source_file_rel=path.name,
            blocked_spans=[],
            aux_label_to_number={},
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["display_numbers"], ["1.1"])

    def test_eqref_to_equation_inside_statement_links_to_statement(self) -> None:
        tex = (
            "\\begin{theorem}\\label{thm:one}Statement "
            "\\begin{equation}\\label{eq:in_stmt}x=y\\end{equation}"
            "\\end{theorem}\n"
            "\\begin{remark}By \\\\eqref{eq:in_stmt}.\\end{remark}\n"
        )
        statements, ref_objects = self._link(tex)
        ref = statements[1]["references"][0]
        self.assertEqual(ref["target_collection"], "statements")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects, [])

    def test_alignat_equation_reference_is_discoverable(self) -> None:
        tex = (
            "\\begin{alignat}{2}\\label{eq:alignat}x&=y\\end{alignat}\n"
            "\\begin{remark}See \\\\eqref{eq:alignat}.\\end{remark}\n"
        )
        statements, ref_objects = self._link(tex)
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "equation")
        self.assertEqual(ref_objects[0]["latex_label"], "eq:alignat")

    def test_ambiguous_equation_reference_is_orphaned(self) -> None:
        tex = (
            "\\begin{equation}\\tag{2.4}x=y\\end{equation}\n"
            "\\begin{equation}\\tag{2.4}y=z\\end{equation}\n"
            "\\begin{remark}As in (2.4).\\end{remark}\n"
        )
        statements, _ = self._link(tex)
        ref = statements[0]["references"][0]
        self.assertTrue(ref["orphaned"])
        self.assertEqual(ref["orphan_reason"], "ambiguous")
        self.assertEqual(ref["candidate_count"], 2)
        self.assertIsNone(ref["target_collection"])
        self.assertIsNone(ref["target_index"])

    def test_citation_semantic_links_to_bibliography_ref_object(self) -> None:
        tex = "\\begin{remark}By \\\\cite{smith24}.\\end{remark}\n"
        statements, ref_objects = self._link(tex)
        ref = statements[0]["references"][0]
        self.assertEqual(ref["kind"], "semantic")
        self.assertNotIn("citation_items", ref)
        self.assertNotIn("_citation_item", ref)
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "bibliography")
        self.assertEqual(ref_objects[0]["bib_key"], "smith24")

    def test_citation_locator_links_without_duplicate_absolute_orphan(self) -> None:
        tex = "\\begin{remark}By Theorem 2.1 [smith24].\\end{remark}\n"
        statements, ref_objects = self._link(tex)
        refs = statements[0]["references"]
        self.assertEqual(len(refs), 1)
        ref = refs[0]
        self.assertEqual(ref["kind"], "semantic")
        self.assertEqual(ref["citation_statement_type"], "theorem")
        self.assertEqual(ref["citation_statement_number"], "2.1")
        self.assertEqual(ref["citation_locator"], "2.1")
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertFalse(ref["orphaned"])
        self.assertNotIn("citation_items", ref)
        self.assertNotIn("_citation_item", ref)
        self.assertEqual(ref_objects[0]["object_type"], "bibliography")
        self.assertEqual(ref_objects[0]["bib_key"], "smith24")

    def test_alphabetic_citation_locator_links_without_duplicate_absolute_orphan(
        self,
    ) -> None:
        tex = "\\begin{remark}By [Smith, Theorem 2.1].\\end{remark}\n"
        statements, ref_objects = self._link(
            tex,
            bibliography_registry={
                "Smith": {
                    "bib_key": "Smith",
                    "citation_marker": "S",
                    "entry_text": "Smith.",
                    "source_file": "paper.tex",
                }
            },
            aux_bib_key_to_marker={},
        )
        refs = statements[0]["references"]
        self.assertEqual(len(refs), 1)
        ref = refs[0]
        self.assertEqual(ref["kind"], "semantic")
        self.assertEqual(ref["citation_statement_type"], "theorem")
        self.assertEqual(ref["citation_statement_number"], "2.1")
        self.assertEqual(ref["citation_locator"], "2.1")
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertFalse(ref["orphaned"])
        self.assertNotIn("citation_items", ref)
        self.assertNotIn("_citation_item", ref)
        self.assertEqual(ref_objects[0]["object_type"], "bibliography")
        self.assertEqual(ref_objects[0]["bib_key"], "Smith")

    def test_multi_key_citation_locator_links_all_bibliography_keys(self) -> None:
        tex = "\\begin{remark}By [AB16, CD17, Theorem 2.1].\\end{remark}\n"
        statements, ref_objects = self._link(
            tex,
            bibliography_registry={
                "AB16": {
                    "bib_key": "AB16",
                    "citation_marker": "1",
                    "entry_text": "AB.",
                    "source_file": "paper.tex",
                },
                "CD17": {
                    "bib_key": "CD17",
                    "citation_marker": "2",
                    "entry_text": "CD.",
                    "source_file": "paper.tex",
                },
            },
            aux_bib_key_to_marker={},
        )
        refs = statements[0]["references"]
        self.assertEqual(len(refs), 2)
        self.assertEqual([ref["kind"] for ref in refs], ["semantic", "semantic"])
        self.assertEqual(
            [ref["citation_statement_number"] for ref in refs],
            ["2.1", "2.1"],
        )
        self.assertEqual(
            [ref["target_collection"] for ref in refs],
            ["ref_objects", "ref_objects"],
        )
        self.assertEqual([ref["target_index"] for ref in refs], [0, 1])
        self.assertFalse(any(ref["orphaned"] for ref in refs))
        self.assertTrue(all("citation_items" not in ref for ref in refs))
        self.assertTrue(all("_citation_item" not in ref for ref in refs))
        self.assertEqual(
            [ref_object["bib_key"] for ref_object in ref_objects],
            ["AB16", "CD17"],
        )

    def test_alphabetic_multi_key_citation_locator_links_all_bibliography_keys(
        self,
    ) -> None:
        tex = "\\begin{remark}By [Smith, Jones, Theorem 2.1].\\end{remark}\n"
        statements, ref_objects = self._link(
            tex,
            bibliography_registry={
                "Smith": {
                    "bib_key": "Smith",
                    "citation_marker": "S",
                    "entry_text": "Smith.",
                    "source_file": "paper.tex",
                },
                "Jones": {
                    "bib_key": "Jones",
                    "citation_marker": "J",
                    "entry_text": "Jones.",
                    "source_file": "paper.tex",
                },
            },
            aux_bib_key_to_marker={},
        )
        refs = statements[0]["references"]
        self.assertEqual(len(refs), 2)
        self.assertEqual([ref["kind"] for ref in refs], ["semantic", "semantic"])
        self.assertEqual(
            [ref["citation_statement_number"] for ref in refs],
            ["2.1", "2.1"],
        )
        self.assertEqual(
            [ref["target_collection"] for ref in refs],
            ["ref_objects", "ref_objects"],
        )
        self.assertEqual([ref["target_index"] for ref in refs], [0, 1])
        self.assertFalse(any(ref["orphaned"] for ref in refs))
        self.assertTrue(all("citation_items" not in ref for ref in refs))
        self.assertTrue(all("_citation_item" not in ref for ref in refs))
        self.assertEqual(
            [ref_object["bib_key"] for ref_object in ref_objects],
            ["Smith", "Jones"],
        )

    def test_citation_semantic_case_insensitive_lookup_links(self) -> None:
        tex = "\\begin{remark}By \\\\cite{Smith24}.\\end{remark}\n"
        statements, ref_objects = self._link(tex)
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["bib_key"], "smith24")

    def test_citation_semantic_links_using_biblatex_bbl_entry_registry(self) -> None:
        tex = "\\begin{remark}By \\\\cite{stacks-project}.\\end{remark}\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "main.bbl").write_text(
                r"\\entry{fixture-biblatex-entry}{misc}{}{}", encoding="utf-8"
            )
            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": ""},
                aux_bib_key_to_marker={},
            )
        statements, ref_objects = self._link(
            tex, bibliography_registry=registry, aux_bib_key_to_marker={}
        )
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "bibliography")
        self.assertEqual(ref_objects[0]["bib_key"], "fixture-biblatex-entry")
        self.assertEqual(ref_objects[0]["provenance"], "source_registry")

    def test_citation_semantic_links_to_aux_bibliography_object_when_registry_missing(
        self,
    ) -> None:
        tex = "\\begin{remark}By \\\\cite{stacks-project}.\\end{remark}\n"
        statements, ref_objects = self._link(
            tex,
            bibliography_registry={},
            aux_bib_key_to_marker={"fixture-biblatex-entry": "77"},
        )
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "bibliography")
        self.assertEqual(ref_objects[0]["bib_key"], "fixture-biblatex-entry")
        self.assertEqual(ref_objects[0]["source_file"], "_aux")
        self.assertEqual(ref_objects[0]["source_file_rel"], "_aux")
        self.assertEqual(ref_objects[0]["provenance"], "aux_bibcite")

    def test_eqref_command_links_to_aux_equation_object_when_missing_in_source(
        self,
    ) -> None:
        tex = "\\begin{remark}By \\\\eqref{eq:aux}.\\end{remark}\n"
        statements, ref_objects = self._link(
            tex, aux_label_to_number={"eq:aux": "3.14"}
        )
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "equation")
        self.assertEqual(ref_objects[0]["latex_label"], "eq:aux")
        self.assertEqual(ref_objects[0]["display_number"], "3.14")
        self.assertEqual(ref_objects[0]["source_file"], "_aux")
        self.assertEqual(ref_objects[0]["source_file_rel"], "_aux")
        self.assertEqual(ref_objects[0]["provenance"], "aux_label")

    def test_ref_command_does_not_link_to_aux_equation_object(self) -> None:
        tex = "\\begin{remark}By \\\\ref{eq:aux}.\\end{remark}\n"
        statements, _ = self._link(tex, aux_label_to_number={"eq:aux": "3.14"})
        ref = statements[0]["references"][0]
        self.assertIsNone(ref["target_collection"])
        self.assertIsNone(ref["target_index"])
        self.assertEqual(ref["resolution_status"], "unlinked")
        self.assertEqual(ref["orphan_reason"], "not_found")

    def test_unresolved_label_marks_compile_unavailable_when_aux_missing(self) -> None:
        tex = "\\begin{remark}By \\\\ref{missing-label}.\\end{remark}\n"
        statements, _ = self._link(tex, aux_compile_available=False)
        ref = statements[0]["references"][0]
        self.assertTrue(ref["orphaned"])
        self.assertEqual(ref["orphan_reason"], "compile_unavailable")
        self.assertEqual(ref["candidate_count"], 0)
        self.assertEqual(ref["resolution_status"], "unlinked")
        self.assertEqual(ref["ref_scope"], "math")

    def test_gold_profile_disables_generic_bracket_citations(self) -> None:
        text = "Intervals like [a,b], [0,T], [-1,0], [T] should not become citations."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        semantic = [ref for ref in refs if ref["kind"] == "semantic"]
        self.assertEqual(semantic, [])

    def test_legacy_profile_keeps_generic_bracket_citations(self) -> None:
        text = "See [12] and [smith24]."
        refs = extract_references_from_text(
            text,
            reference_policy=ReferencePolicy(
                profile="legacy",
                enable_bracket_citations=True,
                textual_absolute_mode="legacy",
            ),
        )
        semantic_raw = sorted(ref["raw"] for ref in refs if ref["kind"] == "semantic")
        self.assertEqual(semantic_raw, ["[12]", "[smith24]"])

    def test_cite_command_still_parsed_in_gold_profile(self) -> None:
        text = r"By \cite{smith24}."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        semantic_refs = [ref for ref in refs if ref["kind"] == "semantic"]
        self.assertEqual(
            semantic_refs,
            [
                {
                    "raw": r"\cite{smith24}",
                    "kind": "semantic",
                    "citation": "[smith24]",
                    "target": None,
                    "_citation_item": "smith24",
                }
            ],
        )

    def test_guarded_textual_mode_masks_cite_optional_argument(self) -> None:
        text = r"\cite[Theorem 3.1]{foo} and Theorem 4.2."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]
        self.assertIn("Theorem 4.2", absolute_raw)
        self.assertNotIn("Theorem 3.1", absolute_raw)

    def test_guarded_textual_mode_rejects_low_confidence_label(self) -> None:
        text = "By Theorem 1], we conclude."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]
        self.assertEqual(absolute_raw, [])

    def test_guarded_textual_mode_does_not_truncate_hyphenated_ref_args(self) -> None:
        text = r"See \ref{defn:3-parameter-labelings}."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]
        self.assertEqual(absolute_raw, [r"\ref{defn:3-parameter-labelings}"])

    def test_guarded_textual_mode_accepts_integer_label(self) -> None:
        text = "By Theorem 12 we conclude."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]
        self.assertIn("Theorem 12", absolute_raw)

    def test_guarded_textual_mode_keeps_grouped_assumption_range_raw(self) -> None:
        text = "Under Assumptions 1-3 we conclude."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]
        self.assertIn("Assumptions 1-3", absolute_raw)
        self.assertNotIn("Assumptions 1", absolute_raw)

    def test_guarded_textual_mode_keeps_grouped_decimal_range_raw(self) -> None:
        text = "Assumptions 1.1-1.4 and Theorems 2.1 and 2.2 are in force."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]
        self.assertIn("Assumptions 1.1-1.4", absolute_raw)
        self.assertIn("Theorems 2.1 and 2.2", absolute_raw)
        self.assertNotIn("Assumptions 1.1", absolute_raw)

    def test_guarded_textual_mode_extracts_algorithm_surface_reference(self) -> None:
        text = "By Algorithm 1 we conclude."
        refs = extract_references_from_text(
            text, reference_policy=ReferencePolicy(profile="gold")
        )
        absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]
        self.assertIn("Algorithm 1", absolute_raw)

    def test_equation_surface_extractor_supports_system_and_appendix_labels(
        self,
    ) -> None:
        refs = extract_references_from_text(
            "System (2.1) follows from (A.1) and (B.6).",
            reference_policy=ReferencePolicy(profile="gold"),
        )
        equation_refs = [ref for ref in refs if ref.get("_equation_labels")]
        self.assertEqual(len(equation_refs), 2)
        self.assertEqual(equation_refs[0]["raw"], "System (2.1)")
        self.assertEqual(equation_refs[0]["_equation_labels"], ["2.1"])
        self.assertEqual(equation_refs[1]["_equation_labels"], ["A.1", "B.6"])

    def test_textual_reference_falls_back_to_typed_label_suffix(self) -> None:
        tex = (
            "\\begin{theorem}\\label{thm:1}Main theorem.\\end{theorem}\n"
            "\\begin{remark}By Theorem 1 we conclude.\\end{remark}\n"
        )
        statements, _ = self._link(tex)
        ref = statements[1]["references"][0]
        self.assertEqual(ref["target_collection"], "statements")
        self.assertEqual(ref["target_index"], 0)

    def test_typed_label_suffix_ambiguity_remains_unlinked(self) -> None:
        tex = (
            "\\begin{theorem}\\label{thm:1}A.\\end{theorem}\n"
            "\\begin{theorem}\\label{thm-1}B.\\end{theorem}\n"
            "\\begin{remark}By Theorem 1 we conclude.\\end{remark}\n"
        )
        statements, _ = self._link(tex)
        ref = statements[2]["references"][0]
        self.assertEqual(ref["resolution_status"], "unlinked")
        self.assertEqual(ref["orphan_reason"], "ambiguous")
        self.assertEqual(ref["candidate_count"], 2)

    def test_global_label_index_fallback_links_command_ref(self) -> None:
        tex = (
            "\\begin{mystery}\\label{m:1}Hidden label.\\end{mystery}\n"
            "\\begin{remark}See \\\\ref{m:1}.\\end{remark}\n"
        )
        statements, ref_objects = self._link(tex)
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "label")

    def test_textual_reference_emits_confidence_tier(self) -> None:
        tex = "\\begin{remark}By Theorem 1] we conclude.\\end{remark}\n"
        policy = ReferencePolicy(profile="legacy", textual_absolute_mode="legacy")
        statements, _ = self._link(tex, reference_policy=policy)
        ref = statements[0]["references"][0]
        self.assertEqual(ref["confidence_tier"], "low")
        self.assertEqual(ref["resolution_status"], "unlinked")

    def test_low_confidence_textual_unlinked_can_be_suppressed(self) -> None:
        tex = "\\begin{remark}By Theorem 1] we conclude.\\end{remark}\n"
        policy = ReferencePolicy(
            profile="legacy",
            textual_absolute_mode="legacy",
            suppress_low_confidence_textual_unlinked=True,
        )
        statements, _ = self._link(tex, reference_policy=policy)
        self.assertEqual(statements[0]["references"], [])

    def test_non_math_command_ref_marked_out_of_scope(self) -> None:
        tex = "\\begin{remark}See \\\\ref{fig:main}.\\end{remark}\n"
        statements, _ = self._link(tex, non_math_label_scopes={"fig:main": "figure"})
        ref = statements[0]["references"][0]
        self.assertEqual(ref["resolution_status"], "out_of_scope")
        self.assertEqual(ref["ref_scope"], "non_math")
        self.assertEqual(ref["out_of_scope_reason"], "figure")
        self.assertEqual(ref["orphan_reason"], "out_of_scope")

    def test_non_math_command_ref_links_when_scope_all(self) -> None:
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
        statements, ref_objects = self._link(
            tex,
            reference_policy=ReferencePolicy(reference_scope="all"),
            non_math_label_scopes={"fig:main": "figure"},
            non_math_label_objects=objects,
        )
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref["ref_scope"], "non_math")
        self.assertEqual(ref_objects[0]["object_type"], "figure")

    def test_collect_non_math_label_objects_extracts_context(self) -> None:
        tex = "\\begin{figure}\\caption{A}\\label{fig:main}\\end{figure}"
        objects = collect_non_math_label_objects({"paper.tex": tex})
        self.assertIn("fig:main", objects)
        self.assertEqual(objects["fig:main"][0]["object_type"], "figure")

    def test_collect_non_math_labels_ignore_commented_labels(self) -> None:
        tex = "% \\label{fig:ghost}\n\\label{thm:real}"
        scopes = collect_non_math_label_scopes({"paper.tex": tex})
        objects = collect_non_math_label_objects({"paper.tex": tex})
        self.assertNotIn("fig:ghost", scopes)
        self.assertNotIn("fig:ghost", objects)

    def test_non_math_prefix_boundary_does_not_match_partial_word(self) -> None:
        tex = "\\label{fight:main}"
        scopes = collect_non_math_label_scopes({"paper.tex": tex})
        self.assertNotIn("fight:main", scopes)

    def test_equation_number_uses_aux_reverse_mapping_to_label_index(self) -> None:
        tex = (
            "\\begin{subequations}\\label{eq:sys}\n"
            "\\begin{align}x=y\\end{align}\n"
            "\\end{subequations}\n"
            "\\begin{remark}See (3.1).\\end{remark}\n"
        )
        statements, ref_objects = self._link(tex, aux_label_to_number={"eq:sys": "3.1"})
        ref = statements[0]["references"][0]
        self.assertEqual(ref["target_collection"], "ref_objects")
        self.assertEqual(ref["target_index"], 0)
        self.assertEqual(ref_objects[0]["object_type"], "label")
        self.assertEqual(ref_objects[0]["latex_label"], "eq:sys")

    def test_ambiguous_remains_unlinked(self) -> None:
        tex = (
            "\\begin{equation}\\tag{2.4}x=y\\end{equation}\n"
            "\\begin{equation}\\tag{2.4}y=z\\end{equation}\n"
            "\\begin{remark}As in (2.4).\\end{remark}\n"
        )
        statements, _ = self._link(tex)
        ref = statements[0]["references"][0]
        self.assertEqual(ref["resolution_status"], "unlinked")
        self.assertEqual(ref["orphan_reason"], "ambiguous")


if __name__ == "__main__":
    unittest.main()
