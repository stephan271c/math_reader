import unittest
from pathlib import Path

from scripts.extract_statements import parse_statements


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
        self.assertTrue(item["proof"].startswith(r"\begin{proof}"))

    def test_inline_backslash_proof_endproof_is_split(self) -> None:
        tex = r"\begin{lemma}A statement. \proof Work follows. \endproof\end{lemma}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertEqual(item["statement"], "A statement.")
        self.assertTrue(item["proof"].startswith(r"\proof"))

    def test_inline_line_start_proof_is_split(self) -> None:
        tex = "\\begin{lemma}A statement.\nProof. Details follow.\n\\end{lemma}"
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 1)
        item = statements[0]
        self.assertEqual(item["statement"], "A statement.")
        self.assertTrue(item["proof"].startswith("Proof."))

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
        self.assertTrue(item["proof"].startswith(r"\begin{proof}"))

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
        self.assertEqual([item["type"] for item in statements], ["notation", "algorithm", "observation"])
        self.assertEqual([item["statement"] for item in statements], ["N.", "A.", "O."])

    def test_shorthand_theorem_end_does_not_swallow_following_env(self) -> None:
        tex = (
            "\\begin{theorem}A theorem.\\et\n"
            "\\begin{definition}A definition.\\end{definition}\n"
            "\\begin{theorem}Another theorem.\\end{theorem}\n"
        )
        statements = parse_statements(tex, Path("paper.tex"))
        self.assertEqual(len(statements), 3)
        self.assertEqual([item["type"] for item in statements], ["theorem", "definition", "theorem"])
        self.assertEqual([item["statement"] for item in statements], ["A theorem.", "A definition.", "Another theorem."])


if __name__ == "__main__":
    unittest.main()
