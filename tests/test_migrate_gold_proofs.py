import json
import tempfile
import unittest
from pathlib import Path

from scripts.pipeline.s06_analysis.migrate_gold_proof_schema import migrate_file, split_statement_and_proof


class MigrateGoldProofsTests(unittest.TestCase):
    def test_split_ignores_commented_marker(self) -> None:
        text = "Statement.\n% \\begin{proof}\nStill statement."
        result = split_statement_and_proof(text)
        self.assertFalse(result.split)
        self.assertEqual(result.statement, text)
        self.assertIsNone(result.proof)

    def test_split_finds_begin_proof(self) -> None:
        text = "Statement.\n\\begin{proof}Proof text.\\end{proof}"
        result = split_statement_and_proof(text)
        self.assertTrue(result.split)
        self.assertEqual(result.statement, "Statement.")
        self.assertTrue(result.proof.startswith(r"\begin{proof}"))

    def test_migrate_rewrite_content_and_ensure_statement(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "statements.json"
            payload = {
                "paper_id": "x",
                "source_files": ["x.tex"],
                "statements": [
                    {"type": "lemma", "content": "S.\n\\begin{proof}P\\end{proof}"},
                    {"type": "remark", "content": "No proof text."},
                ],
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            split_count, updated_count = migrate_file(
                path,
                rewrite_content=True,
                ensure_statement=True,
            )
            self.assertEqual(split_count, 1)
            self.assertEqual(updated_count, 2)

            data = json.loads(path.read_text(encoding="utf-8"))
            first = data["statements"][0]
            second = data["statements"][1]

            self.assertEqual(first["statement"], "S.")
            self.assertTrue(first["proof"].startswith(r"\begin{proof}"))
            self.assertEqual(first["content"], "S.")

            self.assertEqual(second["statement"], "No proof text.")
            self.assertIsNone(second["proof"])
            self.assertEqual(second["content"], "No proof text.")


if __name__ == "__main__":
    unittest.main()
