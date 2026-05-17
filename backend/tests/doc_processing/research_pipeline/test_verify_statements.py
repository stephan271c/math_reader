import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s02_tex_extract.verify_extracted_statements import (
    count_environments_in_tex,
    find_paper_directory,
    iter_paper_directories,
)


class VerifyStatementsDiscoveryTests(unittest.TestCase):
    def _create_paper_dir(self, parent: Path, paper_id: str) -> Path:
        paper_dir = parent / paper_id
        paper_dir.mkdir(parents=True)
        (paper_dir / "statements.json").write_text(
            '{"statements": []}', encoding="utf-8"
        )
        return paper_dir

    def test_iter_paper_directories_with_direct_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "1-100"
            data_dir.mkdir()
            self._create_paper_dir(data_dir, "2012.40048")
            self._create_paper_dir(data_dir, "2012.40050")

            paper_ids = [p.name for p in iter_paper_directories(data_dir)]
            self.assertEqual(paper_ids, ["2012.40048", "2012.40050"])

    def test_iter_paper_directories_with_bucket_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            bucket_dir = data_dir / "1-100"
            bucket_dir.mkdir(parents=True)
            self._create_paper_dir(bucket_dir, "2012.40048")
            self._create_paper_dir(bucket_dir, "2012.40050")

            paper_ids = [p.name for p in iter_paper_directories(data_dir)]
            self.assertEqual(paper_ids, ["2012.40048", "2012.40050"])

    def test_find_paper_directory_with_direct_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "1-100"
            data_dir.mkdir()
            paper_dir = self._create_paper_dir(data_dir, "2012.40048")

            found = find_paper_directory("2012.40048", data_dir)
            self.assertEqual(found, paper_dir)

    def test_count_environments_ignores_empty_shell_environment(self) -> None:
        tex = (
            "\\begin{proposition}\\end{proposition}\n"
            "\\begin{proposition}Non-empty proposition.\\end{proposition}\n"
        )
        counts = count_environments_in_tex(tex, Path("paper.tex"))
        self.assertEqual(counts.get("proposition"), 1)

    def test_count_environments_handles_shorthand_end_command(self) -> None:
        tex = (
            "\\begin{theorem}A theorem.\\et\n"
            "\\begin{definition}A definition.\\end{definition}\n"
        )
        counts = count_environments_in_tex(tex, Path("paper.tex"))
        self.assertEqual(counts.get("theorem"), 1)
        self.assertEqual(counts.get("definition"), 1)


if __name__ == "__main__":
    unittest.main()
