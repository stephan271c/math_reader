from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_processing.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)


class BibliographyRegistryTests(unittest.TestCase):
    def test_bib_key_registry_fallback_without_bibitem(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            bib_path = source_dir / "refs.bib"
            bib_path.write_text(
                "@article{smith24, title={A}}\n@book{doe25, title={B}}\n",
                encoding="utf-8",
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertIn("smith24", registry)
            self.assertIn("doe25", registry)
            self.assertEqual(registry["smith24"]["source_file"], "refs.bib")
            self.assertEqual(registry["smith24"]["source_file_rel"], "refs.bib")

    def test_bbl_entry_precedence_over_bib_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "refs.bib").write_text(
                "@article{smith24, title={FromBib}}\n",
                encoding="utf-8",
            )
            (source_dir / "paper.bbl").write_text(
                r"\\bibitem{smith24} FromBbl",
                encoding="utf-8",
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertIn("smith24", registry)
            self.assertEqual(registry["smith24"]["source_file"], "paper.bbl")
            self.assertIn("\\bibitem{smith24}", registry["smith24"]["entry_text"])

    def test_biblatex_entry_in_bbl_is_registered(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "paper.bbl").write_text(
                r"\\entry{fixture-biblatex-entry}{misc}{}{}",
                encoding="utf-8",
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": ""},
                aux_bib_key_to_marker={},
            )

            self.assertIn("fixture-biblatex-entry", registry)
            self.assertEqual(registry["fixture-biblatex-entry"]["source_file"], "paper.bbl")
            self.assertEqual(registry["fixture-biblatex-entry"]["source_file_rel"], "paper.bbl")
            self.assertIn(
                "\\entry{fixture-biblatex-entry}", registry["fixture-biblatex-entry"]["entry_text"]
            )

    def test_bibliography_path_resolves_relative_to_tex_file_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            chapter_dir = source_dir / "chapter1"
            chapter_dir.mkdir(parents=True, exist_ok=True)
            (chapter_dir / "refs.bib").write_text(
                "@article{smith24, title={A}}\n",
                encoding="utf-8",
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"chapter1/main.tex": r"\\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertIn("smith24", registry)
            self.assertEqual(
                registry["smith24"]["source_file_rel"], "chapter1/refs.bib"
            )

    def test_explicit_bibliography_does_not_suppress_other_bib_fallback_files(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "refs.bib").write_text(
                "@article{smith24, title={A}}\n",
                encoding="utf-8",
            )
            (source_dir / "extra.bib").write_text(
                "@article{doe25, title={B}}\n",
                encoding="utf-8",
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertIn("smith24", registry)
            self.assertIn("doe25", registry)


if __name__ == "__main__":
    unittest.main()
