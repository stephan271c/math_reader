from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from doc_processing.tex_source.latex_utils.references.bibliography import (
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
            self.assertEqual(Path(registry["smith24"].source_file_rel).name, "refs.bib")
            self.assertEqual(registry["smith24"].source_file_rel, "refs.bib")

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
            self.assertEqual(
                Path(registry["smith24"].source_file_rel).name, "paper.bbl"
            )
            self.assertIn("\\bibitem{smith24}", registry["smith24"].raw_tex)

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
            self.assertEqual(
                Path(registry["fixture-biblatex-entry"].source_file_rel).name,
                "paper.bbl",
            )
            self.assertEqual(
                registry["fixture-biblatex-entry"].source_file_rel, "paper.bbl"
            )
            self.assertIn(
                "\\entry{fixture-biblatex-entry}",
                registry["fixture-biblatex-entry"].raw_tex,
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
            self.assertEqual(registry["smith24"].source_file_rel, "chapter1/refs.bib")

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

    def test_comma_separated_bibliography_paths_are_registered_in_order(self) -> None:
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
                tex_contents={"main.tex": r"\\bibliography{refs,extra}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), ["smith24", "doe25"])
            self.assertEqual(registry["smith24"].source_file_rel, "refs.bib")
            self.assertEqual(registry["doe25"].source_file_rel, "extra.bib")

    def test_duplicate_bib_keys_keep_first_registered_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "refs.bib").write_text(
                "@article{same, title={First}}\n",
                encoding="utf-8",
            )
            (source_dir / "extra.bib").write_text(
                "@book{same, title={Second}}\n",
                encoding="utf-8",
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\\bibliography{refs,extra}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), ["same"])
            self.assertEqual(registry["same"].source_file_rel, "refs.bib")

    def test_malformed_bibtex_entries_are_ignored_without_blocking_valid_keys(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "refs.bib").write_text(
                "@article{valid24, title={A}}\n"
                "@article{missing-comma title={Broken}}\n"
                "not bibtex\n",
                encoding="utf-8",
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), ["valid24"])


if __name__ == "__main__":
    unittest.main()
