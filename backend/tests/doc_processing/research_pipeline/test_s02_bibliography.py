from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from doc_processing.tex_source.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)
from doc_processing.tex_source.source_graph import select_source_graph


class BibliographyRegistryTests(unittest.TestCase):
    def test_explicit_outside_bibliographies_are_rejected_before_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source_dir = root / "source"
            source_dir.mkdir()
            outside = root / "outside.bib"
            outside.write_text("@article{escape, title={Outside}}\n", encoding="utf-8")
            (source_dir / "linked.bib").symlink_to(outside)
            real_read_text = Path.read_text

            def guarded_read_text(path: Path, *args, **kwargs):
                if path.resolve() == outside:
                    raise AssertionError("read escaped the extraction root")
                return real_read_text(path, *args, **kwargs)

            with patch.object(Path, "read_text", guarded_read_text):
                registry = extract_bibliography_registry(
                    source_dir,
                    tex_contents={
                        "main.tex": (
                            rf"\bibliography{{../outside,{outside.as_posix()},linked}}"
                        )
                    },
                    aux_bib_key_to_marker={},
                )

            self.assertEqual(list(registry), [])
            self.assertEqual(dict(registry.source_texts), {})

    def test_bibliography_symlink_loop_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "first.bib").symlink_to("second.bib")
            (source_dir / "second.bib").symlink_to("first.bib")

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\bibliography{first}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), [])
            self.assertEqual(dict(registry.source_texts), {})

    def test_in_root_bibliography_symlink_is_accepted_with_canonical_identity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            canonical_dir = source_dir / "sources"
            canonical_dir.mkdir()
            canonical = canonical_dir / "refs.bib"
            canonical.write_text(
                "@article{inside, title={Contained}}\n", encoding="utf-8"
            )
            (source_dir / "linked.bib").symlink_to(canonical)

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\bibliography{linked}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), ["inside"])
            self.assertEqual(registry["inside"].source_file_rel, "sources/refs.bib")
            self.assertEqual(set(registry.source_texts), {"sources/refs.bib"})

    def test_multiline_bib_entries_retain_exact_balanced_source_slices(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            bib_text = (
                "header text\n"
                "@article{Alpha,\n"
                "  title = {Nested {braces} and author@example.test},\n"
                '  note = "quoted @ value and an escaped \\" quote",\n'
                "}\n"
                "between entries\n"
                "@book(Beta,\n"
                "  title = {Second (entry)},\n"
                ")\n"
            )
            (source_dir / "refs.bib").write_text(bib_text, encoding="utf-8")

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), ["Alpha", "Beta"])
            alpha = registry["Alpha"]
            beta = registry["Beta"]
            self.assertIsNotNone(alpha.char_span)
            self.assertIsNotNone(beta.char_span)
            assert alpha.char_span is not None
            assert beta.char_span is not None
            self.assertEqual(bib_text[slice(*alpha.char_span)], alpha.raw_tex)
            self.assertEqual(bib_text[slice(*beta.char_span)], beta.raw_tex)
            self.assertIn("author@example.test", alpha.raw_tex)
            self.assertIn('quoted @ value and an escaped \\" quote', alpha.raw_tex)
            self.assertEqual(alpha.line_span, (2, 5))
            self.assertEqual(beta.line_span, (7, 9))
            self.assertNotEqual(alpha.semantic_id, beta.semantic_id)

    def test_unbalanced_bib_entry_abstains_without_synthetic_source_fact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "refs.bib").write_text(
                "@article{broken, title={Unclosed}\n", encoding="utf-8"
            )

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), [])

    def test_literal_quote_in_braced_value_does_not_suppress_later_entry(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            bib_text = (
                '@article{floppy, title={A 5" floppy {disk} @ home}}\n'
                '@book{later, title="A structurally \\"quoted\\" value"}\n'
            )
            (source_dir / "refs.bib").write_text(bib_text, encoding="utf-8")

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(registry), ["floppy", "later"])
            for fact in registry.values():
                assert fact.char_span is not None
                self.assertEqual(bib_text[slice(*fact.char_span)], fact.raw_tex)

    def test_bbl_discovery_is_sorted_by_source_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "z.bbl").write_text(r"\bibitem{same} Z", encoding="utf-8")
            (source_dir / "a.bbl").write_text(r"\bibitem{same} A", encoding="utf-8")
            real_rglob = Path.rglob

            def reversed_bbl_discovery(path: Path, pattern: str):
                discovered = list(real_rglob(path, pattern))
                return (
                    iter(reversed(discovered))
                    if pattern == "*.bbl"
                    else iter(discovered)
                )

            with patch.object(Path, "rglob", reversed_bbl_discovery):
                registry = extract_bibliography_registry(
                    source_dir,
                    tex_contents={"main.tex": ""},
                    aux_bib_key_to_marker={},
                )

            self.assertEqual(list(registry), ["same"])
            self.assertEqual(registry["same"].source_file_rel, "a.bbl")
            self.assertEqual(
                [fact.source_file_rel for fact in registry.candidates_by_key["same"]],
                ["a.bbl", "z.bbl"],
            )

    def test_bib_fallback_discovery_is_sorted_by_canonical_relative_path(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "z.bib").write_text(
                "@article{z, title={Z}}\n", encoding="utf-8"
            )
            (source_dir / "a.bib").write_text(
                "@article{a, title={A}}\n", encoding="utf-8"
            )
            real_rglob = Path.rglob

            def reversed_bib_discovery(path: Path, pattern: str):
                discovered = list(real_rglob(path, pattern))
                return (
                    iter(reversed(discovered))
                    if pattern == "*.bib"
                    else iter(discovered)
                )

            with patch.object(Path, "rglob", reversed_bib_discovery):
                registry = extract_bibliography_registry(
                    source_dir,
                    tex_contents={"main.tex": ""},
                    aux_bib_key_to_marker={},
                )

            self.assertEqual(list(registry), ["a", "z"])
            self.assertEqual(registry["a"].source_file_rel, "a.bib")
            self.assertEqual(registry["z"].source_file_rel, "z.bib")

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

    def test_missing_local_bibliography_falls_back_to_root_resource(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            chapter_dir = source_dir / "chapters"
            chapter_dir.mkdir()
            main_source = r"\documentclass{article}\input{chapters/chapter}"
            chapter_source = r"\bibliography{refs}"
            (source_dir / "main.tex").write_text(main_source, encoding="utf-8")
            (chapter_dir / "chapter.tex").write_text(chapter_source, encoding="utf-8")
            (source_dir / "main.bbl").write_text(
                r"\bibitem{same}Compiled", encoding="utf-8"
            )
            (source_dir / "refs.bib").write_text(
                "@article{same, title={Root resource}}\n", encoding="utf-8"
            )
            source_graph = select_source_graph(source_dir)
            assert source_graph is not None

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={
                    "main.tex": main_source,
                    "chapters/chapter.tex": chapter_source,
                },
                aux_bib_key_to_marker={},
                source_graph=source_graph,
            )

            facts = registry.candidates_by_key["same"]
            self.assertEqual(
                [fact.source_file_rel for fact in facts], ["main.bbl", "refs.bib"]
            )
            self.assertEqual(
                {fact.bibliography_resolution_id for fact in facts},
                {"bibliography-key:same"},
            )

    def test_contained_local_bibliography_wins_before_root_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            chapter_dir = source_dir / "chapters"
            chapter_dir.mkdir()
            main_source = r"\documentclass{article}\input{chapters/chapter}"
            chapter_source = r"\bibliography{refs}"
            (source_dir / "main.tex").write_text(main_source, encoding="utf-8")
            (chapter_dir / "chapter.tex").write_text(chapter_source, encoding="utf-8")
            (source_dir / "main.bbl").write_text(
                r"\bibitem{same}Compiled", encoding="utf-8"
            )
            (chapter_dir / "refs.bib").write_text(
                "@article{same, title={Local resource}}\n", encoding="utf-8"
            )
            (source_dir / "refs.bib").write_text(
                "@article{same, title={Root fallback}}\n", encoding="utf-8"
            )
            source_graph = select_source_graph(source_dir)
            assert source_graph is not None

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={
                    "main.tex": main_source,
                    "chapters/chapter.tex": chapter_source,
                },
                aux_bib_key_to_marker={},
                source_graph=source_graph,
            )

            facts = registry.candidates_by_key["same"]
            self.assertEqual(
                [fact.source_file_rel for fact in facts],
                ["main.bbl", "chapters/refs.bib", "refs.bib"],
            )
            self.assertEqual(
                facts[0].bibliography_resolution_id,
                facts[1].bibliography_resolution_id,
            )
            self.assertEqual(facts[2].bibliography_resolution_id, facts[2].semantic_id)

    def test_broken_local_symlink_does_not_fall_back_and_later_token_continues(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            chapter_dir = source_dir / "chapters"
            chapter_dir.mkdir()
            main_source = r"\documentclass{article}\input{chapters/chapter}"
            chapter_source = r"\bibliography{refs,valid}"
            (source_dir / "main.tex").write_text(main_source, encoding="utf-8")
            (chapter_dir / "chapter.tex").write_text(chapter_source, encoding="utf-8")
            (chapter_dir / "refs.bib").symlink_to(source_dir / "missing.bib")
            (source_dir / "refs.bib").write_text(
                "@article{same, title={Rejected-token fallback}}\n",
                encoding="utf-8",
            )
            (source_dir / "valid.bib").write_text(
                "@article{valid, title={Later token}}\n", encoding="utf-8"
            )
            (source_dir / "main.bbl").write_text(
                r"\bibitem{same}Compiled same\bibitem{valid}Compiled valid",
                encoding="utf-8",
            )
            source_graph = select_source_graph(source_dir)
            assert source_graph is not None

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={
                    "main.tex": main_source,
                    "chapters/chapter.tex": chapter_source,
                },
                aux_bib_key_to_marker={},
                source_graph=source_graph,
            )

            same_facts = registry.candidates_by_key["same"]
            self.assertEqual(
                [fact.source_file_rel for fact in same_facts],
                ["main.bbl", "refs.bib"],
            )
            self.assertEqual(
                [fact.bibliography_resolution_id for fact in same_facts],
                [fact.semantic_id for fact in same_facts],
            )
            valid_facts = registry.candidates_by_key["valid"]
            self.assertEqual(
                [fact.source_file_rel for fact in valid_facts],
                ["main.bbl", "valid.bib"],
            )
            self.assertEqual(
                {fact.bibliography_resolution_id for fact in valid_facts},
                {"bibliography-key:valid"},
            )
            self.assertNotIn("chapters/refs.bib", registry.source_texts)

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

    def test_mixed_bibliography_commands_preserve_source_offset_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            for name in ("first", "second", "third", "fallback"):
                (source_dir / f"{name}.bib").write_text(
                    f"@article{{{name}, title={{{name}}}}}\n", encoding="utf-8"
                )

            forward = extract_bibliography_registry(
                source_dir,
                tex_contents={
                    "main.tex": (
                        r"\addbibresource{first.bib}"
                        r"\bibliography{second,third,first}"
                    )
                },
                aux_bib_key_to_marker={},
            )
            inverse = extract_bibliography_registry(
                source_dir,
                tex_contents={
                    "main.tex": (
                        r"\bibliography{second,third}"
                        r"\addbibresource{first.bib}"
                    )
                },
                aux_bib_key_to_marker={},
            )

            self.assertEqual(list(forward), ["first", "second", "third", "fallback"])
            self.assertEqual(list(inverse), ["second", "third", "first", "fallback"])

    def test_commented_resource_does_not_affect_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            main_source = (
                "\\documentclass{article}\n"
                "% \\bibliography{a-ignored}\n"
                "\\% \\addbibresource{z-active.bib}\n"
            )
            (source_dir / "main.tex").write_text(main_source, encoding="utf-8")
            (source_dir / "a-ignored.bib").write_text(
                "@article{ignored, title={Ignored}}\n", encoding="utf-8"
            )
            (source_dir / "z-active.bib").write_text(
                "@article{active, title={Active}}\n", encoding="utf-8"
            )
            source_graph = select_source_graph(source_dir)
            assert source_graph is not None

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": main_source},
                aux_bib_key_to_marker={},
                source_graph=source_graph,
            )

            self.assertEqual(list(registry), ["active", "ignored"])

    def test_bbl_and_bib_require_a_proven_compilation_resource_edge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            (source_dir / "refs.bib").write_text(
                "@article{same, title={Source}}\n", encoding="utf-8"
            )
            (source_dir / "paper.bbl").write_text(
                r"\bibitem{same}Compiled", encoding="utf-8"
            )

            unrelated = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\bibliography{refs}"},
                aux_bib_key_to_marker={},
            )
            (source_dir / "main.bbl").write_text(
                r"\bibitem{same}Compiled", encoding="utf-8"
            )
            (source_dir / "main.tex").write_text(
                r"\documentclass{article}\bibliography{refs}", encoding="utf-8"
            )
            source_graph = select_source_graph(source_dir)
            assert source_graph is not None
            linked = extract_bibliography_registry(
                source_dir,
                tex_contents={"main.tex": r"\bibliography{refs}"},
                aux_bib_key_to_marker={},
                source_graph=source_graph,
            )

            unrelated_facts = unrelated.candidates_by_key["same"]
            self.assertEqual(len(unrelated_facts), 2)
            self.assertEqual(
                [fact.bibliography_resolution_id for fact in unrelated_facts],
                [fact.semantic_id for fact in unrelated_facts],
            )
            linked_facts = linked.candidates_by_key["same"]
            main_bbl = next(
                fact for fact in linked_facts if fact.source_file_rel == "main.bbl"
            )
            bib = next(
                fact for fact in linked_facts if fact.source_file_rel == "refs.bib"
            )
            self.assertEqual(
                main_bbl.bibliography_resolution_id,
                bib.bibliography_resolution_id,
            )

    def test_excluded_alternative_root_cannot_prove_bib_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = Path(tmpdir)
            main_source = r"\documentclass{article}\begin{document}\end{document}"
            alternative_source = r"\documentclass{book}\bibliography{refs}"
            (source_dir / "main.tex").write_text(main_source, encoding="utf-8")
            (source_dir / "alternative.tex").write_text(
                alternative_source, encoding="utf-8"
            )
            (source_dir / "main.bbl").write_text(
                r"\bibitem{same}Compiled", encoding="utf-8"
            )
            (source_dir / "refs.bib").write_text(
                "@article{same, title={Alternative resource}}\n", encoding="utf-8"
            )
            source_graph = select_source_graph(source_dir)
            assert source_graph is not None
            self.assertEqual(source_graph.selected_root, "main.tex")
            self.assertNotIn("alternative.tex", source_graph.reachable_files)

            registry = extract_bibliography_registry(
                source_dir,
                tex_contents={
                    "main.tex": main_source,
                    "alternative.tex": alternative_source,
                },
                aux_bib_key_to_marker={},
                source_graph=source_graph,
            )

            facts = registry.candidates_by_key["same"]
            self.assertEqual(len(facts), 2)
            self.assertEqual(
                [fact.bibliography_resolution_id for fact in facts],
                [fact.semantic_id for fact in facts],
            )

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
