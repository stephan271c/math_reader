import json
import tempfile
import unittest
from pathlib import Path

from scripts.resolve_references import resolve_directory


def write_part_json(base_dir: Path, name: str, response: list[dict]) -> Path:
    path = base_dir / name
    payload = {
        "source_file": "dummy.md",
        "model": "glm-5",
        "usage": {},
        "reasoning": [],
        "response": response,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class ResolveReferencesTests(unittest.TestCase):
    def test_flatten_and_indexing_across_parts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {"type": "Definition", "author_label": "1", "system_number": "1", "references": []},
                    {"type": "Theorem", "author_label": "2", "system_number": "2", "references": []},
                ],
            )
            write_part_json(
                input_dir,
                "paper_part_002.json",
                [
                    {"type": "Lemma", "author_label": "3", "system_number": "3", "references": []},
                ],
            )

            result = resolve_directory(input_dir)
            statements = result["statements"]

            self.assertEqual([s["index"] for s in statements], [0, 1, 2])
            self.assertEqual([s["part_file"] for s in statements], ["paper_part_001.json", "paper_part_001.json", "paper_part_002.json"])
            self.assertEqual([s["part_statement_index"] for s in statements], [0, 1, 0])

    def test_basic_absolute_resolution_with_target_across_parts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {"type": "Proposition", "author_label": "13", "system_number": "13", "references": []},
                ],
            )
            write_part_json(
                input_dir,
                "paper_part_002.json",
                [
                    {
                        "type": "Theorem",
                        "author_label": "20",
                        "system_number": "20",
                        "references": [{"raw": "Proposition 13", "kind": "absolute", "target": "13"}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["resolved_type"], "Proposition")

    def test_target_precedence_over_raw_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {"type": "Proposition", "author_label": "13", "system_number": "13", "references": []},
                    {"type": "Proposition", "author_label": "15", "system_number": "15", "references": []},
                    {
                        "type": "Theorem",
                        "author_label": "99",
                        "system_number": "99",
                        "references": [{"raw": "Proposition 15", "kind": "absolute", "target": "13"}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][2]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["resolved_type"], "Proposition")

    def test_raw_fallback_parsing_for_absolute_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {"type": "Theorem", "author_label": "29", "system_number": "29", "references": []},
                    {
                        "type": "Corollary",
                        "author_label": "30",
                        "system_number": "30",
                        "references": [{"raw": "The proof of Theorem 29", "kind": "absolute", "target": None}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["resolved_type"], "Theorem")

    def test_tie_break_and_distance_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {"type": "Lemma", "author_label": "1", "system_number": "1", "references": []},  # idx 0
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],  # idx 1 -> choose 0
                    },
                    {
                        "type": "Proposition",
                        "author_label": "3",
                        "system_number": "3",
                        "references": [{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],  # idx 2 -> tie (0,4) pick 0
                    },
                    {
                        "type": "Corollary",
                        "author_label": "4",
                        "system_number": "4",
                        "references": [{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],  # idx 3 -> choose 4 (nearest)
                    },
                    {"type": "Lemma", "author_label": "1", "system_number": "1", "references": []},  # idx 4
                ],
            )

            result = resolve_directory(input_dir)
            refs = [result["statements"][1]["references"][0], result["statements"][2]["references"][0], result["statements"][3]["references"][0]]
            self.assertEqual(refs[0]["resolved_index"], 0)
            self.assertEqual(refs[1]["resolved_index"], 0)
            self.assertEqual(refs[2]["resolved_index"], 4)

    def test_out_of_scope_absolute_reference_stays_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Theorem",
                        "author_label": "10",
                        "system_number": "10",
                        "references": [{"raw": "Eq. (2.1)", "kind": "absolute", "target": None}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertIsNone(ref["resolved_index"])
            self.assertIsNone(ref["resolved_type"])

    def test_absolute_abbreviation_parses_and_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {"type": "Theorem", "author_label": "1.6", "system_number": "1.6", "references": []},
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [{"raw": "Thm. 1.6", "kind": "absolute", "target": None}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["resolved_type"], "Theorem")

    def test_semantic_citation_records_parsed_type_and_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [
                            {
                                "raw": "[AB16, Thm. 1.6]",
                                "kind": "semantic",
                                "citation": "[AB16]",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["citation_statement_type"], "theorem")
            self.assertEqual(ref["citation_statement_number"], "1.6")

    def test_semantic_without_citation_is_not_tagged_as_citation_style(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [
                            {
                                "raw": "Thm. 1.6",
                                "kind": "semantic",
                                "citation": None,
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertNotIn("citation_statement_type", ref)
            self.assertNotIn("citation_statement_number", ref)

    def test_semantic_with_citation_but_without_statement_mention_is_not_tagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [
                            {
                                "raw": "Glim's theorem [Fixture34]",
                                "kind": "semantic",
                                "citation": "[Fixture34]",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertNotIn("citation_statement_type", ref)
            self.assertNotIn("citation_statement_number", ref)

    def test_semantic_citation_index_not_mistaken_for_statement_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Remark",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [
                            {
                                "raw": "Glim's theorem [28]",
                                "kind": "semantic",
                                "citation": "[28]",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertNotIn("citation_statement_type", ref)
            self.assertNotIn("citation_statement_number", ref)

    def test_semantic_citation_with_internal_statement_number_still_parses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Remark",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [
                            {
                                "raw": "[8, Lemma 1]",
                                "kind": "semantic",
                                "citation": "[8]",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["citation_statement_type"], "lemma")
            self.assertEqual(ref["citation_statement_number"], "1")

    def test_absolute_equation_like_reference_is_tagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [{"raw": "(2.1)", "kind": "absolute", "target": None}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertTrue(ref["equation_reference"])
            self.assertEqual(ref["equation_labels"], ["2.1"])
            self.assertIsNone(ref["resolved_index"])

    def test_absolute_bracket_citation_is_tagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [{"raw": "[2, 4]", "kind": "absolute", "target": None}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertTrue(ref["citation_reference"])
            self.assertEqual(ref["citation_items"], ["2", "4"])
            self.assertIsNone(ref["resolved_index"])

    def test_assumption_range_resolves_to_multiple_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {"type": "Assumption", "author_label": "1", "system_number": "1", "references": []},
                    {"type": "Assumption", "author_label": "2", "system_number": "2", "references": []},
                    {"type": "Assumption", "author_label": "3", "system_number": "3", "references": []},
                    {
                        "type": "Theorem",
                        "author_label": "10",
                        "system_number": "10",
                        "references": [{"raw": "Assumptions 1-3", "kind": "absolute", "target": None}],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][3]["references"][0]
            self.assertEqual(ref["resolved_indices"], [0, 1, 2])
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["resolved_type"], "Assumption")

    def test_absolute_citation_style_statement_is_tagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Remark",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [
                            {
                                "raw": "[5], Thm. 2.10",
                                "kind": "absolute",
                                "citation": "[5]",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["citation_statement_type"], "theorem")
            self.assertEqual(ref["citation_statement_number"], "2.10")
            self.assertIsNone(ref["resolved_index"])

    def test_handles_null_and_empty_fields_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": None,
                        "system_number": None,
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "references": None,
                    },
                ],
            )
            (input_dir / "paper_part_002.json").write_text(
                json.dumps({"response": "invalid"}),
                encoding="utf-8",
            )

            result = resolve_directory(input_dir)
            self.assertEqual(len(result["statements"]), 2)
            self.assertEqual(result["summary"]["parts_processed"], 1)
            self.assertEqual(result["summary"]["parts_skipped"], 1)
            self.assertEqual(result["summary"]["references_total"], 0)


if __name__ == "__main__":
    unittest.main()
