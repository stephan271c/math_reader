import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.programmatic_reference_audit.locator_matching import (
    locator_similarity,
)
from doc_processing.research_pipeline.s05_postprocess.resolve_statement_references import (
    resolve_directory,
)


def write_part_json(
    base_dir: Path,
    name: str,
    response: list[dict],
    *,
    source_file: str = "dummy.md",
) -> Path:
    def normalized_reference(ref: object) -> object:
        if not isinstance(ref, dict):
            return ref
        if ref.get("kind") not in {"absolute", "relative", "semantic"}:
            return ref
        return {
            "raw": str(ref.get("raw") or ""),
            "kind": ref["kind"],
            "citation": ref.get("citation")
            if isinstance(ref.get("citation"), str)
            else None,
            "target": ref.get("target") if isinstance(ref.get("target"), str) else None,
        }

    def normalized_statement(statement: dict) -> dict:
        statement_type = statement.get("type")
        label = statement.get("author_label") or statement.get("system_number") or ""
        references = statement.get("references")
        return {
            "type": statement_type if isinstance(statement_type, str) else "Theorem",
            "author_label": statement.get("author_label"),
            "system_number": statement.get("system_number"),
            "inferred": bool(statement.get("inferred", False)),
            "statement": statement.get("statement")
            if isinstance(statement.get("statement"), str)
            else f"{statement_type or 'Theorem'} {label}".strip(),
            "proof": statement.get("proof")
            if isinstance(statement.get("proof"), str)
            else None,
            "equations": statement.get("equations")
            if isinstance(statement.get("equations"), list)
            else [],
            "references": [normalized_reference(ref) for ref in references]
            if isinstance(references, list)
            else [],
        }

    path = base_dir / name
    payload = {
        "source_file": source_file,
        "model": "glm-5",
        "usage": {},
        "reasoning": [],
        "response": [normalized_statement(statement) for statement in response],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def create_paper_with_bbox(
    root: Path,
    paper_id: str,
    pages: list[list[dict]],
) -> tuple[Path, Path]:
    paper_dir = root / paper_id
    split_dir = paper_dir / "split"
    split_dir.mkdir(parents=True, exist_ok=True)
    source_path = split_dir / f"{paper_id}_part_001.md"
    source_path.write_text("dummy split content", encoding="utf-8")
    bbox_path = paper_dir / f"{paper_id}.json"
    bbox_path.write_text(json.dumps(pages, indent=2), encoding="utf-8")
    return source_path, bbox_path


class ResolveReferencesTests(unittest.TestCase):
    def test_flatten_and_indexing_across_parts(self) -> None:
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
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [],
                    },
                ],
            )
            write_part_json(
                input_dir,
                "paper_part_002.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "3",
                        "system_number": "3",
                        "references": [],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            statements = result["statements"]

            self.assertEqual([s["index"] for s in statements], [0, 1, 2])
            self.assertEqual(
                [s["part_file"] for s in statements],
                ["paper_part_001.json", "paper_part_001.json", "paper_part_002.json"],
            )
            self.assertEqual([s["part_statement_index"] for s in statements], [0, 1, 0])

    def test_basic_absolute_resolution_with_target_across_parts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Proposition",
                        "author_label": "13",
                        "system_number": "13",
                        "references": [],
                    }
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
                        "references": [
                            {
                                "raw": "Proposition 13",
                                "kind": "absolute",
                                "target": "13",
                            }
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["resolved_type"], "Proposition")
            self.assertEqual(ref["resolution_method"], "absolute_target_registry")

    def test_resolved_internal_reference_adds_used_by_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            used_by = result["statements"][0]["used_by"]

            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["resolved_type"], "Lemma")
            self.assertEqual(ref["resolution_method"], "absolute_target_registry")
            self.assertEqual(ref["resolution_confidence"], "high")
            self.assertEqual(len(used_by), 1)
            self.assertEqual(used_by[0]["statement_index"], 1)
            self.assertEqual(used_by[0]["part_file"], "paper_part_001.json")
            self.assertEqual(used_by[0]["part_statement_index"], 1)
            self.assertEqual(
                used_by[0]["references"],
                [
                    {
                        "raw": "Lemma 1",
                        "kind": "absolute",
                        "resolved_type": "Lemma",
                        "resolution_method": "absolute_target_registry",
                        "resolution_confidence": "high",
                    }
                ],
            )
            self.assertEqual(result["statements"][1]["used_by"], [])

    def test_used_by_groups_multiple_references_from_same_source_statement(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": "1"},
                            {
                                "raw": "the proof of Lemma 1",
                                "kind": "absolute",
                                "target": None,
                            },
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            used_by = result["statements"][0]["used_by"]

            self.assertEqual(len(used_by), 1)
            self.assertEqual(used_by[0]["statement_index"], 1)
            self.assertEqual(
                [ref["raw"] for ref in used_by[0]["references"]],
                ["Lemma 1", "the proof of Lemma 1"],
            )

    def test_unresolved_and_external_citation_references_do_not_add_used_by_links(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [
                            {"raw": "Proposition 9", "kind": "absolute", "target": "9"},
                            {
                                "raw": "[AB16, Thm. 1.6]",
                                "kind": "semantic",
                                "citation": "[AB16]",
                                "target": None,
                                "resolved_index": 0,
                            },
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)

            self.assertEqual(result["statements"][0]["used_by"], [])
            self.assertEqual(result["statements"][1]["used_by"], [])

    def test_all_statements_get_empty_used_by_when_no_reverse_links_exist(self) -> None:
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
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [],
                    },
                ],
            )

            result = resolve_directory(input_dir)

            self.assertEqual(
                [statement["used_by"] for statement in result["statements"]], [[], []]
            )

    def test_target_precedence_over_raw_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Proposition",
                        "author_label": "13",
                        "system_number": "13",
                        "references": [],
                    },
                    {
                        "type": "Proposition",
                        "author_label": "15",
                        "system_number": "15",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "99",
                        "system_number": "99",
                        "references": [
                            {
                                "raw": "Proposition 15",
                                "kind": "absolute",
                                "target": "13",
                            }
                        ],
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
                    {
                        "type": "Theorem",
                        "author_label": "29",
                        "system_number": "29",
                        "references": [],
                    },
                    {
                        "type": "Corollary",
                        "author_label": "30",
                        "system_number": "30",
                        "references": [
                            {
                                "raw": "The proof of Theorem 29",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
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
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
                        ],
                    },
                    {
                        "type": "Proposition",
                        "author_label": "3",
                        "system_number": "3",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
                        ],
                    },
                    {
                        "type": "Corollary",
                        "author_label": "4",
                        "system_number": "4",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
                        ],
                    },
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            refs = [
                result["statements"][1]["references"][0],
                result["statements"][2]["references"][0],
                result["statements"][3]["references"][0],
            ]
            self.assertEqual(refs[0]["resolved_index"], 0)
            self.assertIsNone(refs[1]["resolved_index"])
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
                        "references": [
                            {"raw": "Eq. (2.1)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertIsNone(ref["resolved_index"])
            self.assertIsNone(ref["resolved_type"])

    def test_unresolved_absolute_reference_records_not_found_counter(self) -> None:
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
                        "references": [
                            {
                                "raw": "Proposition 9",
                                "kind": "absolute",
                                "target": "9",
                            }
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertIsNone(ref["resolved_index"])
            self.assertIsNone(ref["resolved_type"])
            self.assertEqual(ref["resolution_method"], "absolute_not_found")
            self.assertEqual(
                result["summary"]["unresolved_resolution_method_counts"][
                    "absolute_not_found"
                ],
                1,
            )

    def test_absolute_abbreviation_parses_and_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Theorem",
                        "author_label": "1.6",
                        "system_number": "1.6",
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [
                            {"raw": "Thm. 1.6", "kind": "absolute", "target": None}
                        ],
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
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["citation_statement_type"], "theorem")
            self.assertEqual(ref["citation_statement_number"], "1.6")
            self.assertEqual(ref["analysis_status"], "citation")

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
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertNotIn("citation_statement_type", ref)
            self.assertNotIn("citation_statement_number", ref)

    def test_semantic_with_citation_but_without_statement_mention_is_not_tagged(
        self,
    ) -> None:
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
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertNotIn("citation_statement_type", ref)
            self.assertNotIn("citation_statement_number", ref)
            self.assertTrue(ref["citation_reference"])
            self.assertEqual(ref["citation_items"], ["Fixture34"])
            self.assertEqual(ref["analysis_status"], "citation")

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
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertNotIn("citation_statement_type", ref)
            self.assertNotIn("citation_statement_number", ref)

    def test_semantic_citation_with_internal_statement_number_still_parses(
        self,
    ) -> None:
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
                    }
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
                        "references": [
                            {"raw": "(2.1)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertTrue(ref["equation_reference"])
            self.assertEqual(ref["equation_labels"], ["2.1"])
            self.assertIsNone(ref["resolved_index"])
            self.assertEqual(ref["analysis_status"], "failure")

    def test_equation_suffix_style_extracts_core_label(self) -> None:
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
                        "references": [
                            {"raw": "(4.4)(i)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertTrue(ref["equation_reference"])
            self.assertEqual(ref["equation_labels"], ["4.4"])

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
                        "references": [
                            {"raw": "[2, 4]", "kind": "absolute", "target": None}
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertTrue(ref["citation_reference"])
            self.assertEqual(ref["citation_items"], ["2", "4"])
            self.assertIsNone(ref["resolved_index"])
            self.assertEqual(ref["analysis_status"], "citation")

    def test_multi_bracket_citation_expands_to_multiple_references(self) -> None:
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
                            {"raw": "[17], [15]", "kind": "absolute", "target": None}
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            refs = result["statements"][0]["references"]
            self.assertEqual(len(refs), 2)
            self.assertTrue(refs[0]["derived_from_raw"])
            self.assertEqual(refs[0]["derived_citation_item"], "17")
            self.assertEqual(refs[1]["derived_citation_item"], "15")
            self.assertEqual(refs[0]["analysis_status"], "citation")
            self.assertEqual(refs[1]["analysis_status"], "citation")

    def test_assumption_range_resolves_to_multiple_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Assumption",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                    {
                        "type": "Assumption",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [],
                    },
                    {
                        "type": "Assumption",
                        "author_label": "3",
                        "system_number": "3",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "10",
                        "system_number": "10",
                        "references": [
                            {
                                "raw": "Assumptions 1-3",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            refs = result["statements"][3]["references"]
            self.assertEqual(len(refs), 3)
            self.assertEqual([ref["resolved_index"] for ref in refs], [0, 1, 2])
            self.assertEqual([ref["target"] for ref in refs], ["1", "2", "3"])
            self.assertTrue(all(ref["raw"] == "Assumptions 1-3" for ref in refs))

    def test_mixed_type_grouped_reference_resolves_multiple_statement_types(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Proposition",
                        "author_label": "4.1",
                        "system_number": "4.1",
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "4.2",
                        "system_number": "4.2",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "10",
                        "system_number": "10",
                        "references": [
                            {
                                "raw": "Proposition 4.1 and Remark 4.2",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            refs = result["statements"][2]["references"]
            self.assertEqual(len(refs), 2)
            self.assertEqual([ref["resolved_index"] for ref in refs], [0, 1])
            self.assertEqual(
                [ref["_parsed_type"] for ref in refs], ["proposition", "remark"]
            )
            self.assertTrue(
                all(ref["raw"] == "Proposition 4.1 and Remark 4.2" for ref in refs)
            )

    def test_grouped_reference_partial_resolution_preserves_resolved_members(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "10",
                        "system_number": "10",
                        "references": [
                            {
                                "raw": "Lemmas 2 and 3",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            refs = result["statements"][1]["references"]
            self.assertEqual(len(refs), 2)
            self.assertEqual(refs[0]["resolved_index"], 0)
            self.assertEqual(refs[0]["target"], "2")
            self.assertIsNone(refs[1]["resolved_index"])
            self.assertEqual(refs[1]["target"], "3")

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
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["citation_statement_type"], "theorem")
            self.assertEqual(ref["citation_statement_number"], "2.10")
            self.assertIsNone(ref["resolved_index"])
            self.assertEqual(ref["analysis_status"], "citation")

    def test_typed_label_normalization_resolves_subitem_forms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "A.2",
                        "system_number": "A.2",
                        "references": [],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "9",
                        "system_number": "9",
                        "references": [
                            {"raw": "Lemma A.2 (i)", "kind": "absolute", "target": None}
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["analysis_status"], "success")

    def test_bbox_path_derivation_and_equation_link_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "paperx",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 10, 10],
                            "polygon": [],
                            "content": "Ref statement text alpha beta gamma.",
                        },
                        {
                            "index": 1,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 11, 10, 20],
                            "polygon": [],
                            "content": "$$ x+y=1 \\\\tag{2.1} $$",
                        },
                    ]
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "paperx_part_001.json",
                [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Ref statement text alpha beta gamma.",
                        "equations": [],
                        "references": [
                            {"raw": "(2.1)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertIn("equation_link", ref)
            self.assertEqual(ref["equation_link"]["equation_labels"], ["2.1"])
            self.assertTrue(result["summary"]["bbox_index_loaded"])

    def test_statement_anchor_matching_respects_topk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "papera",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "Anchor statement lorem ipsum alpha beta.",
                        },
                        {
                            "index": 1,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 1, 1, 2],
                            "polygon": [],
                            "content": "Anchor statement lorem ipsum alpha beta.",
                        },
                        {
                            "index": 2,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 2, 1, 3],
                            "polygon": [],
                            "content": "$$ z \\\\tag{2.1} $$",
                        },
                        {
                            "index": 3,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 3, 1, 4],
                            "polygon": [],
                            "content": "Anchor statement lorem ipsum alpha beta.",
                        },
                    ]
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "papera_part_001.json",
                [
                    {
                        "type": "Remark",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Anchor statement lorem ipsum alpha beta.",
                        "equations": [],
                        "references": [
                            {"raw": "(2.1)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir, bbox_anchor_topk=2)
            anchors = result["statements"][0]["references"][0]["equation_link"][
                "statement_anchor_bboxes"
            ]
            self.assertLessEqual(len(anchors), 2)
            self.assertGreaterEqual(len(anchors), 1)

    def test_near_first_bbox_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "papern",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "Referring statement anchor text.",
                        },
                        {
                            "index": 1,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 1, 1, 2],
                            "polygon": [],
                            "content": "$$ a \\\\tag{3.2} $$",
                        },
                    ],
                    [
                        {
                            "index": 0,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "$$ b \\\\tag{3.2} $$",
                        }
                    ],
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "papern_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Referring statement anchor text.",
                        "equations": [],
                        "references": [
                            {"raw": "(3.2)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir, bbox_near_window=5)
            match = result["statements"][0]["references"][0]["equation_link"][
                "equation_bbox_matches"
            ][0]
            self.assertEqual(match["source"], "near_bbox_tag")
            self.assertGreaterEqual(len(match["bbox_refs"]), 1)

    def test_global_bbox_fallback_when_near_misses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "paperg",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "Ref statement for global fallback.",
                        },
                        {
                            "index": 1,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 1, 1, 2],
                            "polygon": [],
                            "content": "filler",
                        },
                    ],
                    [
                        {
                            "index": 0,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "$$ c \\\\tag{4.5} $$",
                        }
                    ],
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "paperg_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Ref statement for global fallback.",
                        "equations": [],
                        "references": [
                            {"raw": "(4.5)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir, bbox_near_window=1)
            match = result["statements"][0]["references"][0]["equation_link"][
                "equation_bbox_matches"
            ][0]
            self.assertEqual(match["source"], "global_bbox_tag")

    def test_parenthesized_bbox_equation_matching_works_without_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "paperp",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "As seen in (2.10), we proceed.",
                        },
                        {
                            "index": 1,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 1, 1, 2],
                            "polygon": [],
                            "content": "$$ f(x)=0 \\; (2.10) $$",
                        },
                    ]
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "paperp_part_001.json",
                [
                    {
                        "type": "Remark",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "As seen in (2.10), we proceed.",
                        "equations": [],
                        "references": [
                            {"raw": "(2.10)", "kind": "absolute", "target": None}
                        ],
                    }
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            match = ref["equation_link"]["equation_bbox_matches"][0]
            self.assertEqual(match["source"], "near_bbox_paren")
            self.assertEqual(match["bbox_refs"][0]["global_block_index"], 1)

    def test_statement_equations_fallback_used_when_bbox_tag_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "paperf",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "Ref statement text.",
                        }
                    ]
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "paperf_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Ref statement text.",
                        "equations": [],
                        "references": [
                            {"raw": "(7.1)", "kind": "absolute", "target": None}
                        ],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "Target theorem statement.",
                        "equations": ["(7.1)"],
                        "references": [],
                    },
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            match = ref["equation_link"]["equation_bbox_matches"][0]
            self.assertEqual(match["source"], "statement_equations_fallback")
            self.assertEqual(ref["resolved_index"], 1)

    def test_bbox_to_statement_association_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "papers",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "Referring statement anchor text.",
                        },
                        {
                            "index": 1,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 1, 1, 2],
                            "polygon": [],
                            "content": "filler words",
                        },
                        {
                            "index": 2,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 2, 1, 3],
                            "polygon": [],
                            "content": "more filler",
                        },
                        {
                            "index": 3,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 3, 1, 4],
                            "polygon": [],
                            "content": "$$ q \\\\tag{2.1} $$",
                        },
                        {
                            "index": 4,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 4, 1, 5],
                            "polygon": [],
                            "content": "Target statement phrase unique omega sigma.",
                        },
                    ]
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "papers_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Referring statement anchor text.",
                        "equations": [],
                        "references": [
                            {"raw": "(2.1)", "kind": "absolute", "target": None}
                        ],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "Target statement phrase unique omega sigma.",
                        "equations": [],
                        "references": [],
                    },
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["equation_link"]["status"], "linked_statement")
            self.assertEqual(ref["resolved_index"], 1)

    def test_bbox_only_when_statement_association_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "paperb",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "Ref anchor.",
                        },
                        {
                            "index": 1,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 1, 1, 2],
                            "polygon": [],
                            "content": "irrelevant filler one",
                        },
                        {
                            "index": 2,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 2, 1, 3],
                            "polygon": [],
                            "content": "irrelevant filler two",
                        },
                        {
                            "index": 3,
                            "label": "formula",
                            "native_label": "display_formula",
                            "bbox_2d": [0, 3, 1, 4],
                            "polygon": [],
                            "content": "$$ p \\\\tag{9.9} $$",
                        },
                        {
                            "index": 4,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 4, 1, 5],
                            "polygon": [],
                            "content": "random unrelated context",
                        },
                        {
                            "index": 5,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 5, 1, 6],
                            "polygon": [],
                            "content": "more unrelated context",
                        },
                    ]
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "paperb_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Ref anchor.",
                        "equations": [],
                        "references": [
                            {"raw": "(9.9)", "kind": "absolute", "target": None}
                        ],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "Completely different theorem words.",
                        "equations": [],
                        "references": [],
                    },
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["equation_link"]["status"], "linked_bbox_only")
            self.assertIsNone(ref["resolved_index"])
            self.assertGreaterEqual(len(ref["equation_link"]["linked_bbox_refs"]), 1)

    def test_multi_label_equation_reference_resolves_all_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, _ = create_paper_with_bbox(
                root,
                "paperm",
                pages=[
                    [
                        {
                            "index": 0,
                            "label": "text",
                            "native_label": "text",
                            "bbox_2d": [0, 0, 1, 1],
                            "polygon": [],
                            "content": "Ref statement.",
                        }
                    ]
                ],
            )
            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "paperm_part_001.json",
                [
                    {
                        "type": "Remark",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Ref statement.",
                        "equations": [],
                        "references": [
                            {"raw": "(3.12)-(3.13)", "kind": "absolute", "target": None}
                        ],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "A theorem with first equation.",
                        "equations": ["(3.12)"],
                        "references": [],
                    },
                    {
                        "type": "Proposition",
                        "author_label": "3",
                        "system_number": "3",
                        "statement": "A proposition with second equation.",
                        "equations": ["(3.13)"],
                        "references": [],
                    },
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir)
            refs = result["statements"][0]["references"]
            self.assertEqual(len(refs), 2)
            self.assertEqual([ref["resolved_index"] for ref in refs], [1, 2])
            self.assertEqual(
                [ref["group_member_raw"] for ref in refs], ["(3.12)", "(3.13)"]
            )
            self.assertTrue(all(ref["raw"] == "(3.12)-(3.13)" for ref in refs))

    def test_missing_bbox_file_degrades_to_statement_equations_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paper_dir = root / "paperz"
            split_dir = paper_dir / "split"
            split_dir.mkdir(parents=True, exist_ok=True)
            source_path = split_dir / "paperz_part_001.md"
            source_path.write_text("dummy", encoding="utf-8")

            input_dir = root / "llm_output" / "GLM-5"
            input_dir.mkdir(parents=True, exist_ok=True)
            write_part_json(
                input_dir,
                "paperz_part_001.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Reference statement.",
                        "equations": [],
                        "references": [
                            {"raw": "(5.1)", "kind": "absolute", "target": None}
                        ],
                    },
                    {
                        "type": "Theorem",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "Theorem with equation 5.1.",
                        "equations": ["(5.1)"],
                        "references": [],
                    },
                ],
                source_file=str(source_path),
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["resolved_index"], 1)
            self.assertFalse(result["summary"]["bbox_index_loaded"])

    def test_semantic_citation_reference_without_locator_is_captured(self) -> None:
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
                                "raw": "Hedlund and Morse [5]",
                                "kind": "semantic",
                                "citation": "[5]",
                                "target": None,
                            }
                        ],
                    }
                ],
            )
            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertTrue(ref["citation_reference"])
            self.assertEqual(ref["citation_items"], ["5"])
            self.assertEqual(ref["analysis_status"], "citation")

    def test_semantic_named_theorem_locator_is_extracted(self) -> None:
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
                                "raw": "Glim counting theorem [Fixture11, 3.6]",
                                "kind": "semantic",
                                "citation": "[Fixture11]",
                                "target": None,
                            }
                        ],
                    }
                ],
            )
            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["citation_items"], ["Fixture11"])
            self.assertEqual(ref["citation_statement_type"], "theorem")
            self.assertEqual(ref["citation_statement_number"], "3.6")
            self.assertEqual(ref["citation_locator"], "3.6")
            self.assertEqual(
                ref["citation_statement_name"], "Glim counting theorem"
            )
            self.assertEqual(ref["analysis_status"], "citation")

    def test_analysis_status_prefers_success_over_citation(self) -> None:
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
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [
                            {"raw": "Theorem 1 [5]", "kind": "absolute", "target": "1"}
                        ],
                    },
                ],
            )
            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["analysis_status"], "success")

    def test_semantic_locator_is_normalized_but_left_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Theorem",
                        "author_label": "1.6",
                        "system_number": "1.6",
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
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
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["citation_items"], ["AB16"])
            self.assertEqual(ref["citation_locator"], "1.6")
            self.assertIsNone(ref.get("resolved_index"))
            self.assertEqual(ref["resolution_method"], "semantic_locator_deferred")
            self.assertEqual(ref["analysis_status"], "citation")

    def test_semantic_citation_command_items_are_normalized(self) -> None:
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
                                "raw": r"See \cite{haka11}",
                                "kind": "semantic",
                                "citation": r"\cite{haka11}",
                                "target": None,
                            }
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["references"][0]
            self.assertEqual(ref["citation_items"], ["haka11"])
            self.assertEqual(ref["analysis_status"], "citation")

    def test_absolute_sub_locator_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "4",
                        "system_number": "4",
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "5",
                        "system_number": "5",
                        "references": [
                            {
                                "raw": "Lemma 4, item iii)",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][1]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)
            self.assertEqual(ref["sub_locator"], "item iii")

    def test_ambiguous_duplicate_absolute_candidates_stay_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    }
                ],
            )
            write_part_json(
                input_dir,
                "paper_part_002.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [],
                    }
                ],
            )
            write_part_json(
                input_dir,
                "paper_part_003.json",
                [
                    {
                        "type": "Remark",
                        "author_label": "3",
                        "system_number": "3",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": None}
                        ],
                    }
                ],
            )
            write_part_json(
                input_dir,
                "paper_part_004.json",
                [
                    {
                        "type": "Definition",
                        "author_label": "4",
                        "system_number": "4",
                        "references": [],
                    }
                ],
            )
            write_part_json(
                input_dir,
                "paper_part_005.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][2]["references"][0]
            self.assertIsNone(ref["resolved_index"])
            self.assertEqual(ref["resolution_method"], "absolute_ambiguous_candidates")
            self.assertTrue(ref["candidate_resolutions"])

    def test_equation_fallback_does_not_override_typed_statement_reference(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Proposition",
                        "author_label": "1.1",
                        "system_number": "1.1",
                        "references": [],
                    },
                    {
                        "type": "Lemma",
                        "author_label": "2",
                        "system_number": "2",
                        "equations": ["1.1"],
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "3",
                        "system_number": "3",
                        "references": [
                            {
                                "raw": "Proposition 1.1, see (1.1)",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][2]["references"][0]
            self.assertEqual(ref["resolved_index"], 0)

    def test_summary_contains_analysis_metrics(self) -> None:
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
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
                        "references": [
                            {"raw": "Theorem 1", "kind": "absolute", "target": "1"},
                            {"raw": "[12]", "kind": "absolute", "target": None},
                            {
                                "raw": "the previous proof",
                                "kind": "relative",
                                "target": None,
                            },
                        ],
                    },
                ],
            )
            result = resolve_directory(input_dir)
            summary = result["summary"]
            self.assertEqual(summary["analysis_success_total"], 1)
            self.assertEqual(summary["analysis_citation_total"], 1)
            self.assertEqual(summary["analysis_failure_total"], 1)
            self.assertIn("analysis_by_kind", summary)
            self.assertEqual(summary["analysis_by_kind"]["relative"]["failure"], 1)

    def test_non_dict_and_unknown_kind_references_are_rejected_at_boundary(
        self,
    ) -> None:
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
                            "free-form reference note",
                            {"raw": "unclassified reference", "kind": 7},
                        ],
                    }
                ],
            )

            with self.assertRaises(ValueError):
                resolve_directory(input_dir)

    def test_programmatic_references_extract_absolute_from_proof(self) -> None:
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
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "A remark.",
                        "proof": "By Theorem 1 we conclude.",
                        "references": [],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            statement = result["statements"][1]
            self.assertEqual(len(statement["programmatic_references"]), 1)
            ref = statement["programmatic_references"][0]
            self.assertEqual(ref["raw"], "Theorem 1")
            self.assertEqual(ref["source_field"], "proof")
            self.assertEqual(ref["parsed_statement_type"], "theorem")
            self.assertEqual(ref["parsed_statement_number"], "1")
            self.assertEqual(statement["reference_audit"]["programmatic_only_total"], 1)

    def test_programmatic_references_extract_equation_and_suppress_self_equation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Statement.",
                        "proof": "See (2.3) for the estimate.",
                        "equations": [],
                        "references": [],
                    },
                    {
                        "type": "Lemma",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "Statement with self equation.",
                        "proof": "By (1.1) we conclude.",
                        "equations": ["1.1"],
                        "references": [],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            first = result["statements"][0]
            self.assertEqual(
                first["programmatic_references"][0]["equation_labels"], ["2.3"]
            )
            self.assertEqual(first["reference_audit"]["programmatic_only_total"], 1)
            second = result["statements"][1]
            self.assertEqual(second["programmatic_references"], [])
            self.assertEqual(
                second["reference_audit"]["programmatic_reference_total"], 0
            )

    def test_programmatic_references_extract_semantic_locator(self) -> None:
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
                        "statement": "Remark.",
                        "proof": "By Glim counting theorem [Fixture11, 3.6] we conclude.",
                        "references": [],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["programmatic_references"][0]
            self.assertEqual(ref["citation_statement_type"], "theorem")
            self.assertEqual(ref["citation_statement_number"], "3.6")
            self.assertEqual(ref["citation_items"], ["Fixture11"])
            self.assertEqual(
                result["statements"][0]["reference_audit"]["programmatic_only_total"], 1
            )

    def test_programmatic_references_extract_grouped_assumption_range(self) -> None:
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
                        "statement": "Remark.",
                        "proof": "Under Assumptions 1-3 and Theorems 2.1 and 2.2 we conclude.",
                        "references": [],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            identities = []
            for ref in result["statements"][0]["programmatic_references"]:
                identities.extend(ref.get("comparison_identities", []))
            signatures = sorted(identity["signature"] for identity in identities)
            self.assertEqual(
                signatures,
                [
                    "statement:assumption|1",
                    "statement:assumption|2",
                    "statement:assumption|3",
                    "statement:theorem|2.1",
                    "statement:theorem|2.2",
                ],
            )

    def test_programmatic_references_extract_appendix_equation_mentions(self) -> None:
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
                        "statement": "Remark.",
                        "proof": "System (2.1) follows from (B.6) and (B.7).",
                        "references": [],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            refs = result["statements"][0]["programmatic_references"]
            labels = sorted(
                {label for ref in refs for label in ref.get("equation_labels", [])}
            )
            self.assertEqual(labels, ["2.1", "b.6", "b.7"])

    def test_programmatic_references_extract_citation_local_locator(self) -> None:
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
                        "statement": "Remark.",
                        "proof": "See [15, Theorem 6].",
                        "references": [],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            ref = result["statements"][0]["programmatic_references"][0]
            self.assertEqual(ref["citation_statement_type"], "theorem")
            self.assertEqual(ref["citation_statement_number"], "6")
            self.assertEqual(ref["citation_items"], ["15"])

    def test_programmatic_references_reject_prose_polluted_semantic_locator(
        self,
    ) -> None:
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
                        "statement": "Remark.",
                        "proof": "By [HK19, computation, Corollary 5.7] we conclude.",
                        "references": [],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            self.assertEqual(result["statements"][0]["programmatic_references"], [])

    def test_reference_audit_exact_and_mismatch_buckets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "Remark.",
                        "proof": "By Lemma 1 we conclude.",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
                        ],
                    },
                    {
                        "type": "Remark",
                        "author_label": "3",
                        "system_number": "3",
                        "statement": "Remark.",
                        "proof": "By Lemma 3.20 we conclude.",
                        "references": [
                            {"raw": "Lemma 3.21", "kind": "absolute", "target": "3.21"}
                        ],
                    },
                    {
                        "type": "Remark",
                        "author_label": "4",
                        "system_number": "4",
                        "statement": "Remark.",
                        "proof": "By Lemma 2.1 we conclude.",
                        "references": [
                            {
                                "raw": "Definition 2.1",
                                "kind": "absolute",
                                "target": "2.1",
                            }
                        ],
                    },
                    {
                        "type": "Remark",
                        "author_label": "5",
                        "system_number": "5",
                        "statement": "Remark.",
                        "proof": "No reference in text.",
                        "references": [
                            {"raw": "Theorem 8", "kind": "absolute", "target": "8"}
                        ],
                    },
                    {
                        "type": "Remark",
                        "author_label": "6",
                        "system_number": "6",
                        "statement": "Remark.",
                        "proof": "By Theorem 9 we conclude.",
                        "references": [],
                    },
                ],
            )

            result = resolve_directory(input_dir)

            exact = result["statements"][1]["reference_audit"]
            self.assertEqual(exact["exact_match_total"], 1)

            wrong_locator = result["statements"][2]["reference_audit"]
            self.assertEqual(wrong_locator["same_type_wrong_locator_total"], 1)
            self.assertEqual(
                wrong_locator["mismatches"][0]["issue_type"], "same_type_wrong_locator"
            )
            self.assertEqual(
                wrong_locator["mismatches"][0]["structured_identity"],
                "statement:lemma|3.21",
            )
            self.assertEqual(
                wrong_locator["mismatches"][0]["programmatic_identity"],
                "statement:lemma|3.20",
            )
            self.assertEqual(wrong_locator["mismatches"][0]["match_confidence"], "high")
            self.assertGreater(
                wrong_locator["mismatches"][0]["match_score"]["composite"], 88.0
            )

            wrong_type = result["statements"][3]["reference_audit"]
            self.assertEqual(wrong_type["same_locator_wrong_type_total"], 1)
            self.assertEqual(
                wrong_type["mismatches"][0]["issue_type"], "same_locator_wrong_type"
            )
            self.assertEqual(
                wrong_type["mismatches"][0]["structured_identity"],
                "statement:definition|2.1",
            )
            self.assertEqual(
                wrong_type["mismatches"][0]["programmatic_identity"],
                "statement:lemma|2.1",
            )

            structured_only = result["statements"][4]["reference_audit"]
            self.assertEqual(structured_only["structured_only_total"], 1)
            self.assertEqual(
                structured_only["mismatches"][0]["issue_type"], "structured_only"
            )

            programmatic_only = result["statements"][5]["reference_audit"]
            self.assertEqual(programmatic_only["programmatic_only_total"], 1)
            self.assertEqual(
                programmatic_only["mismatches"][0]["issue_type"], "programmatic_only"
            )

    def test_summary_contains_programmatic_audit_totals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp)
            write_part_json(
                input_dir,
                "paper_part_001.json",
                [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "references": [],
                    },
                    {
                        "type": "Remark",
                        "author_label": "2",
                        "system_number": "2",
                        "statement": "Remark.",
                        "proof": "By Lemma 1 we conclude.",
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
                        ],
                    },
                    {
                        "type": "Remark",
                        "author_label": "3",
                        "system_number": "3",
                        "statement": "Remark.",
                        "proof": "By Lemma 3.20 we conclude.",
                        "references": [
                            {"raw": "Lemma 3.21", "kind": "absolute", "target": "3.21"}
                        ],
                    },
                    {
                        "type": "Remark",
                        "author_label": "4",
                        "system_number": "4",
                        "statement": "Remark.",
                        "proof": "By Theorem 9 we conclude.",
                        "references": [],
                    },
                ],
            )

            result = resolve_directory(input_dir)
            summary = result["summary"]
            self.assertEqual(summary["programmatic_reference_total"], 3)
            self.assertEqual(summary["structured_comparable_reference_total"], 2)
            self.assertEqual(summary["exact_match_total"], 1)
            self.assertEqual(summary["same_type_wrong_locator_total"], 1)
            self.assertEqual(summary["same_locator_wrong_type_total"], 0)
            self.assertEqual(summary["ambiguous_total"], 0)
            self.assertEqual(summary["structured_only_total"], 0)
            self.assertEqual(summary["programmatic_only_total"], 1)

    def test_reference_audit_reports_ambiguous_near_matches(self) -> None:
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
                        "statement": "Remark.",
                        "proof": "By Theorem 3.20 and Theorem 4.20 we conclude.",
                        "references": [
                            {
                                "raw": "Theorem 3.21",
                                "kind": "absolute",
                                "target": "3.21",
                            },
                            {
                                "raw": "Theorem 5.20",
                                "kind": "absolute",
                                "target": "5.20",
                            },
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            audit = result["statements"][0]["reference_audit"]
            self.assertEqual(audit["same_type_wrong_locator_total"], 1)
            self.assertEqual(audit["ambiguous_total"], 1)
            self.assertEqual(audit["structured_only_total"], 0)
            self.assertEqual(audit["programmatic_only_total"], 0)
            ambiguous = [
                item
                for item in audit["mismatches"]
                if item["issue_type"] == "ambiguous"
            ]
            self.assertEqual(len(ambiguous), 1)
            self.assertEqual(
                ambiguous[0]["structured_identities"], ["statement:theorem|5.20"]
            )
            self.assertEqual(
                ambiguous[0]["programmatic_identities"], ["statement:theorem|4.20"]
            )

    def test_reference_audit_semantic_locator_requires_matching_citation_items(
        self,
    ) -> None:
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
                        "statement": "Remark.",
                        "proof": "By Glim counting theorem [Fixture11, 3.20] we conclude.",
                        "references": [
                            {
                                "raw": "Synthetic Amber-Violet counting theorem [Other24, 3.21]",
                                "kind": "semantic",
                                "citation": "[Other24]",
                                "target": None,
                            }
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            audit = result["statements"][0]["reference_audit"]
            self.assertEqual(audit["same_type_wrong_locator_total"], 0)
            self.assertEqual(audit["ambiguous_total"], 0)
            self.assertEqual(audit["structured_only_total"], 1)
            self.assertEqual(audit["programmatic_only_total"], 1)

    def test_reference_audit_equation_fuzzy_matching_and_ambiguity(self) -> None:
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
                        "statement": "Remark.",
                        "proof": "See (3.20) and (4.20).",
                        "references": [
                            {"raw": "(3.21)", "kind": "absolute", "target": None},
                            {"raw": "(5.20)", "kind": "absolute", "target": None},
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            audit = result["statements"][0]["reference_audit"]
            self.assertEqual(audit["same_type_wrong_locator_total"], 1)
            self.assertEqual(audit["ambiguous_total"], 1)

    def test_reference_audit_grouped_structured_reference_matches_atomic_mentions(
        self,
    ) -> None:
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
                        "statement": "Remark.",
                        "proof": "By Proposition 4.1 and Remark 4.2 we conclude.",
                        "references": [
                            {
                                "raw": "Proposition 4.1 and Remark 4.2",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            audit = result["statements"][0]["reference_audit"]
            self.assertEqual(audit["exact_match_total"], 2)
            self.assertEqual(audit["same_type_wrong_locator_total"], 0)
            self.assertEqual(audit["structured_only_total"], 0)
            self.assertEqual(audit["programmatic_only_total"], 0)

    def test_reference_audit_grouped_reference_reports_wrong_member_individually(
        self,
    ) -> None:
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
                        "statement": "Remark.",
                        "proof": "By Proposition 4.1 and Remark 3.20 we conclude.",
                        "references": [
                            {
                                "raw": "Proposition 4.1 and Remark 3.21",
                                "kind": "absolute",
                                "target": None,
                            }
                        ],
                    }
                ],
            )

            result = resolve_directory(input_dir)
            audit = result["statements"][0]["reference_audit"]
            self.assertEqual(audit["exact_match_total"], 1)
            self.assertEqual(audit["same_type_wrong_locator_total"], 1)
            self.assertEqual(audit["structured_only_total"], 0)
            self.assertEqual(audit["programmatic_only_total"], 0)
            wrong_locator = [
                item
                for item in audit["mismatches"]
                if item["issue_type"] == "same_type_wrong_locator"
            ]
            self.assertEqual(len(wrong_locator), 1)
            self.assertEqual(
                wrong_locator[0]["structured_identity"], "statement:remark|3.21"
            )
            self.assertEqual(
                wrong_locator[0]["programmatic_identity"], "statement:remark|3.20"
            )

    def test_locator_similarity_scoring(self) -> None:
        exact = locator_similarity("3.20", "3.20")
        one_digit = locator_similarity("3.21", "3.20")
        top_level_change = locator_similarity("5.20", "4.20")
        different_segment_count = locator_similarity("4.3", "4.10")
        appendix = locator_similarity("A.3", "A.4")

        self.assertGreater(exact["composite"], one_digit["composite"])
        self.assertTrue(one_digit["single_segment_numeric_typo"])
        self.assertGreaterEqual(one_digit["effective_edit_ratio"], 82.0)
        self.assertLess(top_level_change["composite"], one_digit["composite"])
        self.assertTrue(different_segment_count["segment_count_match"])
        self.assertLess(
            different_segment_count["composite"], top_level_change["composite"]
        )
        self.assertTrue(appendix["single_segment_numeric_typo"])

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
                json.dumps({"response": "invalid"}), encoding="utf-8"
            )

            result = resolve_directory(input_dir)
            self.assertEqual(len(result["statements"]), 2)
            self.assertEqual(result["summary"]["parts_processed"], 1)
            self.assertEqual(result["summary"]["parts_skipped"], 1)
            self.assertEqual(result["summary"]["references_total"], 0)


if __name__ == "__main__":
    unittest.main()
