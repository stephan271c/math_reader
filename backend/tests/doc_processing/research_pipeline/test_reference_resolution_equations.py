import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from doc_processing.references.equations import (
    _bbox_owner_candidates,
    _build_anchor_candidates,
    _dedupe_bbox_refs,
    _link_equation_reference,
    _match_equation_label_to_bboxes,
    _statement_anchor_candidates,
    load_bbox_index,
    prepare_statement_ocr_ownership,
)
from doc_processing.references.context import (
    ResolutionContext,
    StatementIdentityIndexes,
)
from doc_processing.references.stats import ResolutionStats
from doc_processing.references.resolver import build_equation_statement_registry
from doc_processing.layout.artifacts.bbox_index import (
    DocumentBboxIndex,
    build_document_statement_bbox_index,
)
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload


def _write_processed_bbox_fixture(
    tmp_path: Path,
    payload: object,
) -> tuple[Path, Path]:
    paper_dir = tmp_path / "paper-1"
    split_dir = paper_dir / "split"
    split_dir.mkdir(parents=True)
    source_file = split_dir / "paper-1_part_001.json"
    source_file.write_text("{}", encoding="utf-8")

    bbox_file = paper_dir / "paper-1.json"
    bbox_file.write_text(json.dumps(payload), encoding="utf-8")
    return source_file, bbox_file


def make_bbox_index() -> DocumentBboxIndex:
    return build_document_statement_bbox_index(
        "paper-1",
        [
            [
                canonical_ocr_block(
                    "Theorem 1. Let x = y.",
                    index=0,
                    native_label="paragraph",
                ),
                canonical_ocr_block(
                    "\\tag{2.1} x = y",
                    index=1,
                    label="formula",
                    native_label="equation",
                    bbox_2d=[0, 100, 100, 200],
                    polygon=[[0, 100], [100, 100], [100, 200], [0, 200]],
                ),
            ]
        ],
    )


class ReferenceResolutionEquationsTests(unittest.TestCase):
    def test_load_bbox_index_accepts_canonical_processed_artifact_file(self) -> None:
        payload = [
            [
                canonical_ocr_block(
                    "Theorem 1. Let x = y.",
                    native_label="paragraph",
                ),
                canonical_ocr_block(
                    "\\tag{2.1} x = y",
                    index=1,
                    label="formula",
                    native_label="equation",
                    bbox_2d=[0, 100, 100, 200],
                    polygon=[[0, 100], [100, 100], [100, 200], [0, 200]],
                ),
            ]
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            source_file, bbox_file = _write_processed_bbox_fixture(
                Path(tmpdir),
                payload,
            )

            index = load_bbox_index([str(source_file)])

        self.assertIsNotNone(index)
        assert index is not None
        self.assertEqual(index["paper_id"], "paper-1")
        self.assertEqual(index["bbox_file"], str(bbox_file))
        self.assertEqual(index["mode"], "document")
        self.assertEqual(index["tag_to_blocks"], {"2.1": [1]})
        self.assertEqual(
            [block["content"] for block in index["blocks"]],
            ["Theorem 1. Let x = y.", "\\tag{2.1} x = y"],
        )

    def test_load_bbox_index_accepts_cwd_relative_source_file(self) -> None:
        payload = [
            [
                canonical_ocr_block(
                    "Theorem 1. Let x = y.",
                    native_label="paragraph",
                ),
                canonical_ocr_block(
                    "\\tag{2.1} x = y",
                    index=1,
                    label="formula",
                    native_label="equation",
                    bbox_2d=[0, 100, 100, 200],
                    polygon=[[0, 100], [100, 100], [100, 200], [0, 200]],
                ),
            ]
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source_file, bbox_file = _write_processed_bbox_fixture(root, payload)
            relative_source_file = source_file.relative_to(root)
            previous_cwd = Path.cwd()

            try:
                os.chdir(root)
                index = load_bbox_index([str(relative_source_file)])
                self.assertIsNotNone(index)
                assert index is not None
                self.assertEqual(index["paper_id"], "paper-1")
                self.assertEqual(Path(index["bbox_file"]).resolve(), bbox_file)
                self.assertEqual(index["tag_to_blocks"], {"2.1": [1]})
            finally:
                os.chdir(previous_cwd)

    def test_load_bbox_index_rejects_legacy_and_malformed_artifact_files(
        self,
    ) -> None:
        for payload in (
            {"pages": canonical_ocr_payload("wrapped OCR")},
            [[{"content": "missing required GLM-OCR block fields"}]],
        ):
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmpdir:
                    source_file, _bbox_file = _write_processed_bbox_fixture(
                        Path(tmpdir),
                        payload,
                    )

                    index = load_bbox_index([str(source_file)])

                self.assertIsNone(index)

    def test_build_anchor_candidates_finds_statement_span(self) -> None:
        candidates = _build_anchor_candidates(
            "Theorem 1. Let x = y.", make_bbox_index(), topk=2
        )

        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["anchor_global_block_index"], 0)

    def test_statement_markdown_span_bypasses_fuzzy_anchor_search(self) -> None:
        first = "Theorem 1. Let x = y."
        second = "This is its conclusion."
        markdown = f"{first}\n\n{second}\n\n\\tag{{2.1}} x = y"
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block(first, index=0),
                    canonical_ocr_block(second, index=1),
                    canonical_ocr_block(
                        r"\tag{2.1} x = y",
                        index=2,
                        label="formula",
                        native_label="equation",
                    ),
                ]
            ],
            markdown_text=markdown,
        )
        statement = {
            "index": 0,
            "statement": "TeX-enriched text that is not in the OCR blocks.",
            "markdown_start_offset": 0,
            "markdown_end_offset": len(first) + 2 + len(second),
        }
        context = ResolutionContext(
            statements=[statement],  # type: ignore[arg-type]
            statement_by_index={0: statement},  # type: ignore[dict-item]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "tex enriched text that is not in the ocr blocks"},
        )

        with patch(
            "doc_processing.references.equations._build_anchor_candidates",
            side_effect=AssertionError("fuzzy search must not run"),
        ):
            candidates = _statement_anchor_candidates(statement, context, topk=3)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["anchor_source"], "markdown_block_span")
        self.assertEqual(candidates[0]["start_global_block_index"], 0)
        self.assertEqual(candidates[0]["end_global_block_index"], 1)
        self.assertIsNone(candidates[0]["match_score"])

    def test_unlocated_statement_fuzzy_anchor_is_scoped_to_known_page(self) -> None:
        statement_text = "Theorem 1. Let x = y."
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [canonical_ocr_block(statement_text, index=0)],
                [canonical_ocr_block(statement_text, index=0)],
            ],
        )
        statement = {
            "index": 0,
            "statement": statement_text,
            "pdf_regions": [{"page_index": 1}],
        }
        context = ResolutionContext(
            statements=[statement],  # type: ignore[arg-type]
            statement_by_index={0: statement},  # type: ignore[dict-item]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "theorem 1 let x y"},
        )

        candidates = _statement_anchor_candidates(statement, context, topk=3)

        self.assertTrue(candidates)
        self.assertEqual({candidate["page_index"] for candidate in candidates}, {1})

    def test_statement_ocr_ownership_is_prepared_in_both_directions_once(
        self,
    ) -> None:
        bbox_index = make_bbox_index()
        statements = [
            {
                "index": 0,
                "statement": "Theorem 1. Let x = y.",
                "pdf_regions": [{"global_block_index": 0}],
            },
            {
                "index": 1,
                "statement": "Equation owner.",
                "pdf_regions": [{"global_block_index": 1}],
            },
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={0: statements[0], 1: statements[1]},  # type: ignore[dict-item]
            statement_identities=StatementIdentityIndexes(
                author_labels={},
                system_numbers={},
            ),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "theorem 1 let x y", 1: "equation owner"},
        )

        prepare_statement_ocr_ownership(context)
        positions_by_statement = context.statement_block_positions
        owners_by_position = context.block_statement_owners
        prepare_statement_ocr_ownership(context)

        self.assertEqual(
            context.statement_block_positions,
            {0: frozenset({0}), 1: frozenset({1})},
        )
        self.assertEqual(context.block_statement_owners, {0: (0,), 1: (1,)})
        self.assertIs(context.statement_block_positions, positions_by_statement)
        self.assertIs(context.block_statement_owners, owners_by_position)
        self.assertTrue(context.bbox_ownership_prepared)
        self.assertEqual(
            _bbox_owner_candidates(
                [{"global_block_index": 1}],
                context=context,
            ),
            [1],
        )

    def test_match_equation_label_to_bboxes_prefers_near_then_global(self) -> None:
        bbox_index = make_bbox_index()

        near_source, near_refs = _match_equation_label_to_bboxes(
            "2.1",
            bbox_index,
            anchor_global_index=0,
            near_window=2,
            global_fallback=True,
        )
        global_source, global_refs = _match_equation_label_to_bboxes(
            "2.1",
            bbox_index,
            anchor_global_index=99,
            near_window=1,
            global_fallback=True,
        )

        self.assertEqual(near_source, "near_bbox_tag")
        self.assertEqual(len(near_refs), 1)
        self.assertEqual(global_source, "global_bbox_tag")
        self.assertEqual(len(global_refs), 1)

    def test_link_equation_reference_uses_statement_registry_fallback(self) -> None:
        stats = ResolutionStats()
        context = ResolutionContext(
            statements=[{"index": 0, "statement": "Anchor statement"}],
            statement_by_index={0: {"index": 0, "statement": "Anchor statement"}},
            statement_identities=StatementIdentityIndexes(
                author_labels={},
                system_numbers={},
            ),
            equation_statement_registry={"2.1": [7]},
            bbox_index=None,
            statement_norms={0: "anchor statement"},
        )
        ref = {"equation_labels": ["2.1"]}

        linked = _link_equation_reference(
            ref,
            statement={"index": 0, "statement": "Anchor statement"},
            context=context,
            stats=stats,
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=True,
        )

        self.assertEqual(linked, [7])
        self.assertEqual(ref["equation_link"]["status"], "linked_statement")
        self.assertEqual(
            ref["equation_link"]["equation_bbox_matches"][0]["source"],
            "statement_equations_fallback",
        )
        raw_stats = stats.as_raw_dict()
        self.assertEqual(raw_stats["equation_references_total"], 1)
        self.assertEqual(raw_stats["equation_labels_matched_statement_fallback"], 1)

    def test_dedupe_bbox_refs_removes_duplicate_block_matches(self) -> None:
        refs = [
            {
                "paper_id": "paper-1",
                "page_index": 0,
                "block_index": 1,
                "global_block_index": 1,
                "matched_equation_label": "2.1",
            },
            {
                "paper_id": "paper-1",
                "page_index": 0,
                "block_index": 1,
                "global_block_index": 1,
                "matched_equation_label": "2.1",
            },
        ]

        deduped = _dedupe_bbox_refs(refs)

        self.assertEqual(len(deduped), 1)

    def test_tagged_registry_key_joins_parenthetical_simple_reference(self) -> None:
        statements = [
            {"index": 0, "statement": "Owner", "equations": [r"\tag{4}"]},
            {"index": 1, "statement": "Source", "equations": []},
        ]
        registry = build_equation_statement_registry(statements)  # type: ignore[arg-type]
        self.assertEqual(registry, {"4": [0]})
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry=registry,
            bbox_index=None,
            statement_norms={0: "owner", 1: "source"},
        )
        ref = {"equation_labels": ["(4)"], "raw": "Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statements[1],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=True,
        )

        self.assertEqual(linked, [0])
        self.assertEqual(
            ref["equation_link"]["semantic_resolution"]["method"],
            "exact_statement_equation_registry",
        )

    def test_registry_owner_wins_even_when_bbox_context_cannot_associate(self) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block("unrelated source", index=0),
                    canonical_ocr_block(
                        r"z = 1 \tag{4}",
                        index=1,
                        label="formula",
                        native_label="equation",
                    ),
                ]
            ],
        )
        statements = [
            {"index": 0, "statement": "Owner theorem", "equations": ["4"]},
            {"index": 1, "statement": "unrelated source", "equations": []},
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={"4": [0]},
            bbox_index=bbox_index,
            statement_norms={0: "owner theorem", 1: "unrelated source"},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statements[1],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=True,
        )

        self.assertEqual(linked, [0])
        self.assertEqual(
            ref["equation_link"]["semantic_resolution"]["method"],
            "exact_statement_equation_registry",
        )

    def test_marker_omission_retains_previous_owner_region(self) -> None:
        owner_region = {
            "page_index": 1,
            "bbox_2d": [10.0, 20.0, 200.0, 80.0],
            "coordinate_space": "pdf_page",
        }
        statements = [
            {
                "index": 0,
                "statement": "Previous theorem",
                "equations": ["4"],
                "pdf_regions": [owner_region],
            },
            {"index": 1, "statement": "Source theorem", "equations": []},
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={"4": [0]},
            bbox_index=None,
            statement_norms={0: "previous theorem", 1: "source theorem"},
        )
        ref = {"equation_labels": ["4"], "raw": "the previous Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statements[1],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=True,
        )

        geometry = ref["equation_link"]["geometry_resolution"]
        self.assertEqual(linked, [0])
        self.assertEqual(geometry["exactness"], "owner_region")
        self.assertEqual(geometry["method"], "owner_region_marker_omitted")
        self.assertTrue(geometry["marker_omitted"])

    def test_duplicate_registry_owners_keep_locality_ranked_alternatives(self) -> None:
        statements = [
            {"index": 0, "statement": "Earlier owner", "equations": ["4"]},
            {"index": 3, "statement": "Source", "equations": []},
            {"index": 4, "statement": "Later owner", "equations": ["4"]},
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={"4": [0, 4]},
            bbox_index=None,
            statement_norms={0: "earlier owner", 3: "source", 4: "later owner"},
        )
        ref = {"equation_labels": ["4"], "raw": "the previous Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statements[1],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=True,
        )

        semantic = ref["equation_link"]["semantic_resolution"]
        self.assertEqual(linked, [0])
        self.assertEqual(semantic["alternatives"][0]["owner_statement_index"], 4)
        self.assertNotIn("locality_selected", semantic)
        self.assertNotIn("locality_facts", semantic)

    def test_same_page_duplicate_label_is_filtered_to_trusted_owner_region(
        self,
    ) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block(
                        r"x = 1 \tag{4}",
                        index=0,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 100, 1000, 200],
                    ),
                    canonical_ocr_block(
                        r"z = 2 \tag{4}",
                        index=1,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 500, 1000, 600],
                    ),
                ]
            ],
        )
        owner_region = {
            "page_index": 0,
            "bbox_2d": [0.0, 10.0, 100.0, 20.0],
            "coordinate_space": "pdf_page",
        }
        statements = [
            {
                "index": 0,
                "statement": "Owner theorem",
                "equations": ["4"],
                "pdf_regions": [owner_region],
            },
            {"index": 1, "statement": "Source theorem", "equations": []},
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={"4": [0]},
            bbox_index=bbox_index,
            statement_norms={0: "owner theorem", 1: "source theorem"},
            bbox_page_meta={0: {"width": 100.0, "height": 100.0}},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        _link_equation_reference(
            ref,
            statement=statements[1],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=10,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=True,
        )

        geometry = ref["equation_link"]["geometry_resolution"]
        self.assertEqual(geometry["exactness"], "exact_bbox")
        self.assertEqual(geometry["bbox_refs"][0]["global_block_index"], 0)
        self.assertEqual(geometry["label_occurrence_count"], 1)

    def test_source_region_overlap_is_excluded_from_structural_geometry(self) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block(
                        "Source theorem",
                        index=0,
                        bbox_2d=[0, 0, 1000, 100],
                    ),
                    canonical_ocr_block(
                        r"mention \tag{4}",
                        index=1,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 300, 1000, 400],
                    ),
                    canonical_ocr_block(
                        r"x = 1 \tag{4}",
                        index=2,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 600, 1000, 700],
                    ),
                ]
            ],
        )
        statement = {
            "index": 0,
            "statement": "Source theorem",
            "equations": [],
            "pdf_regions": [
                {
                    "page_index": 0,
                    "bbox_2d": [0.0, 30.0, 100.0, 40.0],
                    "coordinate_space": "pdf_page",
                }
            ],
        }
        context = ResolutionContext(
            statements=[statement],  # type: ignore[list-item]
            statement_by_index={0: statement},  # type: ignore[dict-item]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "source theorem"},
            bbox_page_meta={0: {"width": 100.0, "height": 100.0}},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        _link_equation_reference(
            ref,
            statement=statement,  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=False,
        )

        geometry = ref["equation_link"]["geometry_resolution"]
        self.assertEqual(geometry["bbox_refs"][0]["global_block_index"], 2)
        self.assertNotIn("excluded_source_count", geometry)

    @patch(
        "doc_processing.references.equations._associate_bbox_to_statement",
        return_value=(1, {"composite": 90.0}),
    )
    def test_global_fuzzy_owner_is_retained_as_suggestion(
        self,
        _associate: object,
    ) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block("Source theorem", index=0),
                    canonical_ocr_block("filler", index=1),
                    canonical_ocr_block(
                        r"x = 1 \tag{4}",
                        index=2,
                        label="formula",
                        native_label="equation",
                    ),
                ]
            ],
        )
        statements = [
            {"index": 0, "statement": "Source theorem", "equations": []},
            {"index": 1, "statement": "Possible owner", "equations": []},
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "source theorem", 1: "possible owner"},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statements[0],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=0,
            bbox_global_fallback=True,
            bbox_anchor_topk=1,
            allow_statement_links=True,
        )

        semantic = ref["equation_link"]["semantic_resolution"]
        geometry = ref["equation_link"]["geometry_resolution"]
        self.assertEqual(linked, [])
        self.assertEqual(semantic["status"], "ambiguous")
        self.assertEqual(semantic["alternatives"][0]["owner_statement_index"], 1)
        self.assertEqual(geometry["status"], "suggested")

    def test_text_parenthetical_bbox_is_retained_as_unconfirmed_geometry(self) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block("Source theorem", index=0),
                    canonical_ocr_block(
                        "As noted in (4), x = y in this prose discussion.",
                        index=1,
                        label="text",
                        native_label="text",
                    ),
                ]
            ],
        )
        statement = {"index": 0, "statement": "Source theorem", "equations": []}
        context = ResolutionContext(
            statements=[statement],  # type: ignore[list-item]
            statement_by_index={0: statement},  # type: ignore[dict-item]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "source theorem"},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statement,  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=1,
            allow_statement_links=False,
        )

        link = ref["equation_link"]
        geometry = link["geometry_resolution"]
        self.assertEqual(linked, [])
        self.assertEqual(link["status"], "unresolved")
        self.assertEqual(link["linked_bbox_refs"], [])
        self.assertEqual(geometry["status"], "suggested")
        self.assertEqual(geometry["exactness"], "inferred_bbox")
        self.assertIn("paren_text_mention", geometry["method"])
        self.assertEqual(
            link["equation_bbox_matches"][0]["bbox_refs"][0]["global_block_index"],
            1,
        )

    def test_formula_parenthetical_wins_over_repeated_text_mention(self) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block("Source theorem", index=0),
                    canonical_ocr_block(
                        "We use (4) when x = y in the discussion.",
                        index=1,
                        label="text",
                        native_label="text",
                    ),
                    canonical_ocr_block(
                        "x = y \\quad (4)",
                        index=2,
                        label="formula",
                        native_label="display_formula",
                    ),
                ]
            ],
        )
        statement = {"index": 0, "statement": "Source theorem", "equations": []}
        context = ResolutionContext(
            statements=[statement],  # type: ignore[list-item]
            statement_by_index={0: statement},  # type: ignore[dict-item]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "source theorem"},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        _link_equation_reference(
            ref,
            statement=statement,  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=1,
            allow_statement_links=False,
        )

        geometry = ref["equation_link"]["geometry_resolution"]
        self.assertEqual(geometry["status"], "resolved")
        self.assertEqual(geometry["exactness"], "exact_bbox")
        self.assertEqual(geometry["bbox_refs"][0]["global_block_index"], 2)
        self.assertEqual(geometry["label_occurrence_count"], 2)

    @patch(
        "doc_processing.references.equations._associate_bbox_to_statement",
        return_value=(1, {"composite": 90.0}),
    )
    def test_local_fuzzy_owner_is_retained_as_candidate_only(
        self,
        _associate: object,
    ) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block("Source theorem", index=0),
                    canonical_ocr_block(
                        r"x = 1 \tag{4}",
                        index=1,
                        label="formula",
                        native_label="equation",
                    ),
                ]
            ],
        )
        statements = [
            {"index": 0, "statement": "Source theorem", "equations": []},
            {"index": 1, "statement": "Possible owner", "equations": []},
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "source theorem", 1: "possible owner"},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statements[0],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=1,
            allow_statement_links=True,
        )

        semantic = ref["equation_link"]["semantic_resolution"]
        self.assertEqual(linked, [])
        self.assertEqual(semantic["status"], "ambiguous")
        self.assertEqual(semantic["method"], "fuzzy_ocr_context_owner_suggestion")
        self.assertEqual(semantic["alternatives"][0]["owner_statement_index"], 1)

    def test_formula_region_structurally_confirms_owner_without_registry(self) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block("Source theorem", index=0),
                    canonical_ocr_block(
                        r"x = 1 \tag{4}",
                        index=1,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 300, 1000, 400],
                    ),
                ]
            ],
        )
        owner_region = {
            "page_index": 0,
            "bbox_2d": [0.0, 30.0, 100.0, 40.0],
            "coordinate_space": "pdf_page",
        }
        statements = [
            {"index": 0, "statement": "Source theorem", "equations": []},
            {
                "index": 1,
                "statement": "Structured owner",
                "equations": [],
                "pdf_regions": [owner_region],
            },
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "source theorem", 1: "structured owner"},
            bbox_page_meta={0: {"width": 100.0, "height": 100.0}},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        linked = _link_equation_reference(
            ref,
            statement=statements[0],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=1,
            allow_statement_links=True,
        )

        semantic = ref["equation_link"]["semantic_resolution"]
        self.assertEqual(linked, [1])
        self.assertEqual(semantic["status"], "resolved_owner")
        self.assertEqual(semantic["method"], "ocr_tag_owner_region")

    def test_structural_locality_prefers_preceding_over_closer_future_occurrence(
        self,
    ) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block(
                        r"x = 1 \tag{4}",
                        index=0,
                        label="formula",
                        native_label="equation",
                    ),
                    canonical_ocr_block("filler", index=1),
                    canonical_ocr_block("Source theorem", index=2),
                    canonical_ocr_block(
                        r"z = 2 \tag{4}",
                        index=3,
                        label="formula",
                        native_label="equation",
                    ),
                ]
            ],
        )
        statement = {"index": 0, "statement": "Source theorem", "equations": []}
        context = ResolutionContext(
            statements=[statement],  # type: ignore[list-item]
            statement_by_index={0: statement},  # type: ignore[dict-item]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "source theorem"},
        )
        ref = {"equation_labels": ["4"], "raw": "Equation (4)"}

        _link_equation_reference(
            ref,
            statement=statement,  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=3,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=False,
        )

        geometry = ref["equation_link"]["geometry_resolution"]
        self.assertEqual(geometry["method"], "near_bbox_tag_preceding")
        self.assertEqual(geometry["bbox_refs"][0]["global_block_index"], 0)

    def test_tex_equation_body_locates_untagged_formula_inside_owner_region(
        self,
    ) -> None:
        bbox_index = build_document_statement_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block(
                        "x =",
                        index=0,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 100, 1000, 150],
                    ),
                    canonical_ocr_block(
                        "y",
                        index=1,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 150, 1000, 200],
                    ),
                ]
            ],
        )
        statements = [
            {
                "index": 0,
                "statement": "Owner theorem",
                "equations": [],
                "pdf_regions": [
                    {
                        "page_index": 0,
                        "bbox_2d": [0.0, 10.0, 100.0, 20.0],
                        "coordinate_space": "pdf_page",
                    }
                ],
            },
            {"index": 1, "statement": "Source theorem", "equations": []},
        ]
        context = ResolutionContext(
            statements=statements,  # type: ignore[arg-type]
            statement_by_index={item["index"]: item for item in statements},  # type: ignore[arg-type]
            statement_identities=StatementIdentityIndexes({}, {}),
            equation_statement_registry={},
            bbox_index=bbox_index,
            statement_norms={0: "owner theorem", 1: "source theorem"},
            bbox_page_meta={0: {"width": 100.0, "height": 100.0}},
        )
        ref = {
            "equation_labels": ["4"],
            "raw": "Equation (4)",
            "_tex_equation_target": {
                "target_id": "eq-4",
                "display_label": "4",
                "owner_statement_id": "tex-0",
                "owner_statement_index": 0,
                "content_excerpt": "x = y",
            },
        }

        _link_equation_reference(
            ref,
            statement=statements[1],  # type: ignore[arg-type]
            context=context,
            stats=ResolutionStats(),
            bbox_near_window=5,
            bbox_global_fallback=True,
            bbox_anchor_topk=2,
            allow_statement_links=True,
        )

        geometry = ref["equation_link"]["geometry_resolution"]
        self.assertEqual(geometry["method"], "owner_region_equation_body")
        self.assertEqual(geometry["exactness"], "inferred_bbox")
        self.assertEqual(len(geometry["bbox_refs"]), 2)
