import unittest

from doc_processing.references.equations import (
    _build_anchor_candidates,
    _dedupe_bbox_refs,
    _link_equation_reference,
    _match_equation_label_to_bboxes,
)
from doc_processing.references.resolver import ResolutionContext


def make_bbox_index() -> dict:
    blocks = [
        {
            "paper_id": "paper-1",
            "page_index": 0,
            "block_index": 0,
            "global_block_index": 0,
            "label": "paragraph",
            "native_label": "paragraph",
            "bbox_2d": None,
            "polygon": None,
            "content": "Theorem 1. Let x = y.",
        },
        {
            "paper_id": "paper-1",
            "page_index": 0,
            "block_index": 1,
            "global_block_index": 1,
            "label": "equation",
            "native_label": "equation",
            "bbox_2d": None,
            "polygon": None,
            "content": "\\tag{2.1} x = y",
        },
    ]
    return {
        "paper_id": "paper-1",
        "bbox_file": "paper-1.json",
        "blocks": blocks,
        "tag_to_blocks": {"2.1": [1]},
        "paren_eq_to_blocks": {},
        "page_to_blocks": {0: [0, 1]},
        "block_position_in_page": {0: 0, 1: 1},
    }


class ReferenceResolutionEquationsTests(unittest.TestCase):
    def test_build_anchor_candidates_finds_statement_span(self) -> None:
        candidates = _build_anchor_candidates(
            "Theorem 1. Let x = y.", make_bbox_index(), topk=2
        )

        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["anchor_global_block_index"], 0)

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
        stats = {
            "equation_references_total": 0,
            "equation_references_linked_statement": 0,
            "equation_references_linked_bbox_only": 0,
            "equation_references_unresolved": 0,
            "equation_labels_total": 0,
            "equation_labels_matched_near_bbox": 0,
            "equation_labels_matched_global_bbox": 0,
            "equation_labels_matched_statement_fallback": 0,
            "equation_labels_unmatched": 0,
        }
        context = ResolutionContext(
            statements=[{"index": 0, "statement": "Anchor statement"}],
            registry={},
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
        self.assertEqual(stats["equation_references_total"], 1)
        self.assertEqual(stats["equation_labels_matched_statement_fallback"], 1)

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
