import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.references.equations import (
    _associate_bbox_to_statement,
    _build_anchor_candidates,
    _dedupe_bbox_refs,
    _link_equation_reference,
    _match_equation_label_to_bboxes,
    load_bbox_index,
    require_document_bbox_index,
)
from doc_processing.references.context import ResolutionContext
from doc_processing.references.stats import ResolutionStats
from doc_processing.layout.bbox_index import (
    BboxIndex,
    build_bbox_index as build_canonical_bbox_index,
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


def make_bbox_index() -> BboxIndex:
    return build_canonical_bbox_index(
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
        mode="document",
        norm_mode="statement",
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

    def test_require_document_bbox_index_accepts_document_mode(self) -> None:
        document_index = make_bbox_index()

        self.assertIs(require_document_bbox_index(document_index), document_index)

    def test_reference_bbox_consumers_reject_page_local_indexes(self) -> None:
        bbox_index = build_canonical_bbox_index(
            "paper-1",
            [
                [
                    canonical_ocr_block(
                        "Theorem 1. Let x = y.",
                        index=0,
                        native_label="paragraph",
                    )
                ],
                [
                    canonical_ocr_block(
                        "\\tag{2.1} x = y",
                        index=1,
                        label="formula",
                        native_label="equation",
                        bbox_2d=[0, 100, 100, 200],
                        polygon=[[0, 100], [100, 100], [100, 200], [0, 200]],
                    )
                ],
            ],
            mode="page_local",
            page_index=1,
            norm_mode="statement",
        )
        self.assertIsNotNone(bbox_index)
        assert bbox_index is not None
        self.assertEqual(bbox_index["mode"], "page_local")

        with self.assertRaisesRegex(
            ValueError,
            "requires a document bbox index.*page_local",
        ):
            _build_anchor_candidates("Theorem 1. Let x = y.", bbox_index, topk=2)

        with self.assertRaisesRegex(
            ValueError,
            "requires a document bbox index.*page_local",
        ):
            _match_equation_label_to_bboxes(
                "2.1",
                bbox_index,
                anchor_global_index=0,
                near_window=2,
                global_fallback=True,
            )

        with self.assertRaisesRegex(
            ValueError,
            "requires a document bbox index.*page_local",
        ):
            _associate_bbox_to_statement(
                {"global_block_index": 1},
                referring_statement_index=0,
                statements=[{"index": 0, "statement": "Theorem 1. Let x = y."}],
                statement_norms={0: "theorem 1 let x y"},
                bbox_index=bbox_index,
            )

    def test_link_equation_reference_uses_statement_registry_fallback(self) -> None:
        stats = ResolutionStats()
        context = ResolutionContext(
            statements=[{"index": 0, "statement": "Anchor statement"}],
            statement_by_index={0: {"index": 0, "statement": "Anchor statement"}},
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
