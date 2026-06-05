from __future__ import annotations

from doc_processing.layout.bbox_index import (
    build_bbox_index,
    iter_ocr_page_blocks,
)
from doc_processing.layout.pdf_line_index import normalize_geometry_match_text
from doc_processing.references.equations import (
    build_bbox_index as build_reference_index,
)
from doc_processing.selection.alignment import _bbox_index_for_page


def test_canonical_bbox_index_document_mode_uses_document_positions() -> None:
    payload = {
        "pages": [
            [
                {"content": ""},
                {"index": 7, "content": "Theorem A.", "label": "text"},
                "bad",
            ],
            [
                {
                    "content": "\\tag{2.1} x = y",
                    "label": "equation",
                    "bbox_2d": [1, 2, 3, 4],
                }
            ],
            "not-a-page",
        ]
    }

    index = build_bbox_index("doc-1", payload, mode="document")

    assert index is not None
    assert index["mode"] == "document"
    assert [block["global_block_index"] for block in index["blocks"]] == [0, 1]
    assert [block["block_index"] for block in index["blocks"]] == [7, 0]
    assert [block["page_block_seq"] for block in index["blocks"]] == [1, 0]
    assert index["page_to_blocks"] == {0: [0], 1: [1]}
    assert index["block_position_in_page"] == {0: 0, 1: 0}
    assert index["tag_to_blocks"] == {"2.1": [1]}


def test_canonical_bbox_index_page_local_mode_keeps_local_positions() -> None:
    payload = {
        "pages": [
            [
                {"content": "first"},
                {"content": ""},
                {"content": "second"},
            ],
            [
                {"index": 9, "content": "alpha + beta"},
                {"content": "   "},
                {"index": 11, "content": "gamma"},
            ],
        ]
    }

    index = build_bbox_index(
        "doc-1",
        payload,
        mode="page_local",
        page_index=1,
        norm_mode="geometry",
    )

    assert index is not None
    assert index["mode"] == "page_local"
    assert len(index["blocks"]) == 2
    assert [block["global_block_index"] for block in index["blocks"]] == [2, 3]
    assert [block["block_index"] for block in index["blocks"]] == [9, 11]
    assert index["page_to_blocks"] == {1: [0, 1]}
    assert index["block_position_in_page"] == {2: 0, 3: 1}
    assert index["blocks"][0]["norm"] == normalize_geometry_match_text("alpha + beta")


def test_canonical_bbox_index_page_local_empty_and_invalid_pages() -> None:
    payload = {"pages": [[{"content": "retained"}], "not-a-page"]}

    empty_index = build_bbox_index(
        "doc-1",
        payload,
        mode="page_local",
        page_index=3,
        norm_mode="geometry",
    )
    invalid_index = build_bbox_index(
        "doc-1",
        payload,
        mode="page_local",
        page_index=1,
        norm_mode="geometry",
    )

    assert empty_index is not None
    assert empty_index["blocks"] == []
    assert empty_index["page_to_blocks"] == {3: []}
    assert empty_index["mode"] == "page_local"
    assert invalid_index is None


def test_iter_ocr_page_blocks_exposes_canonical_payload_assumptions() -> None:
    payload = [
        [
            {"content": "  "},
            {"content": "kept", "index": 12},
            {"content": "fallback"},
        ]
    ]

    page_blocks = list(iter_ocr_page_blocks(payload))

    assert [(item.page_index, item.page_block_seq) for item in page_blocks] == [
        (0, 1),
        (0, 2),
    ]
    assert [item.block_index for item in page_blocks] == [12, 2]
    assert [item.content for item in page_blocks] == ["kept", "fallback"]


def test_reference_and_selection_builders_delegate_to_canonical_builder() -> None:
    payload = {
        "pages": [
            [{"content": "page zero"}],
            [{"index": 5, "content": "\\tag{3.4} page one", "label": "equation"}],
        ]
    }

    reference_index = build_reference_index("doc-1", payload)
    selection_index = _bbox_index_for_page(
        document_id="doc-1",
        raw_pages=payload["pages"],
        page_index=1,
    )
    canonical_selection_index = build_bbox_index(
        "doc-1",
        payload,
        mode="page_local",
        page_index=1,
        norm_mode="geometry",
    )

    assert reference_index is not None
    assert reference_index["mode"] == "document"
    assert reference_index["page_to_blocks"] == {0: [0], 1: [1]}
    assert reference_index["tag_to_blocks"] == {"3.4": [1]}
    assert selection_index == canonical_selection_index
