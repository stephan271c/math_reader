from __future__ import annotations

import pytest

from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
)
from app.statement_index.builder import (
    StatementIndexInput,
    build_statement_label_drafts,
    build_statement_row_drafts,
    link_statement_graph,
)


def _statement_input(
    resolved_statements_json: dict,
    *,
    ocr_markdown: str | None = None,
    source_payload_hash: str | None = "payload-hash",
) -> StatementIndexInput:
    return StatementIndexInput(
        app_resolved_statements_json=resolved_statements_json,
        ocr_markdown=ocr_markdown,
        source_payload_hash=source_payload_hash,
    )


def test_build_statement_row_drafts_handles_empty_and_malformed_payloads() -> None:
    assert build_statement_row_drafts(_statement_input({})) == []
    assert build_statement_row_drafts(_statement_input({"statements": "bad"})) == []

    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    "bad",
                    {"index": 0, "statement": "Missing display metadata."},
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "content": "Fallback statement text.",
                    },
                ]
            }
        )
    )

    assert len(drafts) == 1
    assert drafts[0].statement_index == 2
    assert drafts[0].statement_text == ""
    assert drafts[0].source_resolved_statements_sha256 == "payload-hash"


def test_build_statement_row_drafts_normalizes_offsets_regions_and_lines() -> None:
    markdown = "Lemma 1. A.\nProof of Lemma 1.\n\nTheorem 2. B."
    theorem_start = markdown.index("Theorem")
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1. A.",
                        "proof": "Proof of Lemma 1.",
                        "markdown_start_offset": 0,
                        "markdown_end_offset": 11,
                        "document_offsets": {"start": 99, "end": 111},
                        "pdf_regions": [
                            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
                        ],
                        "highlight_regions": [
                            {"page_index": 99, "bbox_2d": [9, 9, 9, 9]}
                        ],
                        "line_regions": [{"page_index": 0, "global_line_index": 3}],
                        "proof_markdown_start_offset": 12,
                        "proof_markdown_end_offset": 29,
                        "proof_document_offsets": {"start": 99, "end": 111},
                        "proof_pdf_regions": [
                            {"page_index": 1, "bbox_2d": [5, 6, 7, 8]}
                        ],
                        "proof_highlight_regions": [
                            {"page_index": 99, "bbox_2d": [9, 9, 9, 9]}
                        ],
                        "proof_line_regions": [
                            {"page_index": 1, "block_index": 0, "line_index": 2}
                        ],
                    },
                    {
                        "index": 1,
                        "type": "Theorem",
                        "author_label": "2",
                        "statement": "Theorem 2. B.",
                        "document_offsets": {"start": 0, "end": 11},
                        "markdown_start_offset": theorem_start,
                        "markdown_end_offset": theorem_start + len("Theorem 2. B."),
                        "pdf_regions": [{"page_index": 2, "bbox_2d": [2, 3, 4, 5]}],
                        "highlight_regions": [
                            {"page_index": 99, "bbox_2d": [1, 1, 1, 1]}
                        ],
                    },
                ]
            },
            ocr_markdown=markdown,
        )
    )

    assert len(drafts) == 2
    lemma = drafts[0]
    assert lemma.markdown_start_offset == 0
    assert lemma.markdown_end_offset == 11
    assert lemma.markdown_start_line == 1
    assert lemma.markdown_end_line == 1
    assert lemma.page_indices == [0]
    assert lemma.page_start_index == 0
    assert lemma.page_end_index == 0
    assert lemma.pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0))
    ]
    assert lemma.line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, global_line_index=3)
    ]
    assert lemma.proof_markdown_start_line == 2
    assert lemma.proof_markdown_end_line == 2
    assert lemma.proof_page_indices == [1]
    assert lemma.proof_pdf_regions == [
        AppPdfRegion(page_index=1, bbox_2d=(5.0, 6.0, 7.0, 8.0))
    ]
    assert lemma.proof_line_regions == [
        AppLineRegion(page_index=1, bbox_2d=None, block_index=0, line_index=2)
    ]

    theorem = drafts[1]
    assert theorem.markdown_start_offset == theorem_start
    assert theorem.markdown_start_line == 4
    assert theorem.pdf_regions == [
        AppPdfRegion(page_index=2, bbox_2d=(2.0, 3.0, 4.0, 5.0))
    ]
    assert theorem.page_indices == [2]


def test_build_statement_row_drafts_ignores_legacy_alias_fields() -> None:
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "content": "Legacy content.",
                        "document_offsets": {"start": 0, "end": 15},
                        "highlight_regions": [
                            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]}
                        ],
                        "proof_document_offsets": {"start": 16, "end": 25},
                        "proof_highlight_regions": [
                            {"page_index": 1, "bbox_2d": [5, 6, 7, 8]}
                        ],
                    }
                ]
            },
            ocr_markdown="Legacy content.",
        )
    )

    assert len(drafts) == 1
    assert drafts[0].statement_text == ""
    assert drafts[0].markdown_start_offset is None
    assert drafts[0].markdown_end_offset is None
    assert drafts[0].pdf_regions == []
    assert drafts[0].line_regions == []
    assert drafts[0].proof_markdown_start_offset is None
    assert drafts[0].proof_markdown_end_offset is None
    assert drafts[0].proof_pdf_regions == []
    assert drafts[0].proof_line_regions == []


def test_build_statement_row_drafts_uses_empty_region_lists_for_absent_keys() -> None:
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                    }
                ]
            }
        )
    )

    assert len(drafts) == 1
    assert drafts[0].pdf_regions == []
    assert drafts[0].line_regions == []
    assert drafts[0].proof_pdf_regions == []
    assert drafts[0].proof_line_regions == []


def test_build_statement_row_drafts_accepts_present_empty_region_lists() -> None:
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "pdf_regions": [],
                        "line_regions": [],
                        "proof_pdf_regions": [],
                        "proof_line_regions": [],
                    }
                ]
            }
        )
    )

    assert len(drafts) == 1
    assert drafts[0].pdf_regions == []
    assert drafts[0].line_regions == []
    assert drafts[0].proof_pdf_regions == []
    assert drafts[0].proof_line_regions == []


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("pdf_regions", None),
        ("pdf_regions", {}),
        ("pdf_regions", "bad"),
        ("line_regions", None),
        ("line_regions", {}),
        ("line_regions", "bad"),
        ("proof_pdf_regions", None),
        ("proof_pdf_regions", {}),
        ("proof_pdf_regions", "bad"),
        ("proof_line_regions", None),
        ("proof_line_regions", {}),
        ("proof_line_regions", "bad"),
    ],
)
def test_build_statement_row_drafts_rejects_present_non_list_region_fields(
    field_name: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match=field_name):
        build_statement_row_drafts(
            _statement_input(
                {
                    "statements": [
                        {
                            "type": "Lemma",
                            "author_label": "1",
                            "statement": "Lemma 1.",
                            field_name: value,
                        }
                    ]
                }
            )
        )


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("pdf_regions", ["bad"]),
        ("pdf_regions", [{"page_index": 0}]),
        ("line_regions", ["bad"]),
        ("line_regions", [{"page_index": 0, "line_index": 1}]),
        ("proof_pdf_regions", ["bad"]),
        ("proof_pdf_regions", [{"page_index": 0}]),
        ("proof_line_regions", ["bad"]),
        ("proof_line_regions", [{"page_index": 0, "line_index": 1}]),
    ],
)
def test_build_statement_row_drafts_rejects_malformed_region_members(
    field_name: str,
    value: list[object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match=field_name):
        build_statement_row_drafts(
            _statement_input(
                {
                    "statements": [
                        {
                            "type": "Lemma",
                            "author_label": "1",
                            "statement": "Lemma 1.",
                            field_name: value,
                        }
                    ]
                }
            )
        )


def test_build_statement_row_drafts_preserves_current_line_fallbacks() -> None:
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "markdown_start_offset": "bad",
                        "markdown_end_offset": "bad",
                        "markdown_start_line": 7,
                        "markdown_end_line": 8,
                        "proof_markdown_start_line": 9,
                        "proof_markdown_end_line": 10,
                    }
                ]
            },
            ocr_markdown="Lemma 1.",
        )
    )

    assert len(drafts) == 1
    assert drafts[0].markdown_start_offset is None
    assert drafts[0].markdown_end_offset is None
    assert drafts[0].markdown_start_line == 7
    assert drafts[0].markdown_end_line == 8
    assert drafts[0].proof_markdown_start_line == 9
    assert drafts[0].proof_markdown_end_line == 10


def test_link_statement_graph_filters_references_and_derives_used_by() -> None:
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "references": [],
                        "used_by": [{"statement_index": 42}],
                    },
                    {
                        "index": 1,
                        "type": "Theorem",
                        "author_label": "2",
                        "statement": "Theorem 2.",
                        "references": [
                            0,
                            0,
                            99,
                            True,
                            "bad",
                            {"resolved_index": 0},
                            {"resolved_index": 2},
                            {"resolved_index": True},
                        ],
                    },
                    {
                        "index": 2,
                        "statement": "Skipped target without a display name.",
                    },
                ]
            }
        )
    )

    linked = link_statement_graph(drafts)
    by_index = {draft.statement_index: draft for draft in linked}

    assert set(by_index) == {0, 1}
    assert by_index[0].references == []
    assert by_index[0].used_by == [1]
    assert by_index[1].references == [0]
    assert by_index[1].used_by == []


def test_build_statement_label_drafts_normalizes_and_dedupes_by_label_kind() -> None:
    draft = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    {
                        "type": "Theorem",
                        "author_label": "  1. ",
                        "system_number": "1.",
                        "statement": "Theorem 1.",
                    }
                ]
            }
        )
    )[0]

    labels = build_statement_label_drafts(draft)

    assert [
        (label.label_kind, label.normalized_type, label.normalized_label)
        for label in labels
    ] == [
        ("author_label", "theorem", "1."),
        ("system_number", "theorem", "1."),
    ]
