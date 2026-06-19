from __future__ import annotations

from typing import Any

import pytest

from doc_processing.layout.pdf_line_index import build_pdf_line_index
from tests.alignment_fixtures import (
    AlignmentSourceFixture,
    alignment_source_fixture,
)
from tests.ocr_source_fixtures import ocr_1000_bbox_from_pdf_bbox


def _pdf_line_index(source_fixture: AlignmentSourceFixture) -> dict[str, Any]:
    pdf_line_index = build_pdf_line_index(source_fixture.source_pdf)
    assert pdf_line_index is not None
    return pdf_line_index


def _assert_ocr_blocks_match_pdf_lines(
    source_fixture: AlignmentSourceFixture,
) -> dict[str, Any]:
    pdf_line_index = _pdf_line_index(source_fixture)
    lines = pdf_line_index["lines"]
    assert len(source_fixture.ocr_blocks) == 1
    assert len(source_fixture.ocr_blocks[0]) == len(lines)

    for index, (ocr_block, pdf_line) in enumerate(
        zip(source_fixture.ocr_blocks[0], lines, strict=True)
    ):
        assert ocr_block["index"] == index
        assert ocr_block["content"] == pdf_line["text"]
        assert ocr_block["bbox_2d"] == ocr_1000_bbox_from_pdf_bbox(
            pdf_line_index,
            pdf_line["bbox_2d"],
            page_index=pdf_line["page_index"],
        )

    return pdf_line_index


def test_alignment_source_fixture_single_line_matches_rendered_pdf_line() -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")

    pdf_line_index = _assert_ocr_blocks_match_pdf_lines(source_fixture)

    assert [line["text"] for line in pdf_line_index["lines"]] == ["Mapped markdown."]
    assert [block["content"] for block in source_fixture.ocr_blocks[0]] == [
        "Mapped markdown."
    ]


def test_alignment_source_fixture_multiline_matches_rendered_pdf_lines() -> None:
    source_fixture = alignment_source_fixture(
        "A sentence.\n\n```python\ncode()\n```\n\nAnother sentence."
    )

    pdf_line_index = _assert_ocr_blocks_match_pdf_lines(source_fixture)

    assert [line["text"] for line in pdf_line_index["lines"]] == [
        "A sentence.",
        "```python",
        "code()",
        "```",
        "Another sentence.",
    ]
    assert [block["index"] for block in source_fixture.ocr_blocks[0]] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert (
        source_fixture.ocr_blocks[0][-1]["bbox_2d"]
        != source_fixture.ocr_blocks[0][0]["bbox_2d"]
    )


def test_alignment_source_fixture_omits_blank_markdown_lines() -> None:
    source_fixture = alignment_source_fixture("First line.\n\nSecond line.")

    _assert_ocr_blocks_match_pdf_lines(source_fixture)

    assert [block["content"] for block in source_fixture.ocr_blocks[0]] == [
        "First line.",
        "Second line.",
    ]


def test_alignment_source_fixture_rejects_text_with_no_rendered_pdf_lines() -> None:
    with pytest.raises(AssertionError, match="renders at least one PDF line"):
        alignment_source_fixture("")
