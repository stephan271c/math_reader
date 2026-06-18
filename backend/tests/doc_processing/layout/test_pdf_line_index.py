from __future__ import annotations

import pymupdf

from doc_processing.layout.pdf_line_index import build_pdf_page_line_index


def _build_document(pages: list[list[str]]) -> pymupdf.Document:
    document = pymupdf.open()
    for page_lines in pages:
        page = document.new_page(width=360, height=400)
        y = 72.0
        for line in page_lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    return document


def test_build_pdf_page_line_index_returns_page_local_payload_for_text_page() -> None:
    document = _build_document([["First rendered line.", "Second rendered line."]])
    try:
        payload, next_global_line_index = build_pdf_page_line_index(
            page_index=0,
            page=document[0],
            global_line_start=7,
        )
    finally:
        document.close()

    assert payload["pages"] == [{"page_index": 0, "width": 360.0, "height": 400.0}]
    assert payload["page_to_lines"] == {0: [0, 1]}
    assert [line["text"] for line in payload["lines"]] == [
        "First rendered line.",
        "Second rendered line.",
    ]
    assert [line["global_line_index"] for line in payload["lines"]] == [7, 8]
    assert next_global_line_index == 9


def test_build_pdf_page_line_index_preserves_global_line_continuity() -> None:
    document = _build_document([["Page zero line."], ["Page one line."]])
    try:
        first_payload, next_global_line_index = build_pdf_page_line_index(
            page_index=0,
            page=document[0],
            global_line_start=4,
        )
        second_payload, final_global_line_index = build_pdf_page_line_index(
            page_index=1,
            page=document[1],
            global_line_start=next_global_line_index,
        )
    finally:
        document.close()

    assert first_payload["page_to_lines"] == {0: [0]}
    assert second_payload["page_to_lines"] == {1: [0]}
    assert first_payload["lines"][0]["global_line_index"] == 4
    assert second_payload["lines"][0]["global_line_index"] == 5
    assert final_global_line_index == 6


def test_build_pdf_page_line_index_returns_valid_payload_for_blank_page() -> None:
    document = _build_document([[]])
    try:
        payload, next_global_line_index = build_pdf_page_line_index(
            page_index=0,
            page=document[0],
            global_line_start=11,
        )
    finally:
        document.close()

    assert payload["pages"] == [{"page_index": 0, "width": 360.0, "height": 400.0}]
    assert payload["lines"] == []
    assert payload["page_to_lines"] == {0: []}
    assert next_global_line_index == 11
