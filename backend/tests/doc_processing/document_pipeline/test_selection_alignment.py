"""Tests for doc_processing.document_pipeline.selection_alignment."""

from __future__ import annotations

import json
from typing import Any

import pymupdf
import pytest

from doc_processing.document_pipeline.pdf_line_index import build_pdf_line_index
from doc_processing.document_pipeline.selection_alignment import (
    MarkdownSentenceSpan,
    build_selection_alignment_index,
    selection_alignment_is_current,
    split_markdown_sentences,
)


def _union_bbox(*bboxes: list[float] | None) -> list[float]:
    filtered = [bbox for bbox in bboxes if bbox is not None]
    assert filtered
    return [
        min(bbox[0] for bbox in filtered),
        min(bbox[1] for bbox in filtered),
        max(bbox[2] for bbox in filtered),
        max(bbox[3] for bbox in filtered),
    ]


def _build_pdf_bytes(lines: list[str]) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _ocr_blocks_for_pdf_text(pdf_bytes: bytes, content: str) -> dict[str, Any]:
    line_index = build_pdf_line_index(pdf_bytes)
    assert line_index is not None
    return {
        "pages": [
            [
                {
                    "index": 0,
                    "content": content,
                    "bbox_2d": _union_bbox(
                        *(line.get("bbox_2d") for line in line_index["lines"])
                    ),
                }
            ]
        ]
    }


# ---------------------------------------------------------------------------
# split_markdown_sentences
# ---------------------------------------------------------------------------


class TestSplitMarkdownSentences:
    def test_empty_string(self) -> None:
        assert split_markdown_sentences("") == []

    def test_single_sentence(self) -> None:
        text = "For every $n > 0$ the sequence converges."
        spans = split_markdown_sentences(text)
        assert len(spans) == 1
        assert spans[0].text == text.strip()
        assert spans[0].sentence_index == 0
        assert spans[0].start == 0
        assert spans[0].end == len(text)

    def test_two_sentences_same_paragraph(self) -> None:
        text = "First sentence. Second sentence."
        spans = split_markdown_sentences(text)
        assert len(spans) == 2
        assert spans[0].text == "First sentence."
        assert spans[1].text == "Second sentence."
        assert spans[0].sentence_index == 0
        assert spans[1].sentence_index == 1

    def test_blank_line_boundary(self) -> None:
        text = "Paragraph one.\n\nParagraph two."
        spans = split_markdown_sentences(text)
        assert len(spans) == 2
        assert spans[0].text == "Paragraph one."
        assert spans[1].text == "Paragraph two."

    def test_multiple_sentences_and_paragraphs(self) -> None:
        text = "A. B. C.\n\nD! E?"
        spans = split_markdown_sentences(text)
        texts = [s.text for s in spans]
        assert "A." in texts[0]
        assert len(spans) >= 4  # At least A, B, C/D, E groupings

    def test_fenced_code_not_split(self) -> None:
        text = "Before.\n\n```python\nprint('hello. world.')\n```\n\nAfter."
        spans = split_markdown_sentences(text)
        texts = [s.text for s in spans]
        assert "Before." in texts
        assert "After." in texts
        # The code block should be a single span, not split on the period.
        code_spans = [s for s in spans if "print" in s.text]
        assert len(code_spans) == 1

    def test_display_math_not_split(self) -> None:
        text = "Before.\n\n$$\nx = 1. y = 2.\n$$\n\nAfter."
        spans = split_markdown_sentences(text)
        texts = [s.text for s in spans]
        assert "Before." in texts
        assert "After." in texts
        math_spans = [s for s in spans if "x = 1" in s.text]
        assert len(math_spans) == 1

    def test_offsets_match_text(self) -> None:
        text = "Hello world. Goodbye world."
        spans = split_markdown_sentences(text)
        for span in spans:
            assert text[span.start : span.end] == span.text

    def test_sentence_indices_sequential(self) -> None:
        text = "A. B. C.\n\nD. E."
        spans = split_markdown_sentences(text)
        for i, span in enumerate(spans):
            assert span.sentence_index == i

    def test_question_and_exclamation(self) -> None:
        text = "Is it? Yes! Absolutely."
        spans = split_markdown_sentences(text)
        assert len(spans) == 3


# ---------------------------------------------------------------------------
# selection_alignment_is_current
# ---------------------------------------------------------------------------


class TestSelectionAlignmentIsCurrent:
    def test_none_returns_false(self) -> None:
        assert not selection_alignment_is_current(
            None,
            markdown_text="test",
            ocr_blocks={"pages": []},
            source_pdf=None,
        )

    def test_matching_hashes_return_true(self) -> None:
        md = "Test markdown."
        blocks: dict[str, Any] = {"pages": []}
        pdf = b"fake-pdf-bytes"

        # Build an index to get correct hashes.
        # We'll manually construct a minimal alignment dict.
        from doc_processing.document_pipeline.selection_alignment import _build_source_hashes

        hashes = _build_source_hashes(md, blocks, pdf)
        alignment = {"version": 3, "source_hashes": hashes, "sentences": [], "lines": []}

        assert selection_alignment_is_current(
            alignment,
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf,
        )

    def test_changed_markdown_returns_false(self) -> None:
        md = "Original."
        blocks: dict[str, Any] = {"pages": []}
        from doc_processing.document_pipeline.selection_alignment import _build_source_hashes

        hashes = _build_source_hashes(md, blocks, None)
        alignment = {"version": 3, "source_hashes": hashes, "sentences": [], "lines": []}

        assert not selection_alignment_is_current(
            alignment,
            markdown_text="Changed.",
            ocr_blocks=blocks,
            source_pdf=None,
        )

    def test_changed_blocks_returns_false(self) -> None:
        md = "Test."
        blocks1: dict[str, Any] = {"pages": []}
        blocks2: dict[str, Any] = {"pages": [{"content": "x"}]}
        from doc_processing.document_pipeline.selection_alignment import _build_source_hashes

        hashes = _build_source_hashes(md, blocks1, None)
        alignment = {"version": 3, "source_hashes": hashes, "sentences": [], "lines": []}

        assert not selection_alignment_is_current(
            alignment,
            markdown_text=md,
            ocr_blocks=blocks2,
            source_pdf=None,
        )


# ---------------------------------------------------------------------------
# build_selection_alignment_index
# ---------------------------------------------------------------------------


class TestBuildSelectionAlignmentIndex:
    def test_basic_index_structure(self) -> None:
        md = "First sentence. Second sentence."
        blocks: dict[str, Any] = {"pages": []}

        index = build_selection_alignment_index(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=None,
        )

        assert index["version"] == 3
        assert "source_hashes" in index
        assert "lines" in index
        assert "sentences" in index
        assert "line_to_sentence_indices" in index
        assert "page_to_sentence_indices" in index
        assert "build_summary" in index

        summary = index["build_summary"]
        assert summary["sentence_count"] == 2
        # Without source_pdf, lines won't be mapped.
        assert summary["unmapped_sentence_count"] == 2

    def test_unmapped_sentences_preserved(self) -> None:
        md = "A sentence with no PDF lines."
        blocks: dict[str, Any] = {"pages": []}

        index = build_selection_alignment_index(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=None,
        )

        sentences = index["sentences"]
        assert len(sentences) == 1
        assert sentences[0]["markdown_text"] == md
        assert sentences[0]["line_regions"] == []
        assert index["build_summary"]["unmapped_sentence_count"] == 1

    def test_sentence_offsets_match(self) -> None:
        md = "Hello world. Goodbye world."
        blocks: dict[str, Any] = {"pages": []}

        index = build_selection_alignment_index(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=None,
        )

        for sentence in index["sentences"]:
            offsets = sentence["markdown_offsets"]
            assert md[offsets["start"] : offsets["end"]] == sentence["markdown_text"]

    def test_source_hashes_deterministic(self) -> None:
        md = "Test."
        blocks: dict[str, Any] = {"pages": []}

        idx1 = build_selection_alignment_index(
            document_id="doc1",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=None,
        )
        idx2 = build_selection_alignment_index(
            document_id="doc2",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=None,
        )

        assert idx1["source_hashes"] == idx2["source_hashes"]

    def test_version_3_index_contains_line_records(self) -> None:
        pdf_bytes = _build_pdf_bytes(["First line.", "Second line."])
        md = "First line.\nSecond line."
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)

        index = build_selection_alignment_index(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        assert index["version"] == 3
        assert len(index["lines"]) == 2
        assert index["lines"][0]["global_line_index"] == 0
        assert index["lines"][0]["text"] == "First line."
        assert "markdown_fragments" in index["lines"][0]

    def test_mapped_lines_contain_markdown_fragments_with_offsets(self) -> None:
        pdf_bytes = _build_pdf_bytes(["For every n the sequence converges."])
        md = "For every $n > 0$ the sequence converges."
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)

        index = build_selection_alignment_index(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        fragments = index["lines"][0]["markdown_fragments"]
        assert fragments
        assert fragments[0]["text"] == md
        assert fragments[0]["markdown_offsets"] == {"start": 0, "end": len(md)}
        assert fragments[0]["sentence_indices"] == [0]

    def test_unmapped_pdf_lines_remain_present(self) -> None:
        pdf_bytes = _build_pdf_bytes(["A raw PDF line."])

        index = build_selection_alignment_index(
            document_id="test-doc",
            markdown_text="Unrelated markdown.",
            ocr_blocks={"pages": []},
            source_pdf=pdf_bytes,
        )

        assert len(index["lines"]) == 1
        assert index["lines"][0]["text"] == "A raw PDF line."
        assert index["lines"][0]["markdown_fragments"] == []

    def test_index_json_serializable(self) -> None:
        md = "A sentence.\n\n```python\ncode()\n```\n\nAnother sentence."
        blocks: dict[str, Any] = {"pages": []}

        index = build_selection_alignment_index(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=None,
        )

        # Should be fully JSON-serializable.
        serialized = json.dumps(index)
        deserialized = json.loads(serialized)
        assert deserialized["version"] == 3
