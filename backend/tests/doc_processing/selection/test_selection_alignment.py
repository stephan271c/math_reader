"""Tests for doc_processing.selection.alignment.

Scenario map:
- exact line alignment, normalization differences, compact PDF lines, bounded
  interpolation, unbounded gaps, unmapped raw PDF lines, page-local OCR indexing,
  and shard JSON/source-hash shape.
"""

from __future__ import annotations

import json
import math
from typing import Any, cast

import pymupdf
import pytest

from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    OcrBlocksPayload,
    OcrPageBlocks,
    OcrTextBlockLabel,
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.line_span_candidates import (
    line_span_candidates_for_window,
)
from doc_processing.layout.layout_region_types import (
    CandidateLine,
    DocumentFragmentSpan,
    LineRegion,
)
from doc_processing.layout.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    build_pdf_line_index,
    normalize_geometry_match_text,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.matching.tokens import normalize_tokens_with_spans, token_values
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_SHARD_VERSION,
    SELECTION_ALIGNMENT_VERSION,
    build_selection_alignment_page_shard_from_fragments,
    iter_selection_alignment_page_shards,
    split_markdown_sentences,
)
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
    build_alignment_source_hashes,
)
from tests.alignment_fixtures import alignment_source_fixture

_SYNTHETIC_SOURCE_HASHES = AlignmentSourceHashes(
    ocr_markdown_sha256="a" * 64,
    ocr_blocks_sha256="b" * 64,
    source_pdf_sha256="c" * 64,
)


def _bbox_values(bbox: list[float] | PdfRect) -> list[float]:
    return bbox.to_list() if isinstance(bbox, PdfRect) else bbox


def _union_bbox(*bboxes: list[float] | PdfRect | None) -> list[float]:
    filtered = [bbox for bbox in bboxes if bbox is not None]
    assert filtered
    return [
        min(_bbox_values(bbox)[0] for bbox in filtered),
        min(_bbox_values(bbox)[1] for bbox in filtered),
        max(_bbox_values(bbox)[2] for bbox in filtered),
        max(_bbox_values(bbox)[3] for bbox in filtered),
    ]


def _polygon_from_bbox(bbox: list[int]) -> list[list[int]]:
    return [
        [bbox[0], bbox[1]],
        [bbox[2], bbox[1]],
        [bbox[2], bbox[3]],
        [bbox[0], bbox[3]],
    ]


def _ocr_1000_bbox_from_pdf_bbox(
    pdf_line_index: PdfLineIndex,
    bbox: list[float] | PdfRect,
    *,
    page_index: int = 0,
) -> list[int]:
    page = next(page for page in pdf_line_index.pages if page.page_index == page_index)
    values = _bbox_values(bbox)
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _ocr_block(
    *,
    index: int,
    content: str,
    bbox_2d: list[int] | None = None,
    label: OcrTextBlockLabel = "text",
    native_label: str = "paragraph",
) -> GlmOcrTextBlock:
    bbox = list(bbox_2d) if bbox_2d is not None else [0, 0, 1000, 1000]
    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox,
        "polygon": _polygon_from_bbox(bbox),
        "content": content,
    }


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


def _build_multi_page_pdf_bytes(pages: list[list[str]]) -> bytes:
    document = pymupdf.open()
    for page_lines in pages:
        page = document.new_page(width=360, height=400)
        y = 72.0
        for line in page_lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def test_alignment_source_snapshot_rejects_no_retained_ocr_blocks() -> None:
    source_fixture = alignment_source_fixture()

    with pytest.raises(ValueError, match="retained OCR text block"):
        AlignmentSourceSnapshot(
            markdown_text=source_fixture.markdown_text,
            ocr_blocks=[[]],
            source_pdf=source_fixture.source_pdf,
        )


def test_build_alignment_source_hashes_rejects_no_retained_ocr_blocks() -> None:
    source_fixture = alignment_source_fixture()

    with pytest.raises(ValueError, match="retained OCR text block"):
        build_alignment_source_hashes(
            markdown_text=source_fixture.markdown_text,
            ocr_blocks=[[]],
            source_pdf=source_fixture.source_pdf,
        )


def test_alignment_source_hashes_allow_blank_page_with_retained_ocr_elsewhere() -> None:
    markdown_text = "Retained OCR line."
    source_pdf = _build_multi_page_pdf_bytes([[], [markdown_text]])
    ocr_blocks: OcrBlocksPayload = [[], [_ocr_block(index=0, content=markdown_text)]]

    source_hashes = build_alignment_source_hashes(
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )
    snapshot = AlignmentSourceSnapshot(
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )

    assert snapshot.source_hashes == source_hashes


def _pdf_line(
    *,
    text: str,
    bbox_2d: list[float],
    page_index: int = 0,
    block_index: int = 0,
    line_index: int = 0,
    global_line_index: int = 0,
) -> PdfLine:
    return PdfLine(
        page_index=page_index,
        block_index=block_index,
        line_index=line_index,
        global_line_index=global_line_index,
        bbox_2d=PdfRect.from_bbox(bbox_2d),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def test_page_shard_summary_ignores_zero_length_markdown_fragment() -> None:
    markdown_text = "abcdef"
    line = _pdf_line(text="abcdef", bbox_2d=[0, 0, 100, 20])
    fragment = DocumentFragmentSpan(
        start=2,
        end=2,
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=(
            cast(
                LineRegion,
                {
                    "global_line_index": 0,
                    "page_index": 0,
                    "block_index": 0,
                    "line_index": 0,
                    "bbox_2d": [0, 0, 100, 20],
                    "text_excerpt": "abcdef",
                    "match_mode": "inferred",
                },
            ),
        ),
    )

    shard = build_selection_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        source_hashes=_SYNTHETIC_SOURCE_HASHES,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=20.0)],
            lines=[line],
            page_to_lines={0: [0]},
        ),
        fragment_spans=[fragment],
    )

    assert shard.mapped_line_count == 0
    assert shard.markdown_start_offset is None
    assert shard.markdown_end_offset is None
    assert shard.markdown_start_line is None
    assert shard.markdown_end_line is None
    assert shard.confidence is None
    assert shard.alignment_json["build_summary"] == {
        "line_count": 1,
        "mapped_line_count": 0,
    }


def _ocr_blocks_for_pdf_text(pdf_bytes: bytes, content: str) -> OcrBlocksPayload:
    line_index = build_pdf_line_index(pdf_bytes)
    assert line_index is not None
    page: OcrPageBlocks = [
        _ocr_block(
            index=0,
            content=content,
            bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                line_index,
                _union_bbox(*(line.bbox_2d for line in line_index.lines)),
            ),
        )
    ]
    return [page]


def _bbox_as_ocr_1000_units(pdf_bytes: bytes, line_index: int) -> list[int]:
    pdf_line_index = build_pdf_line_index(pdf_bytes)
    assert pdf_line_index is not None
    page = pdf_line_index.pages[0]
    bbox = pdf_line_index.lines[line_index].bbox_2d
    values = bbox.to_list()
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _page_alignment_json(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes,
) -> dict[str, Any]:
    shards = list(
        iter_selection_alignment_page_shards(
            document_id=document_id,
            source=AlignmentSourceSnapshot(
                markdown_text=markdown_text,
                ocr_blocks=ocr_blocks,
                source_pdf=source_pdf,
            ),
        )
    )
    assert len(shards) == 1
    return shards[0].alignment_json


def _build_page_alignment_for_fragment_lines(
    *,
    markdown_text: str,
    line_texts: list[str],
) -> dict[str, Any]:
    lines = [
        _pdf_line(
            text=text,
            bbox_2d=[0, index * 20, 100, (index + 1) * 20],
            line_index=index,
            global_line_index=index,
        )
        for index, text in enumerate(line_texts)
    ]
    line_regions = tuple(
        cast(
            LineRegion,
            {
                "global_line_index": line.global_line_index,
                "page_index": line.page_index,
                "block_index": line.block_index,
                "line_index": line.line_index,
                "bbox_2d": line.bbox_2d.to_list(),
                "text_excerpt": line.text,
                "match_mode": "inferred",
            },
        )
        for line in lines
    )
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(markdown_text),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=line_regions,
    )
    shard = build_selection_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        source_hashes=_SYNTHETIC_SOURCE_HASHES,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=100.0)],
            lines=lines,
            page_to_lines={0: list(range(len(lines)))},
        ),
        fragment_spans=[fragment],
    )
    return shard.alignment_json


def test_build_pdf_line_index_preserves_whitespace_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRect:
        width = 360.0
        height = 400.0

    class FakePage:
        rect = FakeRect()

        def get_text(self, *_args, **_kwargs):
            return {
                "blocks": [
                    {
                        "type": 0,
                        "number": 0,
                        "lines": [
                            {
                                "number": 0,
                                "spans": [
                                    {"text": "violet", "bbox": [10, 20, 50, 30]},
                                    {"text": " ", "bbox": [50, 20, 54, 30]},
                                    {"text": "glims", "bbox": [54, 20, 70, 30]},
                                    {"text": " ", "bbox": [70, 20, 74, 30]},
                                    {"text": "shimmer", "bbox": [74, 20, 96, 30]},
                                ],
                            }
                        ],
                    }
                ]
            }

    class FakeDocument:
        def __iter__(self):
            return iter([FakePage()])

        def close(self):
            pass

    monkeypatch.setattr(
        pymupdf,
        "open",
        lambda **_kwargs: FakeDocument(),
    )

    line_index = build_pdf_line_index(b"fake-pdf")

    assert line_index is not None
    assert line_index.lines[0].text == "violet glims shimmer"
    assert line_index.lines[0].bbox_2d.to_list() == [10.0, 20.0, 96.0, 30.0]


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
        assert [
            (span.text, span.start, span.end, span.sentence_index) for span in spans
        ] == [
            ("A.", 0, 2, 0),
            ("B.", 3, 5, 1),
            ("C.", 6, 8, 2),
            ("D!", 10, 12, 3),
            ("E?", 13, 15, 4),
        ]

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

    def test_closing_quote_stays_with_previous_sentence(self) -> None:
        text = '"First result." Second result.'
        spans = split_markdown_sentences(text)
        assert [span.text for span in spans] == ['"First result."', "Second result."]

    def test_closing_bracket_stays_with_previous_sentence(self) -> None:
        text = "(See Lemma 1.) Next result."
        spans = split_markdown_sentences(text)
        assert [span.text for span in spans] == ["(See Lemma 1.)", "Next result."]


# ---------------------------------------------------------------------------
# iter_selection_alignment_page_shards
# ---------------------------------------------------------------------------


class TestIterSelectionAlignmentPageShards:
    def test_basic_page_shard_structure(self) -> None:
        source_fixture = alignment_source_fixture("First sentence. Second sentence.")

        shards = list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=source_fixture.markdown_text,
                    ocr_blocks=source_fixture.ocr_blocks,
                    source_pdf=source_fixture.source_pdf,
                ),
            )
        )

        assert len(shards) == 1
        shard = shards[0]
        payload = shard.alignment_json
        assert shard.page_index == 0
        assert payload["version"] == SELECTION_ALIGNMENT_SHARD_VERSION
        assert payload["source_alignment_version"] == SELECTION_ALIGNMENT_VERSION
        assert payload["document_id"] == "test-doc"
        assert payload["page_index"] == 0
        assert "source_hashes" in payload
        assert "lines" in payload
        assert "build_summary" in payload
        assert "sentences" not in payload
        assert "line_to_sentence_indices" not in payload
        assert "page_to_sentence_indices" not in payload

        summary = payload["build_summary"]
        assert summary["line_count"] == 1
        assert summary["mapped_line_count"] == 1
        assert "sentence_count" not in summary
        assert "mapped_sentence_count" not in summary
        assert "unmapped_sentence_count" not in summary

    def test_source_hashes_deterministic(self) -> None:
        source_fixture = alignment_source_fixture("Test.")

        shard1 = next(
            iter_selection_alignment_page_shards(
                document_id="doc1",
                source=AlignmentSourceSnapshot(
                    markdown_text=source_fixture.markdown_text,
                    ocr_blocks=source_fixture.ocr_blocks,
                    source_pdf=source_fixture.source_pdf,
                ),
            )
        )
        shard2 = next(
            iter_selection_alignment_page_shards(
                document_id="doc2",
                source=AlignmentSourceSnapshot(
                    markdown_text=source_fixture.markdown_text,
                    ocr_blocks=source_fixture.ocr_blocks,
                    source_pdf=source_fixture.source_pdf,
                ),
            )
        )

        assert shard1.source_hashes == shard2.source_hashes

    def test_snapshot_ocr_blocks_do_not_drift_after_caller_mutation(self) -> None:
        md = "Stable OCR line."
        pdf_bytes = _build_pdf_bytes([md])
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)
        source = AlignmentSourceSnapshot(
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )
        expected_hashes = source.source_hashes

        first_block = cast(GlmOcrTextBlock, blocks[0][0])
        first_block["content"] = "Mutated OCR line."
        blocks.append([_ocr_block(index=1, content="Injected OCR page.")])

        returned_blocks = source.ocr_blocks
        assert returned_blocks[0][0]["content"] == md
        returned_first_block = cast(GlmOcrTextBlock, returned_blocks[0][0])
        returned_first_block["content"] = "Direct mutation."
        returned_first_block.update({"content": "Merged OCR line."})
        returned_blocks.append([_ocr_block(index=1, content="Returned OCR page.")])

        assert source.ocr_blocks[0][0]["content"] == md
        assert len(source.ocr_blocks) == 1
        assert source.ocr_blocks[0][0]["content"] == md

        shards = list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=source,
            )
        )

        assert len(shards) == 1
        assert shards[0].source_hashes == expected_hashes
        assert (
            shards[0].alignment_json["source_hashes"]
            == expected_hashes.as_alignment_json()
        )
        assert [line["text"] for line in shards[0].alignment_json["lines"]] == [md]

    def test_page_shard_contains_line_records(self) -> None:
        pdf_bytes = _build_pdf_bytes(["First line.", "Second line."])
        md = "First line.\nSecond line."
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        assert payload["version"] == SELECTION_ALIGNMENT_SHARD_VERSION
        assert payload["source_alignment_version"] == SELECTION_ALIGNMENT_VERSION
        assert len(payload["lines"]) == 2
        assert payload["lines"][0]["global_line_index"] == 0
        assert payload["lines"][0]["text"] == "First line."
        assert "markdown_fragments" in payload["lines"][0]

    def test_page_shards_preserve_global_line_indices_for_multi_page_pdf(self) -> None:
        pdf_bytes = _build_multi_page_pdf_bytes(
            [["Page one first.", "Page one second."], ["Page two first."]]
        )
        md = "Page one first.\nPage one second.\nPage two first."
        blocks: OcrBlocksPayload = [
            [_ocr_block(index=0, content="Page one first.\nPage one second.")],
            [_ocr_block(index=0, content="Page two first.")],
        ]

        shards = list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=md,
                    ocr_blocks=blocks,
                    source_pdf=pdf_bytes,
                ),
            )
        )
        assert [shard.page_index for shard in shards] == [0, 1]
        assert [
            line["global_line_index"] for line in shards[0].alignment_json["lines"]
        ] == [
            0,
            1,
        ]
        assert [
            line["global_line_index"] for line in shards[1].alignment_json["lines"]
        ] == [2]
        assert [
            line["global_line_index"]
            for shard in shards
            for line in shard.alignment_json["lines"]
        ] == [0, 1, 2]

    def test_skipped_earlier_ocr_blocks_do_not_shift_page_local_selection_mapping(
        self,
    ) -> None:
        pdf_bytes = _build_multi_page_pdf_bytes(
            [["Earlier retained block."], ["Target page line."]]
        )
        pdf_line_index = build_pdf_line_index(pdf_bytes)
        assert pdf_line_index is not None
        md = "Earlier retained block.\nTarget page line."
        ocr_blocks: OcrBlocksPayload = [
            [
                _ocr_block(index=4, content=""),
                _ocr_block(
                    index=5,
                    content="Earlier retained block.",
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        pdf_line_index,
                        pdf_line_index.lines[0].bbox_2d,
                        page_index=0,
                    ),
                ),
                _ocr_block(index=6, content="   "),
            ],
            [
                _ocr_block(
                    index=9,
                    content="Target page line.",
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        pdf_line_index,
                        pdf_line_index.lines[1].bbox_2d,
                        page_index=1,
                    ),
                ),
            ],
        ]
        page_one_index = build_selection_page_geometry_bbox_index(
            "test-doc",
            ocr_blocks,
            page_index=1,
        )
        page_one_mode = page_one_index.get("mode")
        page_one_page_to_blocks = page_one_index.get("page_to_blocks")
        page_one_blocks = page_one_index.get("blocks")

        assert page_one_mode == "page_local"
        assert page_one_page_to_blocks == {1: [0]}
        assert page_one_blocks is not None
        assert [block["global_block_index"] for block in page_one_blocks] == [1]

        shards = list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=md,
                    ocr_blocks=ocr_blocks,
                    source_pdf=pdf_bytes,
                ),
            )
        )
        page_one_shard = next(shard for shard in shards if shard.page_index == 1)
        target_line = page_one_shard.alignment_json["lines"][0]
        offsets = target_line["markdown_fragments"][0]["markdown_offsets"]

        assert target_line["text"] == "Target page line."
        assert md[offsets["start"] : offsets["end"]] == "Target page line."
        assert page_one_shard.mapped_line_count == 1

    def test_previous_page_fallback_floor_recovers_after_cursor_drift(self) -> None:
        page_one = "Page one anchor."
        recoverable = "Recoverable page two block."
        drift = "Later page two block."
        md = f"{page_one}\n{recoverable}\n{drift}"
        pdf_bytes = _build_multi_page_pdf_bytes([[page_one], [recoverable]])
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content=page_one,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                ),
                _ocr_block(
                    index=1,
                    content=drift,
                    bbox_2d=[850, 850, 950, 900],
                ),
            ],
            [
                _ocr_block(
                    index=0,
                    content=recoverable,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 1),
                ),
            ],
        ]

        shards = list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=md,
                    ocr_blocks=blocks,
                    source_pdf=pdf_bytes,
                ),
            )
        )

        page_two_line = shards[1].alignment_json["lines"][0]
        offsets = page_two_line["markdown_fragments"][0]["markdown_offsets"]
        assert page_two_line["text"] == recoverable
        assert md[offsets["start"] : offsets["end"]] == recoverable
        assert shards[1].markdown_start_offset == md.index(recoverable)

    def test_mapped_lines_contain_markdown_fragments_with_offsets(self) -> None:
        pdf_bytes = _build_pdf_bytes(["For every n the sequence converges."])
        md = "For every $n > 0$ the sequence converges."
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        fragments = payload["lines"][0]["markdown_fragments"]
        assert fragments
        assert fragments[0]["markdown_offsets"] == {"start": 0, "end": len(md)}
        assert set(fragments[0]) == {"markdown_offsets"}

    def test_ocr_1000_unit_bboxes_are_scaled_to_pdf_page_space(self) -> None:
        pdf_bytes = _build_pdf_bytes(["First line.", "Second line."])
        md = "First line."
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content=md,
                    bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                ),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ]

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        offsets = payload["lines"][0]["markdown_fragments"][0]["markdown_offsets"]
        assert md[offsets["start"] : offsets["end"]] == md
        assert payload["lines"][1]["markdown_fragments"] == []

    def test_multiline_fragment_is_split_into_per_line_markdown(self) -> None:
        md = "Alpha $x + y$\nBeta $z$ conclusion."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=["Alpha x + y", "Beta z conclusion."],
        )

        first_fragment = payload["lines"][0]["markdown_fragments"][0]
        second_fragment = payload["lines"][1]["markdown_fragments"][0]
        first_offsets = first_fragment["markdown_offsets"]
        second_offsets = second_fragment["markdown_offsets"]
        first_text = md[first_offsets["start"] : first_offsets["end"]]
        second_text = md[second_offsets["start"] : second_offsets["end"]]
        assert first_text == "Alpha $x + y$"
        assert second_text == "Beta $z$ conclusion."
        assert first_text not in second_text

    def test_compact_pdf_line_maps_to_spaced_markdown_span(self) -> None:
        # Project-owned synthetic prose with deliberate cross-line hyphenation.
        md = (
            "of those violet widgets display stable behavior on unseen trays. "
            "Thus, the synthetic question is understanding the nature of the selection rule"
        )
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=[
                "ofthosevioletwidgetsdisplaystablebehavioronunseentrays.Thus,thesynthe-",
                "ticquestionisunderstandingthenatureoftheselectionrule",
            ],
        )

        first_fragment = payload["lines"][0]["markdown_fragments"][0]
        first_offsets = first_fragment["markdown_offsets"]
        assert md[first_offsets["start"] : first_offsets["end"]].startswith(
            "of those violet widgets display stable behavior on unseen trays. Thus,"
        )
        assert "direct" in payload["lines"][0]["match_modes"]
        assert first_fragment["markdown_offsets"]["start"] == 0

    def test_primary_alignment_finds_compact_pdf_line_span(self) -> None:
        md = (
            "... every violet glim should make sure it reaches the zero shimmer error. "
            "While more polishing is usually needed"
        )
        block_tokens = normalize_tokens_with_spans(md, normalize_geometry_match_text)
        block_values = token_values(block_tokens)
        line = CandidateLine(
            line=_pdf_line(
                text=". . .everyvioletglimshouldmakesureitreachesthezeroshimmererror.Whilemore",
                bbox_2d=[0, 0, 100, 20],
            ),
            group_index=0,
            line_index_in_group=0,
            spatial_score=1.0,
            geometry_relation="line_region",
        )

        candidates = line_span_candidates_for_window(
            line,
            line_offset=0,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=0,
            end_token=len(block_tokens),
        )
        compact = next(
            candidate for candidate in candidates if candidate.mode == "compact_full"
        )

        assert {candidate.mode for candidate in candidates} <= {
            "full",
            "compact_full",
            "prefix",
            "suffix",
            "gapped_edge",
            "fuzzy_full",
            "fuzzy_prefix",
            "fuzzy_suffix",
        }
        assert md[compact.raw_start : compact.raw_end].startswith(
            "every violet glim should make sure it reaches the zero shimmer error. While more"
        )

    def test_compact_math_line_does_not_absorb_following_line(self) -> None:
        md = "$a+b+c+d$\nNext line after math."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=["a + b + c + d", "Next line after math."],
        )

        first_fragment = payload["lines"][0]["markdown_fragments"][0]
        second_fragment = payload["lines"][1]["markdown_fragments"][0]
        first_offsets = first_fragment["markdown_offsets"]
        second_offsets = second_fragment["markdown_offsets"]
        first_text = md[first_offsets["start"] : first_offsets["end"]]
        second_text = md[second_offsets["start"] : second_offsets["end"]]
        assert first_text == "$a+b+c+d$"
        assert second_text == "Next line after math."
        assert "Next line" not in first_text

    def test_bounded_unmatched_middle_line_uses_markdown_between_anchors(self) -> None:
        md = "Start anchor.\n$$\na^2 + b^2 = c^2\n$$\nEnd anchor."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=[
                "Start anchor.",
                "@@@@",
                "End anchor.",
            ],
        )

        fragments = [
            md[
                line["markdown_fragments"][0]["markdown_offsets"]["start"] : line[
                    "markdown_fragments"
                ][0]["markdown_offsets"]["end"]
            ]
            if line["markdown_fragments"]
            else None
            for line in payload["lines"]
        ]
        assert fragments == [
            "Start anchor.",
            "$$\na^2 + b^2 = c^2\n$$",
            "End anchor.",
        ]

    def test_unbounded_unmatched_line_remains_unmapped(self) -> None:
        md = "$$\na^2 + b^2 = c^2\n$$\nEnd anchor."
        payload = _build_page_alignment_for_fragment_lines(
            markdown_text=md,
            line_texts=[
                "@@@@",
                "End anchor.",
            ],
        )

        assert payload["lines"][0]["markdown_fragments"] == []
        offsets = payload["lines"][1]["markdown_fragments"][0]["markdown_offsets"]
        assert md[offsets["start"] : offsets["end"]] == "End anchor."

    def test_unmapped_pdf_lines_remain_present(self) -> None:
        pdf_bytes = _build_pdf_bytes(["A mapped OCR line.", "A raw PDF line."])
        md = "A mapped OCR line."

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=md,
            ocr_blocks=[
                [
                    _ocr_block(
                        index=0,
                        content=md,
                        bbox_2d=_bbox_as_ocr_1000_units(pdf_bytes, 0),
                    )
                ]
            ],
            source_pdf=pdf_bytes,
        )

        assert len(payload["lines"]) == 2
        assert payload["lines"][1]["text"] == "A raw PDF line."
        assert payload["lines"][1]["markdown_fragments"] == []

    def test_page_shard_json_serializable(self) -> None:
        source_fixture = alignment_source_fixture(
            "A sentence.\n\n```python\ncode()\n```\n\nAnother sentence."
        )
        assert [block["content"] for block in source_fixture.ocr_blocks[0]] == [
            "A sentence.",
            "```python",
            "code()",
            "```",
            "Another sentence.",
        ]

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=source_fixture.markdown_text,
            ocr_blocks=source_fixture.ocr_blocks,
            source_pdf=source_fixture.source_pdf,
        )

        # Should be fully JSON-serializable.
        serialized = json.dumps(payload)
        deserialized = json.loads(serialized)
        assert deserialized["version"] == SELECTION_ALIGNMENT_SHARD_VERSION
        assert len(deserialized["lines"]) == 5
