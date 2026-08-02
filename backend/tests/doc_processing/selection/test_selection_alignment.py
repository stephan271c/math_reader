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
from uuid import UUID

import pymupdf
import pytest

import doc_processing.layout.alignment.fragment_span_builder as fragment_builder_module
import doc_processing.selection.alignment as alignment_module
from doc_processing.layout.alignment.alignment_policy import (
    ALIGNMENT_NORMALIZATION_PROFILE_ID,
    ALIGNMENT_POLICY_ID,
    ALIGNMENT_POLICY_PROVENANCE_VERSION,
)
from doc_processing.layout.artifacts.bbox_index import (
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBlocksPayload,
    OcrPageBlocks,
    OcrTextBlock,
    OcrTextBlockLabel,
)
from doc_processing.layout.layout_region_types import (
    DocumentFragmentSpan,
    LineRegion,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    build_pdf_line_index,
    normalize_geometry_match_text,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.selection.alignment import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION,
    AlignmentBuildInvariantError,
    build_alignment_page_shard_from_fragments,
    iter_alignment_page_shards,
)
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from doc_processing.selection.source_hashes import ArtifactSourceDigests
from tests.alignment_fixtures import alignment_source_fixture

_SYNTHETIC_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000001")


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
) -> OcrTextBlock:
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


def test_alignment_source_snapshot_allows_blank_page_with_retained_ocr_elsewhere() -> (
    None
):
    markdown_text = "Retained OCR line."
    source_pdf = _build_multi_page_pdf_bytes([[], [markdown_text]])
    ocr_blocks: OcrBlocksPayload = [[], [_ocr_block(index=0, content=markdown_text)]]

    snapshot = AlignmentSourceSnapshot(
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        content=CanonicalOcrContent(
            markdown=markdown_text,
            blocks=ocr_blocks,
        ),
        source_pdf=source_pdf,
    )

    assert snapshot.pipeline_generation_id == _SYNTHETIC_GENERATION_ID


def test_alignment_snapshot_requires_uuid_generation() -> None:
    content = CanonicalOcrContent(
        markdown="Canonical OCR",
        blocks=[[_ocr_block(index=0, content="Canonical OCR")]],
    )
    with pytest.raises(TypeError, match="pipeline_generation_id"):
        AlignmentSourceSnapshot(
            pipeline_generation_id="not-a-uuid",  # type: ignore[arg-type]
            content=content,
            source_pdf=b"%PDF-1.4 canonical",
        )


def test_artifact_source_digests_accept_canonical_sha256() -> None:
    canonical_digest = "0123456789abcdef" * 4

    digests = ArtifactSourceDigests(
        ocr_markdown_sha256=canonical_digest,
        ocr_blocks_sha256=None,
        source_pdf_sha256=None,
    )

    assert digests.ocr_markdown_sha256 == canonical_digest


@pytest.mark.parametrize(
    "digest",
    [
        "a" * 63,
        "a" * 65,
        "+" + "a" * 63,
        "-" + "a" * 63,
        "0x" + "a" * 62,
        "A" * 64,
        "a" * 63 + "g",
    ],
)
def test_artifact_source_digests_reject_noncanonical_sha256(digest: str) -> None:
    with pytest.raises(ValueError, match="ArtifactSourceDigests.ocr_markdown_sha256"):
        ArtifactSourceDigests(
            ocr_markdown_sha256=digest,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,
        )


def test_hashing_and_alignment_borrow_canonical_blocks_without_copying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown_text = "Borrowed canonical OCR."
    source_pdf = _build_pdf_bytes([markdown_text])
    content = CanonicalOcrContent(
        markdown=markdown_text,
        blocks=_ocr_blocks_for_pdf_text(source_pdf, markdown_text),
    )
    real_copy_blocks = CanonicalOcrContent.copy_blocks
    blocks_before = real_copy_blocks(content)

    def unexpected_copy(_content: CanonicalOcrContent) -> OcrBlocksPayload:
        raise AssertionError("read-only OCR consumer requested a mutable copy")

    monkeypatch.setattr(CanonicalOcrContent, "copy_blocks", unexpected_copy)

    source = AlignmentSourceSnapshot(
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        content=content,
        source_pdf=source_pdf,
    )
    shards = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=source,
            pdf_line_index=build_pdf_line_index(source_pdf),
        )
    )

    assert len(shards) == 1
    assert shards[0].pipeline_generation_id == source.pipeline_generation_id
    assert [line["text"] for line in shards[0].alignment_json["lines"]] == [
        markdown_text
    ]
    assert real_copy_blocks(content) == blocks_before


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
        evidence_kind="coarse",
    )

    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=20.0)],
            lines=[line],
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


def test_duplicate_fragment_offsets_merge_provenance_without_duplicate_truth() -> None:
    markdown_text = "Alpha beta."
    line = _pdf_line(text=markdown_text, bbox_2d=[0, 0, 100, 20])
    common_region: dict[str, object] = {
        "global_line_index": 0,
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0, 0, 100, 20],
        "text_excerpt": markdown_text,
        "match_mode": "inferred",
    }
    fragments = [
        DocumentFragmentSpan(
            start=0,
            end=len(markdown_text),
            pdf_block_region=None,
            ocr_block_region=None,
            line_regions=(
                cast(LineRegion, {**common_region, "inference_reason": reason}),
            ),
            evidence_kind="coarse",
        )
        for reason in ("fuzzy_anchor", "gapped_edge")
    ]

    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=20.0)],
            lines=[line],
        ),
        fragment_spans=fragments,
    )

    [fragment] = shard.alignment_json["lines"][0]["markdown_fragments"]
    assert fragment["provenance"] == {
        "stages": ["fuzzy_or_approximate_evidence", "gapped_edge_recovery"],
        "unanchored_interpolation": False,
    }


def _ocr_blocks_for_pdf_text(pdf_bytes: bytes, content: str) -> OcrBlocksPayload:
    line_index = build_pdf_line_index(pdf_bytes)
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
        iter_alignment_page_shards(
            document_id=document_id,
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                content=CanonicalOcrContent(
                    markdown=markdown_text,
                    blocks=ocr_blocks,
                ),
                source_pdf=source_pdf,
            ),
            pdf_line_index=build_pdf_line_index(source_pdf),
        )
    )
    assert len(shards) == 1
    return shards[0].alignment_json


def _build_page_alignment_for_fragment_lines(
    *,
    markdown_text: str,
    line_texts: list[str],
    line_region_overrides: list[dict[str, object]] | None = None,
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
                **(
                    line_region_overrides[index]
                    if line_region_overrides is not None
                    else {}
                ),
            },
        )
        for index, line in enumerate(lines)
    )
    fragment = DocumentFragmentSpan(
        start=0,
        end=len(markdown_text),
        pdf_block_region=None,
        ocr_block_region=None,
        line_regions=line_regions,
        evidence_kind="coarse",
    )
    shard = build_alignment_page_shard_from_fragments(
        document_id="test-doc",
        page_index=0,
        pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
        markdown_text=markdown_text,
        pdf_line_index=PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=100.0, height=100.0)],
            lines=lines,
        ),
        fragment_spans=[fragment],
    )
    return shard.alignment_json


def test_build_alignment_page_shard_rejects_mismatched_pdf_page_meta() -> None:
    with pytest.raises(AlignmentBuildInvariantError, match="mismatched page_index"):
        build_alignment_page_shard_from_fragments(
            document_id="test-doc",
            page_index=0,
            pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
            markdown_text="",
            pdf_line_index=PdfLineIndex(
                pages=[PdfPageMeta(page_index=1, width=100.0, height=100.0)],
                lines=[],
            ),
            fragment_spans=[],
        )


# ---------------------------------------------------------------------------
# iter_alignment_page_shards
# ---------------------------------------------------------------------------


class TestIterAlignmentPageShards:
    def test_basic_page_shard_structure(self) -> None:
        source_fixture = alignment_source_fixture("First sentence. Second sentence.")

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=source_fixture.markdown_text,
                        blocks=source_fixture.ocr_blocks,
                    ),
                    source_pdf=source_fixture.source_pdf,
                ),
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            )
        )

        assert len(shards) == 1
        shard = shards[0]
        payload = shard.alignment_json
        assert shard.page_index == 0
        assert payload["version"] == ALIGNMENT_SHARD_VERSION
        assert payload["source_alignment_version"] == ALIGNMENT_VERSION
        assert payload["alignment_policy_id"] == ALIGNMENT_POLICY_ID
        assert (
            payload["alignment_policy_provenance_version"]
            == ALIGNMENT_POLICY_PROVENANCE_VERSION
        )
        assert payload["normalization_profile_id"] == ALIGNMENT_NORMALIZATION_PROFILE_ID
        assert payload["pdf_line_index_version"] == PDF_LINE_INDEX_VERSION
        assert payload["document_id"] == "test-doc"
        assert payload["page_index"] == 0
        assert payload["pipeline_generation_id"] == str(_SYNTHETIC_GENERATION_ID)
        assert "source_hashes" not in payload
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

    def test_pipeline_generation_is_preserved(self) -> None:
        source_fixture = alignment_source_fixture("Test.")

        shard1 = next(
            iter_alignment_page_shards(
                document_id="doc1",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=source_fixture.markdown_text,
                        blocks=source_fixture.ocr_blocks,
                    ),
                    source_pdf=source_fixture.source_pdf,
                ),
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            )
        )
        shard2 = next(
            iter_alignment_page_shards(
                document_id="doc2",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=source_fixture.markdown_text,
                        blocks=source_fixture.ocr_blocks,
                    ),
                    source_pdf=source_fixture.source_pdf,
                ),
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            )
        )

        assert shard1.pipeline_generation_id == shard2.pipeline_generation_id

    def test_snapshot_ocr_blocks_do_not_drift_after_caller_mutation(self) -> None:
        md = "Stable OCR line."
        pdf_bytes = _build_pdf_bytes([md])
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, md)
        source = AlignmentSourceSnapshot(
            pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
            content=CanonicalOcrContent(
                markdown=md,
                blocks=blocks,
            ),
            source_pdf=pdf_bytes,
        )
        expected_generation_id = source.pipeline_generation_id

        first_block = cast(OcrTextBlock, blocks[0][0])
        first_block["content"] = "Mutated OCR line."
        blocks.append([_ocr_block(index=1, content="Injected OCR page.")])

        returned_blocks = source.content.copy_blocks()
        assert returned_blocks[0][0]["content"] == md
        returned_first_block = cast(OcrTextBlock, returned_blocks[0][0])
        returned_first_block["content"] = "Direct mutation."
        returned_first_block.update({"content": "Merged OCR line."})
        returned_blocks.append([_ocr_block(index=1, content="Returned OCR page.")])

        assert source.content.copy_blocks()[0][0]["content"] == md
        assert source.content.page_count == 1
        assert source.content.copy_blocks()[0][0]["content"] == md

        shards = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=source,
                pdf_line_index=build_pdf_line_index(pdf_bytes),
            )
        )

        assert len(shards) == 1
        assert shards[0].pipeline_generation_id == expected_generation_id
        assert shards[0].alignment_json["pipeline_generation_id"] == str(
            expected_generation_id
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

        assert payload["version"] == ALIGNMENT_SHARD_VERSION
        assert payload["source_alignment_version"] == ALIGNMENT_VERSION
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
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=blocks,
                    ),
                    source_pdf=pdf_bytes,
                ),
                pdf_line_index=build_pdf_line_index(pdf_bytes),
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
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=ocr_blocks,
                    ),
                    source_pdf=pdf_bytes,
                ),
                pdf_line_index=pdf_line_index,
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
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=blocks,
                    ),
                    source_pdf=pdf_bytes,
                ),
                pdf_line_index=build_pdf_line_index(pdf_bytes),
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
        assert fragments[0]["provenance"] == {
            "stages": ["direct_or_compact_evidence"],
            "unanchored_interpolation": False,
        }

    def test_candidate_generation_has_no_runtime_policy_switch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source_fixture = alignment_source_fixture("Alpha beta gamma.")
        observed: list[dict[str, object]] = []
        original = fragment_builder_module.line_span_candidates_for_lines

        def recording_candidates(*args: object, **kwargs: object) -> object:
            observed.append(kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(
            fragment_builder_module,
            "line_span_candidates_for_lines",
            recording_candidates,
        )

        list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=source_fixture.markdown_text,
                        blocks=source_fixture.ocr_blocks,
                    ),
                    source_pdf=source_fixture.source_pdf,
                ),
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            )
        )

        assert observed
        assert all("policy_id" not in kwargs for kwargs in observed)

    def test_canonical_strategy_expands_only_the_envelope(self) -> None:
        selected = "selected core"
        markdown = f"Prefix {selected} suffix."
        pdf_bytes = _build_pdf_bytes([selected])
        blocks = _ocr_blocks_for_pdf_text(pdf_bytes, markdown)

        payload = _page_alignment_json(
            document_id="test-doc",
            markdown_text=markdown,
            ocr_blocks=blocks,
            source_pdf=pdf_bytes,
        )

        [fragment] = payload["lines"][0]["markdown_fragments"]
        assert fragment["markdown_offsets"] == {
            "start": 0,
            "end": len(markdown),
        }
        core_offsets = fragment["context"]["core_markdown_offsets"]
        assert markdown[core_offsets["start"] : core_offsets["end"]] == selected
        assert fragment["context"]["envelope_kind"] == "containing_sentence"

    def test_canonical_strategy_reaches_final_multiline_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        observed: list[dict[str, object]] = []
        original = alignment_module.line_span_candidates_for_lines

        def recording_candidates(*args: object, **kwargs: object) -> object:
            observed.append(kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(
            alignment_module,
            "line_span_candidates_for_lines",
            recording_candidates,
        )

        payload = _build_page_alignment_for_fragment_lines(
            markdown_text="Alpha $x + y$\nBeta $z$ conclusion.",
            line_texts=["Alpha x + y", "Beta z conclusion."],
        )

        assert observed
        assert all("policy_id" not in kwargs for kwargs in observed)
        assert payload["alignment_policy_id"] == ALIGNMENT_POLICY_ID
        assert all(
            "final_multiline_split" in fragment["provenance"]["stages"]
            for line in payload["lines"]
            for fragment in line["markdown_fragments"]
        )

    @pytest.mark.parametrize(
        ("match_mode", "inference_reason", "anchor_status", "expected_stage"),
        [
            ("direct", None, None, "direct_or_compact_evidence"),
            ("inferred", "fuzzy_anchor", None, "fuzzy_or_approximate_evidence"),
            ("inferred", "gapped_edge", None, "gapped_edge_recovery"),
            ("inferred", "anchor_interpolation", "anchored", "anchored_interpolation"),
            (
                "inferred",
                "anchor_interpolation",
                "unanchored",
                "unanchored_interpolation",
            ),
        ],
    )
    def test_single_line_fragment_records_evidence_provenance(
        self,
        match_mode: str,
        inference_reason: str | None,
        anchor_status: str | None,
        expected_stage: str,
    ) -> None:
        overrides: dict[str, object] = {"match_mode": match_mode}
        if inference_reason is not None:
            overrides["inference_reason"] = inference_reason
        if anchor_status is not None:
            overrides["interpolation_anchor_status"] = anchor_status

        payload = _build_page_alignment_for_fragment_lines(
            markdown_text="Alpha.",
            line_texts=["Alpha."],
            line_region_overrides=[overrides],
        )

        provenance = payload["lines"][0]["markdown_fragments"][0]["provenance"]
        assert provenance["stages"] == [expected_stage]
        assert provenance["unanchored_interpolation"] is (
            expected_stage == "unanchored_interpolation"
        )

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
        assert "final_multiline_split" in first_fragment["provenance"]["stages"]
        assert "final_multiline_split" in second_fragment["provenance"]["stages"]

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
        assert payload["lines"][1]["markdown_fragments"][0]["provenance"] == {
            "stages": [
                "fuzzy_or_approximate_evidence",
                "anchored_interpolation",
                "final_multiline_split",
            ],
            "unanchored_interpolation": False,
        }

    def test_production_interpolation_reaches_serializer_as_authoritative_evidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        line_texts = [
            "Leading outside.",
            "Start anchor.",
            "@@@@",
            "End anchor.",
            "Trailing outside.",
        ]
        md = "Start anchor.\n$$\na^2 + b^2 = c^2\n$$\nEnd anchor."
        pdf_bytes = _build_pdf_bytes(line_texts)
        pdf_line_index = build_pdf_line_index(pdf_bytes)
        covered_lines = pdf_line_index.lines[1:4]
        blocks: OcrBlocksPayload = [
            [
                _ocr_block(
                    index=0,
                    content=md,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        pdf_line_index,
                        _union_bbox(*(line.bbox_2d for line in covered_lines)),
                    ),
                )
            ]
        ]
        produced_fragments: list[DocumentFragmentSpan] = []
        original_builder = alignment_module.build_pdf_backed_page_fragment_spans

        def recording_builder(*args: object, **kwargs: object) -> object:
            fragments, next_cursor = original_builder(*args, **kwargs)
            produced_fragments.extend(fragments)
            return fragments, next_cursor

        monkeypatch.setattr(
            alignment_module,
            "build_pdf_backed_page_fragment_spans",
            recording_builder,
        )
        monkeypatch.setattr(
            alignment_module,
            "line_span_candidates_for_lines",
            lambda *_args, **_kwargs: pytest.fail(
                "authoritative production fragment was rematched"
            ),
        )
        monkeypatch.setattr(
            alignment_module,
            "_split_multiline_fragment_by_pdf_lines",
            lambda *_args, **_kwargs: pytest.fail(
                "authoritative production fragment reached the final multiline "
                "rematcher"
            ),
        )

        [shard] = list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_SYNTHETIC_GENERATION_ID,
                    content=CanonicalOcrContent(markdown=md, blocks=blocks),
                    source_pdf=pdf_bytes,
                ),
                pdf_line_index=pdf_line_index,
            )
        )

        authoritative = [
            fragment
            for fragment in produced_fragments
            if fragment.evidence_kind == "authoritative_line_slices"
        ]
        assert len(authoritative) == 1
        [middle_fragment] = authoritative
        [assignment] = middle_fragment.line_assignments
        assert (
            assignment.global_line_index,
            assignment.start,
            assignment.end,
            assignment.core_start,
            assignment.core_end,
        ) == (2, 17, 32, 17, 32)
        assert middle_fragment.line_regions == (
            {
                "page_index": 0,
                "block_index": covered_lines[1].block_index,
                "line_index": covered_lines[1].line_index,
                "global_line_index": 2,
                "bbox_2d": covered_lines[1].bbox_2d.to_list(),
                "text_excerpt": "@@@@",
                "match_mode": "inferred",
                "inference_reason": "anchor_interpolation",
                "geometry_relation": "contained",
                "interpolation_anchor_status": "anchored",
            },
        )

        expected_fragments = [
            [],
            [
                {
                    "markdown_offsets": {"start": 0, "end": 13},
                    "provenance": {
                        "stages": ["direct_or_compact_evidence"],
                        "unanchored_interpolation": False,
                    },
                    "context": {
                        "core_markdown_offsets": {"start": 0, "end": 13},
                        "envelope_kind": "containing_sentence",
                    },
                }
            ],
            [
                {
                    "markdown_offsets": {"start": 17, "end": 32},
                    "provenance": {
                        "stages": ["anchored_interpolation"],
                        "unanchored_interpolation": False,
                    },
                    "context": {
                        "core_markdown_offsets": {"start": 17, "end": 32},
                        "envelope_kind": "core",
                    },
                }
            ],
            [
                {
                    "markdown_offsets": {"start": 14, "end": 47},
                    "provenance": {
                        "stages": ["direct_or_compact_evidence"],
                        "unanchored_interpolation": False,
                    },
                    "context": {
                        "core_markdown_offsets": {"start": 36, "end": 47},
                        "envelope_kind": "containing_sentence",
                    },
                }
            ],
            [],
        ]
        assert [
            {
                "global_line_index": line["global_line_index"],
                "page_index": line["page_index"],
                "block_index": line["block_index"],
                "line_index": line["line_index"],
                "bbox_2d": line["bbox_2d"],
                "text": line["text"],
                "markdown_fragments": line["markdown_fragments"],
                "match_modes": line["match_modes"],
            }
            for line in shard.alignment_json["lines"]
        ] == [
            {
                "global_line_index": line.global_line_index,
                "page_index": line.page_index,
                "block_index": line.block_index,
                "line_index": line.line_index,
                "bbox_2d": line.bbox_2d.to_list(),
                "text": line.text,
                "markdown_fragments": expected_fragments[index],
                "match_modes": (
                    []
                    if index in {0, 4}
                    else ["inferred"]
                    if index == 2
                    else ["direct"]
                ),
            }
            for index, line in enumerate(pdf_line_index.lines)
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
        assert deserialized["version"] == ALIGNMENT_SHARD_VERSION
        assert len(deserialized["lines"]) == 5
