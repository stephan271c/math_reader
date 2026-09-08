from __future__ import annotations

from doc_processing.selection.resolution import (
    SelectionOffsets,
    resolve_from_alignment_index,
)
from tests.selection_builders import (
    alignment_line,
    alignment_page,
    mapped_fragment,
    rect,
    selection_geometry,
    selection_page,
)


def test_resolve_from_alignment_index_uses_contiguous_markdown_span_for_line_group():
    markdown = "First sentence. Second sentence."
    alignment = alignment_page(
        [
            alignment_line(
                "First sentence.",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        "First sentence.",
                        start=0,
                        end=15,
                        sentence_indices=[0],
                    ),
                    mapped_fragment(
                        "Second",
                        start=16,
                        end=22,
                        sentence_indices=[1],
                    ),
                ],
            ),
            alignment_line(
                "Second sentence.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        "First",
                        start=0,
                        end=5,
                        sentence_indices=[0],
                    ),
                    mapped_fragment(
                        "Second sentence.",
                        start=16,
                        end=32,
                        sentence_indices=[1],
                    ),
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text="First sentence. Second sentence.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.raw_line_count == 0
    assert result.debug_metrics.inpainting_accepted_gap_count == 0
    assert result.debug_metrics.inpainting_crossing_gap_count == 0
    assert result.debug_metrics.raw_edge_outcome_reason == "raw_fully_explained"


def test_resolve_from_alignment_index_fills_bounded_middle_gap_from_markdown_span():
    markdown = "Match 0.\nMiddle clean markdown.\nMatch 2."
    last_start = markdown.index("Match 2.")
    alignment = alignment_page(
        [
            alignment_line(
                "Match 0.",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        "Match 0.",
                        start=0,
                        end=len("Match 0."),
                        sentence_indices=[0],
                    )
                ],
            ),
            alignment_line(
                "Raw OCR middle line",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
            alignment_line(
                "Match 2.",
                global_line_index=2,
                line_index=2,
                bbox_2d=(0, 40, 100, 60),
                markdown_fragments=[
                    mapped_fragment(
                        "Match 2.",
                        start=last_start,
                        end=len(markdown),
                        sentence_indices=[2],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=60)])),
        raw_text="Match 0. Raw OCR middle line Match 2.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))
    assert result.sentence_indices == (0, 1, 2)
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.inpainting_accepted_gap_count == 1
    assert result.debug_metrics.mapped_line_count == 3
    assert result.debug_metrics.raw_line_count == 0
    assert result.debug_metrics.raw_edge_outcome_reason == (
        "inpainted_markdown_preserved"
    )


def test_resolve_from_alignment_index_preserves_raw_outside_bounded_span():
    markdown = "Mapped A.\nInferred markdown middle.\nMapped B."
    second_start = markdown.index("Mapped B.")
    alignment = alignment_page(
        [
            alignment_line("Raw prefix 0", global_line_index=0),
            alignment_line(
                "Raw prefix 1",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
            alignment_line(
                "Mapped A.",
                global_line_index=2,
                line_index=2,
                bbox_2d=(0, 40, 100, 60),
                markdown_fragments=[
                    mapped_fragment(
                        "Mapped A.",
                        start=0,
                        end=len("Mapped A."),
                        sentence_indices=[0],
                    )
                ],
            ),
            alignment_line(
                "Raw middle",
                global_line_index=3,
                line_index=3,
                bbox_2d=(0, 60, 100, 80),
            ),
            alignment_line(
                "Mapped B.",
                global_line_index=4,
                line_index=4,
                bbox_2d=(0, 80, 100, 100),
                markdown_fragments=[
                    mapped_fragment(
                        "Mapped B.",
                        start=second_start,
                        end=len(markdown),
                        sentence_indices=[2],
                    )
                ],
            ),
            alignment_line(
                "Raw suffix",
                global_line_index=5,
                line_index=5,
                bbox_2d=(0, 100, 100, 120),
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=120)])),
        raw_text="Raw prefix 0 Raw prefix 1 Mapped A. Raw middle Mapped B. Raw suffix",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == (
        "Raw prefix 0 Raw prefix 1 "
        "Mapped A.\nInferred markdown middle.\nMapped B. Raw suffix"
    )
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))
    assert result.resolution_method == "alignment_mixed"
    assert result.debug_metrics.inpainting_accepted_gap_count == 1
    assert result.debug_metrics.mapped_line_count == 3
    assert result.debug_metrics.raw_line_count == 3
    assert result.debug_metrics.raw_edge_outcome_reason == (
        "inpainted_markdown_preserved"
    )


def test_resolve_from_alignment_index_keeps_single_mapped_line_mixed_fallback():
    markdown = "Only mapped line."
    alignment = alignment_page(
        [
            alignment_line("Raw before", global_line_index=0),
            alignment_line(
                "Only mapped line.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        markdown,
                        start=0,
                        end=len(markdown),
                        sentence_indices=[0],
                    )
                ],
            ),
            alignment_line(
                "Raw after",
                global_line_index=2,
                line_index=2,
                bbox_2d=(0, 40, 100, 60),
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=60)])),
        raw_text="Raw before Only mapped line. Raw after",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "Raw before Only mapped line. Raw after"
    assert result.resolution_method == "alignment_mixed"


def test_resolve_from_alignment_index_inpaints_large_bounded_span():
    markdown = "A" + ("x" * 1998) + "B"
    alignment = alignment_page(
        [
            alignment_line(
                "A",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment("A", start=0, end=1, sentence_indices=[0])
                ],
            ),
            alignment_line(
                "short raw middle",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
            alignment_line(
                "B",
                global_line_index=2,
                line_index=2,
                bbox_2d=(0, 40, 100, 60),
                markdown_fragments=[
                    mapped_fragment("B", start=1999, end=2000, sentence_indices=[1])
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=60)])),
        raw_text="A short raw middle B",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.inpainting_accepted_gap_count == 1
    assert result.debug_metrics.inpainting_rejected_gap_count == 0
    assert result.debug_metrics.raw_line_count == 0


def test_resolve_from_alignment_index_inpaints_every_ordered_anchor_gap():
    markdown = "A" + ("x" * 998) + "B C"
    alignment = alignment_page(
        [
            alignment_line(
                "A",
                global_line_index=0,
                markdown_fragments=[mapped_fragment("A", start=0, end=1)],
            ),
            alignment_line(
                "raw gap",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
            alignment_line(
                "B",
                global_line_index=2,
                line_index=2,
                bbox_2d=(0, 40, 100, 60),
                markdown_fragments=[mapped_fragment("B", start=999, end=1000)],
            ),
            alignment_line(
                "C",
                global_line_index=3,
                line_index=3,
                bbox_2d=(0, 60, 100, 80),
                markdown_fragments=[mapped_fragment("C", start=1001, end=1002)],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=80)])),
        raw_text="A raw gap B C",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.debug_metrics.inpainting_gap_count == 2
    assert result.debug_metrics.inpainting_rejected_gap_count == 0
    assert result.debug_metrics.inpainting_accepted_gap_count == 2
    assert result.debug_metrics.inpainting_rejected_gap_count == (
        result.debug_metrics.inpainting_crossing_gap_count
        + result.debug_metrics.inpainting_over_budget_gap_count
    )
    assert result.debug_metrics.inpainting_gap_count == (
        result.debug_metrics.inpainting_accepted_gap_count
        + result.debug_metrics.inpainting_rejected_gap_count
    )
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))


def test_resolve_from_alignment_index_deduplicates_shared_context_envelope() -> None:
    markdown = "Alpha beta gamma delta."
    shared = mapped_fragment(markdown, start=0, end=len(markdown))
    shared["context"] = {
        "core_markdown_offsets": {"start": 0, "end": len(markdown)},
        "envelope_kind": "adjacent_sentences",
    }
    alignment = alignment_page(
        [
            alignment_line(
                "Alpha beta",
                global_line_index=0,
                markdown_fragments=[shared],
            ),
            alignment_line(
                "gamma delta.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[shared],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text=markdown,
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.debug_metrics.mapped_line_count == 2
    assert result.debug_metrics.inpainting_accepted_gap_count == 0
    assert result.debug_metrics.inpainting_crossing_gap_count == 0
    assert result.debug_metrics.alignment_context_widened is True


def test_resolve_from_alignment_index_orders_overlapping_envelopes_by_core() -> None:
    markdown = "Alpha sentence. Beta sentence. Gamma sentence."
    beta_start = markdown.index("Beta")
    gamma_start = markdown.index("Gamma")
    first = mapped_fragment(markdown[:gamma_start], start=0, end=gamma_start)
    first["context"] = {
        "core_markdown_offsets": {"start": 0, "end": len("Alpha sentence.")},
        "envelope_kind": "adjacent_sentences",
    }
    second = mapped_fragment(markdown[beta_start:], start=beta_start, end=len(markdown))
    second["context"] = {
        "core_markdown_offsets": {
            "start": gamma_start,
            "end": len(markdown),
        },
        "envelope_kind": "adjacent_sentences",
    }
    alignment = alignment_page(
        [
            alignment_line(
                "Alpha sentence.",
                global_line_index=0,
                markdown_fragments=[first],
            ),
            alignment_line(
                "Gamma sentence.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[second],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text="Alpha sentence. Gamma sentence.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.debug_metrics.mapped_line_count == 2
    assert result.debug_metrics.inpainting_crossing_gap_count == 0
    assert result.debug_metrics.alignment_context_widened is True


def test_resolve_from_alignment_index_retries_rejected_envelope_core() -> None:
    raw_text = "selected core"
    prefix = "Context " * 20
    suffix = " suffix" * 20
    markdown = f"{prefix}{raw_text}{suffix}"
    core_start = len(prefix)
    core_end = core_start + len(raw_text)
    fragment = mapped_fragment(markdown, start=0, end=len(markdown))
    fragment["context"] = {
        "core_markdown_offsets": {"start": core_start, "end": core_end},
        "envelope_kind": "containing_sentence",
    }
    alignment = alignment_page(
        [
            alignment_line(
                raw_text,
                global_line_index=0,
                markdown_fragments=[fragment],
            )
        ]
    )
    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=20)])),
        raw_text=raw_text,
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == raw_text
    assert result.resolution_method == "alignment"
    assert result.source_offsets == SelectionOffsets(start=core_start, end=core_end)
    assert result.debug_metrics.fell_back_to_raw is False
    assert result.debug_metrics.alignment_context_widened is False


def test_resolve_from_alignment_index_inpaints_long_selected_multiline_block() -> None:
    top = "Top anchor."
    bottom = "Bottom anchor."
    middle_lines = [
        f"Intermediate selected line {index} " + ("content " * 15) for index in range(8)
    ]
    selected_parts = [top, *middle_lines, bottom]
    markdown = " ".join(selected_parts)
    bottom_start = markdown.index(bottom)
    assert bottom_start - len(top) > 512
    lines = [
        alignment_line(
            top,
            global_line_index=0,
            markdown_fragments=[mapped_fragment(top, start=0, end=len(top))],
        )
    ]
    lines.extend(
        alignment_line(
            text,
            global_line_index=index,
            line_index=index,
            bbox_2d=(0, index * 20, 100, (index + 1) * 20),
        )
        for index, text in enumerate(middle_lines, start=1)
    )
    bottom_index = len(middle_lines) + 1
    lines.append(
        alignment_line(
            bottom,
            global_line_index=bottom_index,
            line_index=bottom_index,
            bbox_2d=(0, bottom_index * 20, 100, (bottom_index + 1) * 20),
            markdown_fragments=[
                mapped_fragment(
                    bottom,
                    start=bottom_start,
                    end=len(markdown),
                )
            ],
        )
    )

    result = resolve_from_alignment_index(
        alignment=alignment_page(lines),
        pages=selection_geometry(
            selection_page(rects=[rect(x1=100, y1=(bottom_index + 1) * 20)])
        ),
        raw_text=markdown,
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.inpainting_accepted_gap_count == 1
    assert result.debug_metrics.inpainting_rejected_gap_count == 0
    assert result.debug_metrics.mapped_line_count == len(selected_parts)
    assert result.debug_metrics.raw_line_count == 0


def test_resolve_from_alignment_index_inpaints_each_rectangle_without_bridging() -> (
    None
):
    first_top = "First top."
    first_middle = "First clean markdown middle."
    first_bottom = "First bottom."
    unselected = "UNSELECTED MARKDOWN BETWEEN RECTANGLES."
    second_top = "Second top."
    second_middle = "Second clean markdown middle."
    second_bottom = "Second bottom."
    markdown = "\n".join(
        (
            first_top,
            first_middle,
            first_bottom,
            unselected,
            second_top,
            second_middle,
            second_bottom,
        )
    )
    first_bottom_start = markdown.index(first_bottom)
    second_top_start = markdown.index(second_top)
    second_bottom_start = markdown.index(second_bottom)
    lines = [
        alignment_line(
            first_top,
            global_line_index=0,
            bbox_2d=(0, 0, 100, 20),
            markdown_fragments=[
                mapped_fragment(first_top, start=0, end=len(first_top))
            ],
        ),
        alignment_line(
            "First raw PDF middle.",
            global_line_index=1,
            line_index=1,
            bbox_2d=(0, 20, 100, 40),
        ),
        alignment_line(
            first_bottom,
            global_line_index=2,
            line_index=2,
            bbox_2d=(0, 40, 100, 60),
            markdown_fragments=[
                mapped_fragment(
                    first_bottom,
                    start=first_bottom_start,
                    end=first_bottom_start + len(first_bottom),
                )
            ],
        ),
        alignment_line(
            second_top,
            global_line_index=3,
            line_index=3,
            bbox_2d=(0, 80, 100, 100),
            markdown_fragments=[
                mapped_fragment(
                    second_top,
                    start=second_top_start,
                    end=second_top_start + len(second_top),
                )
            ],
        ),
        alignment_line(
            "Second raw PDF middle.",
            global_line_index=4,
            line_index=4,
            bbox_2d=(0, 100, 100, 120),
        ),
        alignment_line(
            second_bottom,
            global_line_index=5,
            line_index=5,
            bbox_2d=(0, 120, 100, 140),
            markdown_fragments=[
                mapped_fragment(
                    second_bottom,
                    start=second_bottom_start,
                    end=second_bottom_start + len(second_bottom),
                )
            ],
        ),
    ]

    result = resolve_from_alignment_index(
        alignment=alignment_page(lines),
        pages=selection_geometry(
            selection_page(
                rects=[
                    rect(x1=100, y1=60),
                    rect(x1=100, y0=80, y1=140),
                ]
            )
        ),
        raw_text=(
            "First top. First raw PDF middle. First bottom. "
            "Second top. Second raw PDF middle. Second bottom."
        ),
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == (
        "First top.\nFirst clean markdown middle.\nFirst bottom. "
        "Second top.\nSecond clean markdown middle.\nSecond bottom."
    )
    assert unselected not in result.text
    assert "raw PDF middle" not in result.text
    assert result.resolution_method == "alignment"
    assert result.source_offsets == SelectionOffsets(start=None, end=None)
    assert result.debug_metrics.inpainting_accepted_gap_count == 2
    assert result.debug_metrics.inpainting_rejected_gap_count == 0
    assert result.debug_metrics.mapped_line_count == 6
    assert result.debug_metrics.raw_line_count == 0


def test_overlapping_rectangles_assign_shared_line_to_first_canonical_owner() -> None:
    markdown = "First.\nINPAINTED.\nShared.\nSecond."
    shared_start = markdown.index("Shared.")
    second_start = markdown.index("Second.")
    alignment = alignment_page(
        [
            alignment_line(
                "First.",
                global_line_index=0,
                bbox_2d=(0, 0, 100, 20),
                markdown_fragments=[mapped_fragment("First.", start=0, end=6)],
            ),
            alignment_line(
                "Shared.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        markdown[shared_start:second_start],
                        start=shared_start,
                        end=second_start,
                    )
                ],
            ),
            alignment_line(
                "Second.",
                global_line_index=2,
                line_index=2,
                bbox_2d=(0, 40, 100, 60),
                markdown_fragments=[
                    mapped_fragment(
                        "Second.",
                        start=second_start,
                        end=len(markdown),
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(
            selection_page(
                # Deliberately reversed: geometry, not input order, owns precedence.
                rects=[
                    rect(x1=100, y0=21, y1=60),
                    rect(x1=100, y0=0, y1=39),
                ]
            )
        ),
        raw_text="First. Shared. Second.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "First.\nINPAINTED.\nShared. Second."
    assert result.source_offsets == SelectionOffsets(start=None, end=None)
    assert result.matched_page_indices == (0,)
    assert [
        (region.global_line_index, region.bbox_2d) for region in result.line_regions
    ] == [
        (0, (0.0, 0.0, 100.0, 20.0)),
        (1, (0.0, 20.0, 100.0, 40.0)),
        (2, (0.0, 40.0, 100.0, 60.0)),
    ]
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.selected_line_count == 3
    assert result.debug_metrics.mapped_line_count == 3
    assert result.debug_metrics.raw_line_count == 0
    assert result.debug_metrics.inpainting_accepted_gap_count == 1
    assert result.debug_metrics.inpainting_rejected_gap_count == 0
    assert result.debug_metrics.inpainting_crossing_gap_count == 0
    assert result.debug_metrics.raw_edge_outcome_reason == (
        "inpainted_markdown_preserved"
    )


def test_resolve_from_alignment_index_deduplicates_context_raw_overlap() -> None:
    markdown = "Context duplicate repeated phrase."
    core_end = len("Context")
    fragment = mapped_fragment(markdown, start=0, end=len(markdown))
    fragment["context"] = {
        "core_markdown_offsets": {"start": 0, "end": core_end},
        "envelope_kind": "containing_sentence",
    }
    alignment = alignment_page(
        [
            alignment_line(
                "Context",
                global_line_index=0,
                markdown_fragments=[fragment],
            ),
            alignment_line(
                "duplicate repeated phrase.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text=markdown,
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.text.count("duplicate repeated phrase") == 1
    assert result.debug_metrics.alignment_context_widened is True


def test_resolve_from_alignment_index_tolerates_tiny_occurrence_core_overlap() -> None:
    markdown = "Alpha middle Beta"
    second_start = markdown.index("le Beta")
    alignment = alignment_page(
        [
            alignment_line(
                "Alpha middle",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        markdown[: len("Alpha middle")],
                        start=0,
                        end=len("Alpha middle"),
                    )
                ],
            ),
            alignment_line(
                "le Beta",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        markdown[second_start:],
                        start=second_start,
                        end=len(markdown),
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text=markdown,
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.debug_metrics.inpainting_crossing_gap_count == 0


def test_nested_occurrence_anchors_in_either_direction_are_not_crossing() -> None:
    markdown = "Alpha middle Beta"
    first = mapped_fragment(markdown, start=0, end=len(markdown))
    first["context"] = {
        "core_markdown_offsets": {"start": 0, "end": len(markdown)},
        "envelope_kind": "containing_sentence",
    }
    second = mapped_fragment(markdown, start=0, end=len(markdown))
    second["context"] = {
        "core_markdown_offsets": {
            "start": markdown.index("middle"),
            "end": markdown.index("middle") + len("middle"),
        },
        "envelope_kind": "containing_sentence",
    }

    for fragments in ((first, second), (second, first)):
        alignment = alignment_page(
            [
                alignment_line(
                    "Alpha middle",
                    global_line_index=0,
                    markdown_fragments=[fragments[0]],
                ),
                alignment_line(
                    "middle Beta",
                    global_line_index=1,
                    line_index=1,
                    bbox_2d=(0, 20, 100, 40),
                    markdown_fragments=[fragments[1]],
                ),
            ]
        )

        result = resolve_from_alignment_index(
            alignment=alignment,
            pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
            raw_text=markdown,
            markdown_text=markdown,
        )

        assert result is not None
        assert result.text == markdown
        assert result.debug_metrics.inpainting_accepted_gap_count == 0
        assert result.debug_metrics.inpainting_crossing_gap_count == 0


def test_adjacent_anchor_gap_cannot_reintroduce_repeated_raw_middle() -> None:
    markdown = "alpha beta"
    alignment = alignment_page(
        [
            alignment_line(
                "alpha",
                global_line_index=0,
                markdown_fragments=[mapped_fragment("alpha", start=0, end=5)],
            ),
            alignment_line(
                "beta",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[mapped_fragment("beta", start=6, end=10)],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text="alpha raw OCR middle alpha beta",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.debug_metrics.inpainting_accepted_gap_count == 1
    assert result.debug_metrics.raw_edge_outcome_reason == (
        "inpainted_markdown_preserved"
    )


def test_reverse_touching_half_open_anchors_fall_back_for_rectangle() -> None:
    markdown = "EarlierLater"
    alignment = alignment_page(
        [
            alignment_line(
                "Later",
                global_line_index=0,
                markdown_fragments=[mapped_fragment("Later", start=7, end=12)],
            ),
            alignment_line(
                "Earlier",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[mapped_fragment("Earlier", start=0, end=7)],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text="Later Earlier",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "Later Earlier"
    assert result.source_offsets == SelectionOffsets(start=None, end=None)
    assert result.debug_metrics.inpainting_crossing_gap_count == 1
    assert result.debug_metrics.raw_line_count == 2


def test_rectangle_groups_keep_document_order_when_geometry_order_differs() -> None:
    markdown = "Document first.\nDocument second."
    second_start = markdown.index("Document second")
    alignment = alignment_page(
        [
            alignment_line(
                "Document first.",
                global_line_index=0,
                bbox_2d=(0, 80, 100, 100),
                markdown_fragments=[
                    mapped_fragment(
                        "Document first.", start=0, end=len("Document first.")
                    )
                ],
            ),
            alignment_line(
                "Document second.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 0, 100, 20),
                markdown_fragments=[
                    mapped_fragment(
                        "Document second.",
                        start=second_start,
                        end=len(markdown),
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(
            selection_page(
                rects=[
                    rect(x1=100, y1=20),
                    rect(x1=100, y0=80, y1=100),
                ]
            )
        ),
        raw_text="Document first. Document second.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "Document first. Document second."
    assert [region.global_line_index for region in result.line_regions] == [0, 1]


def test_crossing_anchors_fall_back_for_the_whole_rectangle() -> None:
    markdown = "A" + ("x" * 19) + "BBBBBBBBBB"
    alignment = alignment_page(
        [
            alignment_line(
                "A",
                global_line_index=0,
                markdown_fragments=[mapped_fragment("A", start=0, end=1)],
            ),
            alignment_line(
                "raw gap",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
            alignment_line(
                "B",
                global_line_index=2,
                line_index=2,
                bbox_2d=(0, 40, 100, 60),
                markdown_fragments=[mapped_fragment("BBBBBBBBBB", start=20, end=30)],
            ),
            alignment_line(
                "crossing",
                global_line_index=3,
                line_index=3,
                bbox_2d=(0, 60, 100, 80),
                markdown_fragments=[mapped_fragment("xxxxx", start=5, end=10)],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=80)])),
        raw_text="A raw gap B crossing",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "A raw gap B crossing"
    assert result.debug_metrics.inpainting_accepted_gap_count == 0
    assert result.debug_metrics.inpainting_crossing_gap_count == 1
    assert result.debug_metrics.raw_line_count == 4


def test_deduplication_is_bounded_to_added_context_at_touching_boundary() -> None:
    core = "Context duplicate repeated phrase"
    envelope = f"{core} tail"
    fragment = mapped_fragment(envelope, start=0, end=len(envelope))
    fragment["context"] = {
        "core_markdown_offsets": {
            "start": 0,
            "end": len(core),
        },
        "envelope_kind": "containing_sentence",
    }
    alignment = alignment_page(
        [
            alignment_line(
                core,
                global_line_index=0,
                markdown_fragments=[fragment],
            ),
            alignment_line(
                "duplicate repeated phrase tail",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text=f"{core} duplicate repeated phrase tail",
        markdown_text=envelope,
    )

    assert result is not None
    assert result.text.count("duplicate repeated phrase") == 2


def test_sentence_lookup_is_half_open_and_seeks_to_document_end():
    from collections.abc import Sequence
    from doc_processing.markdown.parsing import MarkdownSentenceSpan
    from doc_processing.selection.resolution import sentence_indices_for_span

    class CountedSentences(Sequence):
        def __init__(self):
            self.reads = 0
            self.spans = tuple(
                MarkdownSentenceSpan(i, i * 10, i * 10 + 5, "Text.")
                for i in range(10_000)
            )

        def __len__(self):
            return len(self.spans)

        def __getitem__(self, index):
            self.reads += 1
            return self.spans[index]

    sentences = CountedSentences()
    assert sentence_indices_for_span(sentences, 99980, 99995) == [9998, 9999]
    assert sentences.reads < 20
    assert sentence_indices_for_span(sentences, 5, 10) == []
    assert sentence_indices_for_span(sentences, 10, 15) == [1]
    assert sentence_indices_for_span(sentences, 12, 12) == []
