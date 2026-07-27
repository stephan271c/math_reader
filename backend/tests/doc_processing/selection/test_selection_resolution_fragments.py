from __future__ import annotations

from doc_processing.selection.resolution import (
    MatchedBlocksByPage,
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


def test_resolve_from_alignment_index_returns_fully_mapped_line_fragments():
    alignment = alignment_page(
        [
            alignment_line(
                "For every n the sequence converges.",
                global_line_index=0,
                block_index=7,
                markdown_fragments=[
                    mapped_fragment(
                        "For every $n > 0$ the sequence converges.",
                        start=10,
                        end=53,
                        sentence_indices=[0],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=20)])),
        raw_text="For every n the sequence converges.",
    )

    assert result is not None
    assert result.text == "For every $n > 0$ the sequence converges."
    assert result.sentence_indices == (0,)
    assert result.source_offsets == SelectionOffsets(start=10, end=53)
    assert result.matched_page_indices == (0,)
    assert result.matched_blocks_by_page == (
        MatchedBlocksByPage(page_index=0, block_indices=(7,)),
    )
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.resolution_method == "alignment"
    assert result.debug_metrics.final_resolution_method == "alignment"
    assert result.debug_metrics.raw_text_length == len(
        "For every n the sequence converges."
    )
    assert result.debug_metrics.resolved_text_length == len(result.text)
    assert result.debug_metrics.selected_line_count == 1
    assert result.debug_metrics.mapped_line_count == 1
    assert result.debug_metrics.raw_line_count == 0
    assert result.debug_metrics.selected_page_indices == (0,)
    assert result.debug_metrics.fell_back_to_raw is False
    assert result.debug_metrics.has_source_offsets is True
    assert result.debug_metrics.partial_line_expanded is False


def test_resolve_from_alignment_index_stitches_mapped_and_unmapped_lines():
    alignment = alignment_page(
        [
            alignment_line("Unmapped Line 0", global_line_index=0),
            alignment_line(
                "Mapped Line 1",
                global_line_index=1,
                block_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        "This is the clean mapped line.",
                        start=10,
                        end=40,
                        sentence_indices=[0],
                    )
                ],
            ),
            alignment_line(
                "Unmapped Line 2",
                global_line_index=2,
                block_index=2,
                bbox_2d=(0, 40, 100, 60),
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=60)])),
        raw_text="Unmapped Line 0 Mapped Line 1 Unmapped Line 2",
    )

    assert result is not None
    assert result.text == "Unmapped Line 0 Mapped Line 1 Unmapped Line 2"
    assert result.debug_metrics.raw_edge_outcome_reason == (
        "raw_middle_missing_used_raw"
    )
    assert result.sentence_indices == ()
    assert result.matched_page_indices == ()
    assert result.source_offsets == SelectionOffsets(start=None, end=None)
    assert result.resolution_method == "raw_pdf_text"


def test_resolve_from_alignment_index_orders_selected_mapped_lines_across_pages():
    markdown = "Page zero line.\nPage one line."
    page_one_start = markdown.index("Page one")
    alignment = alignment_page(
        [
            alignment_line(
                "Page one line.",
                page_index=1,
                global_line_index=10,
                block_index=1,
                markdown_fragments=[
                    mapped_fragment(
                        "Page one line.",
                        start=page_one_start,
                        end=len(markdown),
                        sentence_indices=[1],
                    )
                ],
            ),
            alignment_line(
                "Page zero line.",
                page_index=0,
                global_line_index=20,
                markdown_fragments=[
                    mapped_fragment(
                        "Page zero line.",
                        start=0,
                        end=len("Page zero line."),
                        sentence_indices=[0],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(
            selection_page(page_index=1, rects=[rect(x1=100, y1=20)]),
            selection_page(page_index=0, rects=[rect(x1=100, y1=20)]),
        ),
        raw_text="Page zero line. Page one line.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "Page zero line. Page one line."
    assert result.matched_page_indices == (0, 1)
    assert [
        (region.page_index, region.global_line_index) for region in result.line_regions
    ] == [(0, 20), (1, 10)]
    assert result.resolution_method == "alignment"


def test_resolve_from_alignment_index_returns_raw_lines_when_no_lines_are_mapped():
    alignment = alignment_page(
        [
            alignment_line("Raw Line 0", global_line_index=0),
            alignment_line(
                "Raw Line 1",
                global_line_index=1,
                block_index=1,
                bbox_2d=(0, 20, 100, 40),
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text="Raw Line 0 Raw Line 1",
    )

    assert result is not None
    assert result.text == "Raw Line 0 Raw Line 1"
    assert result.sentence_indices == ()
    assert result.source_offsets == SelectionOffsets(start=None, end=None)
    assert result.resolution_method == "raw_pdf_text"


def test_resolve_from_alignment_index_expands_partial_line_to_markdown_fragment():
    fragment = (
        "We denote by $\\mathbb{G}$ the synthetic glim indices, "
        "by $\\mathbb{G}^{+}$ the positive glim indices."
    )
    alignment = alignment_page(
        [
            alignment_line(
                (
                    "We denote by G the synthetic glim indices, "
                    "by G+ the positive glim indices."
                ),
                global_line_index=0,
                bbox_2d=(0, 0, 300, 20),
                markdown_fragments=[
                    mapped_fragment(
                        fragment,
                        start=0,
                        end=len(fragment),
                        sentence_indices=[0],
                    )
                ],
            )
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x0=80, x1=180, y1=20)])),
        raw_text="G the synthetic glim indices",
        markdown_text=fragment,
    )

    assert result is not None
    assert result.text == fragment
    assert result.source_offsets == SelectionOffsets(start=0, end=len(fragment))
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.partial_line_genuinely_partial_width is True


def test_resolve_from_alignment_index_keeps_partial_raw_text_when_line_is_unmapped():
    alignment = alignment_page(
        [
            alignment_line(
                "A much longer raw PDF line with selected words.",
                global_line_index=0,
                bbox_2d=(0, 0, 300, 20),
            )
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=20)])),
        raw_text="selected words",
    )

    assert result is not None
    assert result.text == "selected words"
    assert result.resolution_method == "raw_pdf_text"
    assert result.debug_metrics.partial_line_outcome == "raw_selected_text"


def test_resolve_from_alignment_index_keeps_multi_line_partial_selection_grouped():
    markdown = "First line with middle text.\nSecond selected line."
    alignment = alignment_page(
        [
            alignment_line(
                "First line with middle text.",
                global_line_index=0,
                bbox_2d=(0, 0, 300, 20),
                markdown_fragments=[
                    mapped_fragment(
                        "First line with middle text.",
                        start=0,
                        end=28,
                        sentence_indices=[0],
                    )
                ],
            ),
            alignment_line(
                "Second selected line.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 300, 40),
                markdown_fragments=[
                    mapped_fragment(
                        "Second selected line.",
                        start=29,
                        end=len(markdown),
                        sentence_indices=[1],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=300, y1=40)])),
        raw_text="middle text",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))


def test_resolve_from_alignment_index_skips_partial_expansion_when_unrelated():
    fragment = "We denote by $\\mathbb{G}$ the synthetic glim indices."
    alignment = alignment_page(
        [
            alignment_line(
                "We denote by G the synthetic glim indices.",
                global_line_index=0,
                bbox_2d=(0, 0, 300, 20),
                markdown_fragments=[
                    mapped_fragment(
                        fragment,
                        start=0,
                        end=len(fragment),
                        sentence_indices=[0],
                    )
                ],
            )
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x0=80, x1=180, y1=20)])),
        raw_text="unrelated selected text",
        markdown_text=fragment,
    )

    assert result is not None
    assert result.text == "unrelated selected text"
    assert result.resolution_method == "raw_pdf_text"


def test_resolve_from_alignment_index_chooses_smallest_explaining_fragment():
    markdown = "Alpha term. Another alpha term."
    alignment = alignment_page(
        [
            alignment_line(
                "Alpha term. Another alpha term.",
                global_line_index=0,
                bbox_2d=(0, 0, 300, 20),
                markdown_fragments=[
                    mapped_fragment(
                        "Alpha term.",
                        start=0,
                        end=11,
                        sentence_indices=[0],
                    ),
                    mapped_fragment(
                        "Another alpha term.",
                        start=12,
                        end=len(markdown),
                        sentence_indices=[1],
                    ),
                ],
            )
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=300, y1=20)])),
        raw_text="alpha",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "Alpha term."
    assert result.resolution_method == "alignment"
    assert result.source_offsets.start == 0
    assert result.source_offsets.end == 11
    assert result.sentence_indices == (0,)
    assert result.debug_metrics.partial_line_expanded is True
    assert result.debug_metrics.partial_line_expansion_count == 1
    assert result.debug_metrics.partial_line_outcome == "smallest_mapped_fragment"
    assert result.debug_metrics.partial_line_ambiguous is False
    assert result.debug_metrics.partial_line_genuinely_partial_width is False
    assert result.debug_metrics.fell_back_to_raw is False


def test_partial_width_prose_keeps_recall_first_mapped_fragment_with_local_context():
    candidate = "Before the selected words, useful local context remains after them."
    alignment = alignment_page(
        [
            alignment_line(
                candidate,
                global_line_index=0,
                bbox_2d=(0, 0, 300, 20),
                markdown_fragments=[
                    mapped_fragment(candidate, start=0, end=len(candidate))
                ],
            )
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x0=100, x1=200, y1=20)])),
        raw_text="selected words",
        markdown_text=candidate,
    )

    assert result is not None
    assert result.text == candidate
    assert result.resolution_method == "alignment"
    assert result.debug_metrics.partial_line_outcome == "smallest_mapped_fragment"
    assert result.debug_metrics.partial_line_genuinely_partial_width is True


def test_resolve_from_alignment_index_records_ambiguous_fragments_before_whole_line():
    markdown = "Alpha one. Alpha two."
    alignment = alignment_page(
        [
            alignment_line(
                markdown,
                global_line_index=0,
                bbox_2d=(0, 0, 300, 20),
                markdown_fragments=[
                    mapped_fragment("Alpha one.", start=0, end=10),
                    mapped_fragment("Alpha two.", start=11, end=len(markdown)),
                ],
            )
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=300, y1=20)])),
        raw_text="alpha",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.debug_metrics.partial_line_outcome == "whole_mapped_line"
    assert result.debug_metrics.partial_line_ambiguous is True


def test_resolve_from_alignment_index_repeated_sentence_uses_line_fragments_once():
    alignment = alignment_page(
        [
            alignment_line(
                "First half",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        "First markdown half",
                        start=0,
                        end=19,
                        sentence_indices=[0],
                    )
                ],
            ),
            alignment_line(
                "Second half",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        "second markdown half.",
                        start=20,
                        end=41,
                        sentence_indices=[0],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text="First half Second half",
    )

    assert result is not None
    assert result.text == "First markdown half second markdown half."
    assert result.sentence_indices == (0,)


def test_resolve_from_alignment_index_returns_only_selected_line_fragment():
    alignment = alignment_page(
        [
            alignment_line(
                "Alpha x plus y",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        "Alpha $x + y$",
                        start=0,
                        end=13,
                        sentence_indices=[0],
                    )
                ],
            ),
            alignment_line(
                "Beta z conclusion.",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        "Beta $z$ conclusion.",
                        start=14,
                        end=35,
                        sentence_indices=[1],
                    )
                ],
            ),
        ]
    )

    second_line = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(y0=20, x1=100, y1=40)])),
        raw_text="Beta z conclusion.",
    )
    both_lines = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text="Alpha x plus y Beta z conclusion.",
    )

    assert second_line is not None
    assert second_line.text == "Beta $z$ conclusion."
    assert second_line.source_offsets == SelectionOffsets(start=14, end=35)
    assert both_lines is not None
    assert both_lines.text == "Alpha $x + y$ Beta $z$ conclusion."
    assert both_lines.source_offsets == SelectionOffsets(start=0, end=35)


def test_resolve_from_alignment_index_preserves_raw_prefix_when_alignment_starts_late():
    # Project-owned synthetic prose with deliberate compact PDF line damage.
    markdown = (
        "Some but not all of those violet widgets display stable behavior on unseen trays. "
        "Thus, the synthetic question is understanding the nature of the selection rule - "
        "the properties that make some widgets preferable."
    )
    thus_start = markdown.index("Thus,")
    question_start = markdown.index("question")
    properties_start = markdown.index("the properties")
    alignment = alignment_page(
        [
            alignment_line(
                "ofthosevioletwidgetsdisplaystablebehavioronunseentrays.Thus,thesynthe-",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        "Thus,",
                        start=thus_start,
                        end=thus_start + len("Thus,"),
                        sentence_indices=[1],
                    )
                ],
            ),
            alignment_line(
                "ticquestionisunderstandingthenatureoftheselectionrule-theproperties",
                global_line_index=1,
                line_index=1,
                bbox_2d=(0, 20, 100, 40),
                markdown_fragments=[
                    mapped_fragment(
                        "question is understanding the nature of the selection rule -",
                        start=question_start,
                        end=properties_start - 1,
                        sentence_indices=[1],
                    )
                ],
            ),
        ]
    )
    raw_text = (
        "display stable behavior on unseen trays. Thus, the synthetic question "
        "is understanding the nature of the selection rule -"
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=40)])),
        raw_text=raw_text,
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text.startswith("Thus,")
    assert "display stable behavior" not in result.text
    assert "question is understanding the nature of the selection rule" in result.text
    assert result.source_offsets == SelectionOffsets(
        start=thus_start,
        end=properties_start - 1,
    )
    assert result.resolution_method == "alignment"


def test_resolve_from_alignment_index_preserves_raw_edges_around_mapped_middle():
    markdown = "Mapped middle."
    alignment = alignment_page(
        [
            alignment_line(
                "Mapped middle.",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        markdown,
                        start=0,
                        end=len(markdown),
                        sentence_indices=[0],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=20)])),
        raw_text="Raw prefix. Mapped middle. Raw suffix.",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == "Raw prefix. Mapped middle. Raw suffix."
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))
    assert result.resolution_method == "alignment_mixed"


def test_resolve_from_alignment_index_falls_back_when_resolved_text_is_unrelated():
    alignment = alignment_page(
        [
            alignment_line(
                '. . .everyvioletglimshouldmakesureitreachesthezeroshimmererror".Whilemore',
                global_line_index=27,
                page_index=2,
                line_index=3,
                bbox_2d=(40.0, 120.0, 360.0, 136.0),
                markdown_fragments=[
                    mapped_fragment(
                        'shimmer error". While',
                        start=59,
                        end=80,
                        sentence_indices=[10],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(
            selection_page(
                page_index=2,
                rects=[rect(x0=90, y0=120, x1=160, y1=136)],
            )
        ),
        raw_text="let glim sho",
        markdown_text=(
            '... every violet glim should make sure it reaches the zero shimmer error". '
            "While more"
        ),
    )

    assert result is not None
    assert result.text == "let glim sho"
    assert result.raw_pdf_text == "let glim sho"
    assert result.sentence_indices == ()
    assert result.source_offsets == SelectionOffsets(start=None, end=None)
    assert result.matched_page_indices == ()
    assert result.line_regions == ()
    assert result.matched_blocks_by_page == ()
    assert result.text_match_score == 0.0
    assert result.resolution_method == "raw_pdf_text"


def test_resolve_from_alignment_index_keeps_related_superset_result():
    markdown = "every violet glim should make sure it reaches the zero shimmer error"
    alignment = alignment_page(
        [
            alignment_line(
                "every violet glim should make sure it reaches the zero shimmer error",
                global_line_index=0,
                markdown_fragments=[
                    mapped_fragment(
                        markdown,
                        start=0,
                        end=len(markdown),
                        sentence_indices=[0],
                    )
                ],
            ),
        ]
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=selection_geometry(selection_page(rects=[rect(x1=100, y1=20)])),
        raw_text="every violet glim",
        markdown_text=markdown,
    )

    assert result is not None
    assert result.text == markdown
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))
    assert result.debug_metrics.inpainting_crossing_gap_count == 0
    assert result.sentence_indices == (0,)
    assert result.resolution_method == "alignment"
