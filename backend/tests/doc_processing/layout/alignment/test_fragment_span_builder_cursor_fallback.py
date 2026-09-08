from __future__ import annotations

from doc_processing.layout.artifacts.bbox_index import (
    build_document_statement_bbox_index,
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.artifacts.ocr_blocks import OcrTextBlock
from doc_processing.layout.alignment.fragment_span_builder import (
    build_text_document_fragment_spans,
    build_text_page_fragment_spans,
)


def _ocr_block(*, index: int, content: str) -> OcrTextBlock:
    bbox = [0, 0, 10, 10]
    return {
        "index": index,
        "label": "text",
        "native_label": "paragraph",
        "bbox_2d": bbox,
        "polygon": [
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
        ],
        "content": content,
    }


def test_page_fragment_builder_matches_forward_from_cursor() -> None:
    page_one = "Page one theorem."
    page_two = "Page two corollary."
    markdown = f"{page_one}\n{page_two}"
    ocr_blocks = [
        [_ocr_block(index=0, content=page_one)],
        [_ocr_block(index=1, content=page_two)],
    ]
    page_one_bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1", ocr_blocks, page_index=0
    )
    page_two_bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1", ocr_blocks, page_index=1
    )

    page_one_fragments, page_one_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=page_one_bbox_index,
        page_index=0,
        start_cursor=0,
    )
    page_two_fragments, page_two_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=page_two_bbox_index,
        page_index=1,
        start_cursor=page_one_cursor,
        fallback_start=0,
    )

    page_two_start = markdown.index(page_two)
    assert [(fragment.start, fragment.end) for fragment in page_one_fragments] == [
        (0, len(page_one))
    ]
    assert [(fragment.start, fragment.end) for fragment in page_two_fragments] == [
        (page_two_start, len(markdown))
    ]
    assert page_one_cursor == len(page_one)
    assert page_two_cursor == len(markdown)


def test_page_fragment_builder_bounded_fallback_recovers_without_rewinding_cursor() -> (
    None
):
    previous_page = "Previous page anchor."
    recoverable = "Recoverable page two block."
    later = "Later page two block."
    markdown = f"{previous_page}\n{recoverable}\n{later}"
    start_cursor = markdown.index(later)
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [
            [_ocr_block(index=0, content=previous_page)],
            [_ocr_block(index=1, content=recoverable)],
        ],
        page_index=1,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=1,
        start_cursor=start_cursor,
        fallback_start=0,
    )

    recoverable_start = markdown.index(recoverable)
    assert [(fragment.start, fragment.end) for fragment in fragments] == [
        (recoverable_start, recoverable_start + len(recoverable))
    ]
    assert next_cursor == start_cursor


def test_page_fragment_builder_matches_case_insensitive_whitespace_normalized_content() -> (
    None
):
    ocr_content = "If f is smooth, then f vanishes."
    markdown_match = "IF f is smooth,\nthen f vanishes."
    markdown = f"Header\n{markdown_match}\nFooter"
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [[_ocr_block(index=0, content=ocr_content)]],
        page_index=0,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=0,
        start_cursor=0,
    )

    match_start = markdown.index(markdown_match)
    match_end = match_start + len(markdown_match)
    assert [(fragment.start, fragment.end) for fragment in fragments] == [
        (match_start, match_end)
    ]
    assert next_cursor == match_end


def test_page_fragment_builder_rejects_embedded_token_normalized_content() -> None:
    markdown = "Header\nalpha\nbetamax\nFooter"
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [[_ocr_block(index=0, content="alpha beta")]],
        page_index=0,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=0,
        start_cursor=0,
    )

    assert fragments == []
    assert next_cursor == 0


def test_page_fragment_builder_does_not_fall_back_before_floor() -> None:
    repeated = "Repeated running header."
    previous_page = "Previous page body."
    markdown = f"{repeated}\n{previous_page}\nCurrent page tail."
    start_cursor = len(markdown)
    fallback_start = markdown.index(previous_page)
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [
            [_ocr_block(index=0, content=repeated)],
            [_ocr_block(index=1, content=previous_page)],
            [_ocr_block(index=2, content=repeated)],
        ],
        page_index=2,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=2,
        start_cursor=start_cursor,
        fallback_start=fallback_start,
    )

    assert fragments == []
    assert next_cursor == start_cursor


def test_page_fragment_builder_fallback_does_not_cross_cursor() -> None:
    previous_page = "Previous page anchor."
    before_cursor = "one two three four five six seven eight"
    crossing = f"{before_cursor} nine ten eleven twelve after cursor tail."
    markdown = f"{previous_page}\n{crossing}\nCurrent page tail."
    start_cursor = markdown.index(crossing) + len(before_cursor)
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [
            [_ocr_block(index=0, content=previous_page)],
            [_ocr_block(index=1, content=crossing)],
        ],
        page_index=1,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=1,
        start_cursor=start_cursor,
        fallback_start=0,
    )

    assert fragments == []
    assert next_cursor == start_cursor


def test_page_fragment_builder_bounded_fallback_rejects_word_prefix_before_cursor() -> (
    None
):
    previous_page = "Previous page anchor."
    ocr_words = [f"word{idx}" for idx in range(1, 31)]
    markdown_words = [
        *ocr_words[:24],
        "different25",
        *ocr_words[25:],
    ]
    recoverable_markdown = " ".join(markdown_words)
    later = "Later page two block."
    markdown = f"{previous_page}\n{recoverable_markdown}\n{later}"
    start_cursor = markdown.index(later)
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [
            [_ocr_block(index=0, content=previous_page)],
            [_ocr_block(index=1, content=" ".join(ocr_words))],
        ],
        page_index=1,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=1,
        start_cursor=start_cursor,
        fallback_start=0,
    )

    assert fragments == []
    assert next_cursor == start_cursor


def test_page_fragment_builder_rejects_character_prefix_match() -> None:
    markdown = f"{'a' * 60} different\nLater page block."
    start_cursor = markdown.index("Later")
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [[_ocr_block(index=0, content=f"{'a' * 70} suffix")]],
        page_index=0,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=0,
        start_cursor=start_cursor,
        fallback_start=0,
    )

    assert fragments == []
    assert next_cursor == start_cursor


def test_page_fragment_builder_skips_missing_block_without_moving_cursor() -> None:
    markdown = "Only markdown content."
    start_cursor = len(markdown)
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [[_ocr_block(index=0, content="Missing OCR content.")]],
        page_index=0,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=0,
        start_cursor=start_cursor,
        fallback_start=0,
    )

    assert fragments == []
    assert next_cursor == start_cursor


def test_page_fragment_builder_first_page_matches_without_fallback_floor() -> None:
    markdown = "First page statement."
    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [[_ocr_block(index=0, content=markdown)]],
        page_index=0,
    )

    fragments, next_cursor = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        page_index=0,
        start_cursor=0,
    )

    assert [(fragment.start, fragment.end) for fragment in fragments] == [
        (0, len(markdown))
    ]
    assert next_cursor == len(markdown)


def test_document_fragment_builder_rejects_prefix_block_match() -> None:
    ocr_words = [f"word{idx}" for idx in range(1, 31)]
    markdown_words = [
        *ocr_words[:24],
        "different25",
        *ocr_words[25:],
    ]
    markdown = " ".join(markdown_words)
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [[_ocr_block(index=0, content=" ".join(ocr_words))]],
    )

    fragments = build_text_document_fragment_spans(
        markdown,
        bbox_index,
    )

    assert fragments == []


def test_page_fragment_builder_reuses_accepted_exact_ownership_occurrences(
    monkeypatch,
) -> None:
    from doc_processing.layout.alignment import fragment_span_builder
    from doc_processing.selection.compact_page_ownership import (
        partition_markdown_across_ocr_pages,
    )

    contents = ["First paragraph.", "", "Second paragraph.", "First paragraph."]
    markdown = "\n".join(contents)
    pages = [
        [_ocr_block(index=i, content=content) for i, content in enumerate(contents)]
    ]
    owned = partition_markdown_across_ocr_pages(markdown, pages)[0]
    index = build_selection_page_geometry_bbox_index("doc-1", pages, page_index=0)
    expected = build_text_page_fragment_spans(
        document_markdown=markdown, bbox_index=index, page_index=0, start_cursor=0
    )

    def unexpected_search(*args, **kwargs):
        raise AssertionError("Accepted compatible exact occurrence was searched again")

    monkeypatch.setattr(
        fragment_span_builder,
        "_find_strict_ocr_block_span_near_cursor",
        unexpected_search,
    )
    actual = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=index,
        page_index=0,
        start_cursor=0,
        accepted_block_occurrences=owned.accepted_block_occurrences,
    )
    assert actual == expected
    assert [markdown[item.start : item.end] for item in actual[0]] == [
        content for content in contents if content
    ]


def test_page_fragment_builder_preserves_strict_search_before_ownership_anchor() -> (
    None
):
    from doc_processing.selection.compact_page_ownership import (
        partition_markdown_across_ocr_pages,
    )

    markdown = "Header\nPrevious body.\nHeader\nCurrent body."
    pages = [
        [_ocr_block(index=0, content="Previous body.")],
        [
            _ocr_block(index=1, content="Header"),
            _ocr_block(index=2, content="Current body."),
        ],
    ]
    owned = partition_markdown_across_ocr_pages(markdown, pages)[1]
    assert owned.accepted_block_occurrences[0].start == markdown.rindex("Header")
    index = build_selection_page_geometry_bbox_index("doc-1", pages, page_index=1)
    expected = build_text_page_fragment_spans(
        document_markdown=markdown, bbox_index=index, page_index=1, start_cursor=0
    )
    actual = build_text_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=index,
        page_index=1,
        start_cursor=0,
        accepted_block_occurrences=owned.accepted_block_occurrences,
    )
    assert actual == expected
    assert actual[0][0].start == 0


def test_ownership_occurrence_does_not_bypass_strict_boundaries_or_fallback() -> None:
    from doc_processing.selection.compact_page_ownership import (
        partition_markdown_across_ocr_pages,
    )

    # The page anchor's substring match is embedded in a token; strict search
    # must find the later whole-token occurrence instead.
    markdown = "prefixToken Token\nTail."
    pages = [
        [_ocr_block(index=0, content="Token"), _ocr_block(index=1, content="Tail.")]
    ]
    owned = partition_markdown_across_ocr_pages(markdown, pages)[0]
    assert [item.page_block_seq for item in owned.accepted_block_occurrences] == [1]
    index = build_selection_page_geometry_bbox_index("doc-1", pages, page_index=0)
    for cursor, fallback in [(0, None), (len(markdown), 0), (len(markdown), 17)]:
        expected = build_text_page_fragment_spans(
            document_markdown=markdown,
            bbox_index=index,
            page_index=0,
            start_cursor=cursor,
            fallback_start=fallback,
        )
        actual = build_text_page_fragment_spans(
            document_markdown=markdown,
            bbox_index=index,
            page_index=0,
            start_cursor=cursor,
            fallback_start=fallback,
            accepted_block_occurrences=owned.accepted_block_occurrences,
        )
        assert actual == expected


def test_standalone_builders_share_case_search_within_page_and_document() -> None:
    class CountedText(str):
        calls = 0

        def lower(self):
            self.calls += 1
            return super().lower()

    blocks = [
        [_ocr_block(index=index, content=f"Block {index} text.") for index in range(5)]
    ]
    markdown = CountedText("\n".join(block["content"].upper() for block in blocks[0]))
    page_bbox = build_selection_page_geometry_bbox_index("doc-1", blocks, page_index=0)
    page_fragments, cursor = build_text_page_fragment_spans(
        document_markdown=markdown, bbox_index=page_bbox, page_index=0, start_cursor=0
    )
    assert len(page_fragments) == 5
    assert cursor == len(markdown)
    assert markdown.calls == 1
    markdown.calls = 0
    bbox = build_document_statement_bbox_index("doc-1", blocks)
    document_fragments = build_text_document_fragment_spans(markdown, bbox)
    assert document_fragments == page_fragments
    assert markdown.calls == 1
