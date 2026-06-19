from __future__ import annotations

import inspect

from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    build_document_statement_bbox_index,
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.fragment_span_builder import (
    build_text_document_fragment_spans,
    build_text_page_fragment_spans,
)


def _ocr_block(*, index: int, content: str) -> GlmOcrTextBlock:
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


def test_layout_fragment_builder_does_not_import_statement_recovery_apis() -> None:
    import doc_processing.layout.fragment_span_builder as fragment_span_builder

    source = inspect.getsource(fragment_span_builder)

    assert "find_statement_recovery_" not in source
    assert "find_text_span" not in source


def test_fragment_builder_public_api_uses_mode_specific_names() -> None:
    import doc_processing.layout.fragment_span_builder as fragment_span_builder

    generic_names = [
        "build_" + scope + "_fragment_spans" for scope in ("document", "page")
    ]
    for name in generic_names:
        assert not hasattr(fragment_span_builder, name)

    text_document_params = inspect.signature(
        fragment_span_builder.build_text_document_fragment_spans
    ).parameters
    text_page_params = inspect.signature(
        fragment_span_builder.build_text_page_fragment_spans
    ).parameters
    for params in (text_document_params, text_page_params):
        assert "pdf_line_index" not in params
        assert "line_region_matcher" not in params

    pdf_document_params = inspect.signature(
        fragment_span_builder.build_pdf_backed_document_fragment_spans
    ).parameters
    pdf_page_params = inspect.signature(
        fragment_span_builder.build_pdf_backed_page_fragment_spans
    ).parameters
    for params in (pdf_document_params, pdf_page_params):
        assert "pdf_line_index" in params
        assert params["pdf_line_index"].default is inspect.Parameter.empty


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
