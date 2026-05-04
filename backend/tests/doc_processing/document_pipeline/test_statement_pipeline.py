from __future__ import annotations

from doc_processing.document_pipeline.statement_pipeline import _build_markdown_chunks


def test_build_markdown_chunks_carries_absolute_offsets() -> None:
    markdown = "\n".join(
        [
            "# Section 1",
            "",
            "Repeated text appears here.",
            "",
            "## Section 2",
            "",
            "Repeated text appears here.",
            "",
        ]
    )

    chunks = _build_markdown_chunks(markdown, limit=40)

    assert len(chunks) == 2
    assert chunks[0].start < chunks[0].end <= chunks[1].start < chunks[1].end
    assert markdown[chunks[0].start : chunks[0].end] == chunks[0].source_text
    assert markdown[chunks[1].start : chunks[1].end] == chunks[1].source_text


def test_build_markdown_chunks_does_not_repeat_section_heading_in_source_text() -> None:
    markdown = "## REFERENCES\n\n" + "\n\n".join(
        f"[{idx}] reference text number {idx} with enough words to force section splitting."
        for idx in range(1, 8)
    )

    chunks = _build_markdown_chunks(markdown, limit=100)

    assert len(chunks) > 1
    assert chunks[1].source_text.startswith("[")
    assert chunks[1].start < chunks[1].end
    assert markdown[chunks[1].start : chunks[1].end] == chunks[1].source_text
    assert chunks[1].metadata["section_heading"] == "REFERENCES"
